import os
import numpy as np
import torch
import csv
from .base_video_dataset import BaseVideoDataset
from data.image_loader import opencv_loader, jpeg4py_loader
from admin.environment import env_settings

class VTUAV(BaseVideoDataset):

    def __init__(self, root=None, image_loader=opencv_loader, split=None, modality="RGBT"):
        """
        root: VTUAV 数据集根目录
        split: 'train' 或 'test'
        modality: 'RGB', 'T', 或 'RGBT'
        """
        if modality is None:
            raise ValueError('Unknown modality mode.')
        self.modality = modality

        # 设置根目录
        root = env_settings().UAV_RGBT_dir if root is None else root
        super().__init__("VTUAV", root, image_loader)

        # 根据 split 决定 train/test 文件夹
        if split == 'train':
            file_path = os.path.join(self.root, 'train_ST_001')
        elif split == 'test':
            file_path = os.path.join(self.root, 'test_ST_001')
        else:
            raise ValueError("split must be 'train' or 'test'")

        # 所有序列名
        sequence_list = [seq for seq in os.listdir(file_path) if os.path.isdir(os.path.join(file_path, seq))]
        self.root = file_path
        self.sequence_list = sequence_list

        # 每个序列的起始帧索引统一为 0
        self.init_idx = {seq_name: 0 for seq_name in sequence_list}

    def get_name(self):
        return 'UAV_RGBT'

    def has_class_info(self):
        return True

    def _get_sequence_list(self):
        return self.sequence_list

    def _read_bb_anno(self, seq_path):
        if self.modality in ['RGB', 'RGBT']:
            bb_anno_file = os.path.join(seq_path, "rgb.txt")
        elif self.modality in ['T']:
            bb_anno_file = os.path.join(seq_path, "ir.txt")
        else:
            raise ValueError('Unknown modality mode.')
        gt = np.loadtxt(bb_anno_file).astype(np.float32)
        return torch.tensor(gt)

    def _read_target_visible(self, seq_path):
        occlusion_file = os.path.join(seq_path, "absence.label")
        cover_file = os.path.join(seq_path, "cover.label")

        with open(occlusion_file, 'r', newline='') as f:
            occlusion = torch.ByteTensor([int(v[0]) for v in csv.reader(f)])
        with open(cover_file, 'r', newline='') as f:
            cover = torch.ByteTensor([int(v[0]) for v in csv.reader(f)])

        target_visible = ~occlusion & (cover > 0)
        return target_visible

    def _get_sequence_path(self, seq_id):
        return os.path.join(self.root, self.sequence_list[seq_id])

    def get_sequence_info(self, seq_id):
        seq_path = self._get_sequence_path(seq_id)
        bbox = self._read_bb_anno(seq_path)
        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        visible = valid
        return {'bbox': bbox, 'valid': valid, 'visible': visible}

    def _get_frame_path(self, seq_path, modality, frame_id):
        seq_name = os.path.basename(seq_path)
        init_idx = self.init_idx.get(seq_name, 0)
        nz = 6
        return os.path.join(seq_path, modality, str(frame_id * 10 + init_idx).zfill(nz) + '.jpg')

    def _get_frame(self, seq_path, modality, frame_id):
        return self.image_loader(self._get_frame_path(seq_path, modality, frame_id))

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq_path = self._get_sequence_path(seq_id)

        if self.modality == 'RGB':
            frame_list = [self._get_frame(seq_path, 'rgb', f_id) for f_id in frame_ids]
        elif self.modality == 'T':
            frame_list = [self._get_frame(seq_path, 'ir', f_id) for f_id in frame_ids]
        elif self.modality == 'RGBT':
            frame_list_v = [self._get_frame(seq_path, 'rgb', f_id) for f_id in frame_ids]
            frame_list_i = [self._get_frame(seq_path, 'ir', f_id) for f_id in frame_ids]
            frame_list = frame_list_v + frame_list_i
        else:
            raise ValueError('Unknown modality mode.')

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {key: [value[f_id, ...].clone() for f_id in frame_ids] for key, value in anno.items()}
        return frame_list, anno_frames, {}
