import torch
import os
import random
import numpy as np
import pandas as pd
import cv2
from collections import OrderedDict
from ltr.data.image_loader import opencv_loader
from .base_video_dataset import BaseVideoDataset
from ltr.admin.environment import env_settings

class UniRTL(BaseVideoDataset):
    # 【修改点】：用 modalities 列表代替 use_lowlight
    def __init__(self, root=None, split='train', image_loader=opencv_loader,
                 data_fraction=None, modalities=['rgb', 'tir']):
        root = env_settings().unirtl_sot_dir if root is None else root
        super().__init__('UniRTLSOT', root, image_loader)
        self.split = split  
        self.modalities = modalities # 例如 ['rgb', 'low'] 或 ['rgb', 'tir', 'low']

        if split not in ('train', 'val'):
            raise ValueError(f"split must be 'train' or 'val', got {split}")

        self.data_dir = os.path.join(root, 'SOT', split)
        if not os.path.exists(self.data_dir):
            raise RuntimeError(f'Path {self.data_dir} does not exist')

        all_videos = [d for d in os.listdir(self.data_dir) if os.path.isdir(os.path.join(self.data_dir, d))]
        if not all_videos:
            raise RuntimeError('No videos found')

        self.sequence_list = all_videos
        if data_fraction is not None:
            self.sequence_list = random.sample(self.sequence_list, int(len(self.sequence_list) * data_fraction))

    def get_name(self):
        return 'unirtl_sot'

    def _read_bb_anno(self, video_path):
        gt_file = os.path.join(video_path, 'gt', 'gt_sot.txt')
        df = pd.read_csv(gt_file, header=None,
                         names=['f', 'id', 'x', 'y', 'w', 'h', 'score', 'cls', 'vis'],
                         dtype={'f': np.int32, 'x': np.float32, 'y': np.float32,
                                'w': np.float32, 'h': np.float32, 'vis': np.float32})
        df = df.sort_values('f')
        bbox = df[['x', 'y', 'w', 'h']].values
        visible = df['vis'].values
        return torch.tensor(bbox), torch.tensor(visible)

    def get_sequence_info(self, seq_id):
        video_name = self.sequence_list[seq_id]
        vp = os.path.join(self.data_dir, video_name)
        bbox, visible = self._read_bb_anno(vp)
        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        return {'bbox': bbox, 'valid': valid, 'visible': visible.byte()}

    def _get_frame(self, video_path, folder_name, modality_prefix, frame_id):
        img_dir = os.path.join(video_path, folder_name)
        total = len([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
        frame_id = min(frame_id, total - 1)

        fname = f'{modality_prefix}{frame_id + 1:04d}.jpg'
        full_path = os.path.join(img_dir, fname)

        img = cv2.imread(full_path)
        if img is None:
            raise RuntimeError(f'Cannot read {full_path}')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def get_frames(self, seq_id, frame_ids, anno=None):
        video_name = self.sequence_list[seq_id]
        vp = os.path.join(self.data_dir, video_name)

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        # 【修改点】：动态拼装数据
        folder_map = {'rgb': ('rgb', 'v'), 'tir': ('IR', 'i'), 'low': ('low', 'l')}
        
        frame_list = []
        for mod in self.modalities:
            folder, prefix = folder_map[mod]
            mod_frames = [self._get_frame(vp, folder, prefix, f) for f in frame_ids]
            frame_list.extend(mod_frames)

        anno_frames = {k: [anno[k][f_id].clone() for f_id in frame_ids] for k in ['bbox', 'valid', 'visible']}
        object_meta = OrderedDict(object_class_name=None, motion_class=None, major_class=None, root_class=None, motion_adverb=None)
        
        return frame_list, anno_frames, object_meta