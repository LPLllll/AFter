# -*- coding: utf-8 -*-
"""
UniRTL-SOT 评测数据集接口（纯独立版）
split: 'test'
"""
import numpy as np
import os
from pytracking.evaluation.data import Sequence, BaseDataset, SequenceList, Sequence_RGBT
from pytracking.utils.load_text import load_text


class UniRTLDataset(BaseDataset):
    def __init__(self, split='test'):
        super().__init__()
        self.base_path = self.env_settings.unirtl_path
        self.split = split
        if self.split != 'test':
            raise ValueError("Only 'test' split is supported.")
        self.sequence_list = self._get_sequence_list()

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_list])

    def _construct_sequence(self, sequence_info):
        seq_path = sequence_info['path']
        anno_path = sequence_info['anno_path']
        # gt_sot.txt 9 列 → 取 xywh（第 3~6 列）
        ground_truth_rect = load_text(str(anno_path), delimiter=',', dtype=np.float64)[:, 2:6]

        # 扫描帧路径（v0001.jpg / i0001.jpg / l0001.jpg）
        def _scan(sub, prefix):
            dir_path = os.path.join(seq_path, sub)
            # 增加兼容性：如果该模态文件夹不存在，直接返回 None
            if not os.path.exists(dir_path):
                return None
                
            files = sorted([p for p in os.listdir(dir_path)
                           if os.path.splitext(p)[1] in ['.jpg', '.png', '.bmp']])
            files.sort(key=lambda x: int(x[len(prefix):-4]))
            return [os.path.join(dir_path, f) for f in files]

        frames_v = _scan('rgb', 'v')
        frames_i = _scan('IR', 'i')
        # 【新增】：扫描第三模态 (low)
        frames_l = _scan('low', 'l') 

        # 创建基础的 RGBT 序列对象
        seq = Sequence_RGBT(sequence_info['name'], frames_v, frames_i,
                             'unirtl', ground_truth_rect)
                             
        # 【新增】：将第三模态的路径列表动态挂载到 seq 对象上
        # 这样 tracker.py 里的 hasattr(seq, 'frames_l') 就能成功获取到了！
        seq.frames_l = frames_l
        
        return seq
    def __len__(self):
        return len(self.sequence_list)

    def _get_sequence_list(self):
        test_dir = os.path.join(self.base_path, 'SOT', 'test')
        if not os.path.exists(test_dir):
            raise FileNotFoundError(f"Test directory {test_dir} does not exist")

        # 获取 test 文件夹中的所有视频序列
        seq_names = [
            d for d in os.listdir(test_dir)
            if os.path.isdir(os.path.join(test_dir, d))
        ]
        if not seq_names:
            raise RuntimeError("No sequences found in the test directory")

        return [
            dict(name=n,
                 path=os.path.join(test_dir, n),
                 anno_path=os.path.join(test_dir, n, 'gt', 'gt_sot.txt'))
            for n in seq_names
        ]