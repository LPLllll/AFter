# ltr/models/backbone/tamos_swin_adapter.py

import os
import torch
import torch.nn as nn
from collections import OrderedDict
import itertools

# 优先导入 pytracking 中 TaMOs 采用的 swin_transformer_flex
try:
    from .swin_transformer_flex import SwinTransformer
except ImportError:
    raise ImportError("[Error] 找不到 swin_transformer_flex.py，请确保该文件在 ltr/models/backbone/ 目录下。")

class TaMOsSwinWrapper(nn.Module):
    """
    这是 backbone 替换适配层:
    用于封装 TaMOs-SwinBase 的多尺度特征输出，并通过最小化 1x1 卷积
    将通道数和字典键名完全映射为 AFter 期望的 ResNet50 格式。
    """
    def __init__(self, pretrained_path=None, frozen_layers=()):
        super().__init__()
        
        # 1. 实例化 TaMOs-SwinBase
        # 参数对齐 Base 版本: embed_dim=128, depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32]
        # out_indices=(0, 1, 2, 3) 提取 4 个 stage (对应 stride 4, 8, 16, 32)
        self.backbone = SwinTransformer(
            embed_dim=128,
            depths=[2, 2, 18, 2],
            num_heads=[4, 8, 16, 32],
            window_size=12,
            ape=False,
            drop_path_rate=0.3,
            patch_norm=True,
            out_indices=(0, 1, 2, 3),
            use_checkpoint=False
        )

        # 2. 权重加载逻辑
        if pretrained_path:
            if not os.path.exists(pretrained_path):
                raise FileNotFoundError(
                    f"\n[Error] 找不到 TaMOs-SwinBase 预训练权重文件！\n"
                    f"请将权重放置于: {pretrained_path}\n"
                    f"不要使用普通 ImageNet 权重，请使用 tracking 预训练权重。"
                )
            
            print(f"==> Loading TaMOs-SwinBase tracking weights from: {pretrained_path}")
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            
            # 兼容各种 checkpoint 保存格式
            state_dict = checkpoint.get('model', checkpoint.get('state_dict', checkpoint.get('net', checkpoint)))
            
            # 清理无关的 head 参数，防止 size mismatch 警告
            clean_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('head')}
            self.backbone.load_state_dict(clean_state_dict, strict=False)

        # 3. 最小化的 1x1 Conv Adapter (通道对齐)
        # Swin-Base 提取的通道数: [128, 256, 512, 1024]
        # AFter (ResNet50) 期望的通道数: [256, 512, 1024, 2048]
        self.adapter1 = nn.Conv2d(128, 256, kernel_size=1)
        self.adapter2 = nn.Conv2d(256, 512, kernel_size=1)
        self.adapter3 = nn.Conv2d(512, 1024, kernel_size=1)
        self.adapter4 = nn.Conv2d(1024, 2048, kernel_size=1)

        # 4. 冻结底层特征，对齐 AFter 的微调策略
        self._freeze_layers(frozen_layers)

    def _freeze_layers(self, frozen_layers):
        """兼容原有 AFter 对底层特征的冻结指令"""
        freeze_stage0 = 'conv1' in frozen_layers or 'layer1' in frozen_layers
        freeze_stage1 = 'layer2' in frozen_layers
        freeze_stage2 = 'layer3' in frozen_layers

        for n, p in self.backbone.named_parameters():
            if freeze_stage0 and ('patch_embed' in n or 'layers.0' in n):
                p.requires_grad = False
            if freeze_stage1 and 'layers.1' in n:
                p.requires_grad = False
            if freeze_stage2 and 'layers.2' in n:
                p.requires_grad = False

    def forward(self, x, layers=None):
        """
        前向传播并做接口适配
        由于 swin_transformer_flex 通常在提取后通过 norm 和 permute 直接输出 (B, C, H, W)
        我们直接将它们过 Adapter。
        """
        # 提取原 Swin 多尺度特征
        features = self.backbone(x)

        # 通过 1x1 卷积完成通道匹配
        f1 = self.adapter1(features['0'])  # Stride 4  (ResNet layer1)
        f2 = self.adapter2(features['1'])  # Stride 8  (ResNet layer2)
        f3 = self.adapter3(features['2'])  # Stride 16 (ResNet layer3)
        f4 = self.adapter4(features['3'])  # Stride 32 (ResNet layer4)

        all_feats = {'layer1': f1, 'layer2': f2, 'layer3': f3, 'layer4': f4}

        if layers is None:
            return all_feats

        out = OrderedDict()
        for l in layers:
            if l in all_feats:
                out[l] = all_feats[l]
            elif l == 'conv1': # 兜底保护
                out[l] = f1
        return out

    # ==============================================================
    # 以下 @property 属性用于向下兼容原版训练脚本中的 optimizer 传参，
    # 确保原版脚本直接调用 feature_extractor.layer3.parameters() 不报错。
    # ==============================================================
    class ProxyLayer:
        def __init__(self, stage, adapter):
            self.stage = stage
            self.adapter = adapter
        def parameters(self):
            return itertools.chain(self.stage.parameters(), self.adapter.parameters())

    @property
    def layer1(self):
        return self.ProxyLayer(self.backbone.layers[0], self.adapter1)
    
    @property
    def layer2(self):
        return self.ProxyLayer(self.backbone.layers[1], self.adapter2)
    
    @property
    def layer3(self):
        return self.ProxyLayer(self.backbone.layers[2], self.adapter3)
    
    @property
    def layer4(self):
        return self.ProxyLayer(self.backbone.layers[3], self.adapter4)