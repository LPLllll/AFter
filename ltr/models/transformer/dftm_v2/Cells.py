import torch
import torch.nn as nn
from .Router import Router
from .SGE import SpatialGroupEnhance
from .ECAAttention import ECAAttention
from .MutualAttention import MutualAttention

class ChannelCell(nn.Module):
    def __init__(self, num_out_path, embed_size, num_modalities=2):
        super(ChannelCell, self).__init__()
        self.num_modalities = num_modalities
        self.router = Router(num_out_path, embed_size * num_modalities)
        self.channel_att_1 = ECAAttention(kernel_size=3)
        self.channel_att_2 = ECAAttention(kernel_size=3)
        if num_modalities == 3:
            self.channel_att_3 = ECAAttention(kernel_size=3) 

    def forward(self, x1, x2, x3=None):
        if self.num_modalities == 2:
            path_prob = self.router(torch.cat([x1, x2], 1))
            return [self.channel_att_1(x1), self.channel_att_2(x2)], path_prob
        else:
            path_prob = self.router(torch.cat([x1, x2, x3], 1))
            return [self.channel_att_1(x1), self.channel_att_2(x2), self.channel_att_3(x3)], path_prob

class SpatailCell(nn.Module):
    def __init__(self, num_out_path, embed_size, num_modalities=2):
        super(SpatailCell, self).__init__()
        self.num_modalities = num_modalities
        self.router = Router(num_out_path, embed_size * num_modalities)
        self.spatial_att_1 = SpatialGroupEnhance(groups=8)
        self.spatial_att_2 = SpatialGroupEnhance(groups=8)
        if num_modalities == 3:
            self.spatial_att_3 = SpatialGroupEnhance(groups=8) 

    def forward(self, x1, x2, x3=None):
        if self.num_modalities == 2:
            path_prob = self.router(torch.cat([x1, x2], 1))
            return [self.spatial_att_1(x1), self.spatial_att_2(x2)], path_prob
        else:
            path_prob = self.router(torch.cat([x1, x2, x3], 1))
            return [self.spatial_att_1(x1), self.spatial_att_2(x2), self.spatial_att_3(x3)], path_prob

class T2RCell(nn.Module):
    def __init__(self, num_out_path, embed_size, num_modalities=2):
        super(T2RCell, self).__init__()
        self.num_modalities = num_modalities
        self.router = Router(num_out_path, embed_size * num_modalities)
        self.cross_att_21 = MutualAttention(dim=embed_size) 
        if num_modalities == 3:
            self.cross_att_31 = MutualAttention(dim=embed_size)

    def forward(self, x1, x2, x3=None):
        if self.num_modalities == 2:
            path_prob = self.router(torch.cat([x1, x2], 1))
            cross_emb1 = x1 + self.cross_att_21(x1, x2)
            return [cross_emb1, x2], path_prob
        else:
            path_prob = self.router(torch.cat([x1, x2, x3], 1))
            cross_emb1 = x1 + self.cross_att_21(x1, x2) + self.cross_att_31(x1, x3)
            return [cross_emb1, x2, x3], path_prob

class R2TCell(nn.Module):
    def __init__(self, num_out_path, embed_size, num_modalities=2):
        super(R2TCell, self).__init__()
        self.num_modalities = num_modalities
        self.router = Router(num_out_path, embed_size * num_modalities)
        self.cross_att_12 = MutualAttention(dim=embed_size)
        if num_modalities == 3:
            self.cross_att_13 = MutualAttention(dim=embed_size)

    def forward(self, x1, x2, x3=None):
        if self.num_modalities == 2:
            path_prob = self.router(torch.cat([x1, x2], 1))
            cross_emb2 = x2 + self.cross_att_12(x2, x1)
            return [x1, cross_emb2], path_prob
        else:
            path_prob = self.router(torch.cat([x1, x2, x3], 1))
            cross_emb2 = x2 + self.cross_att_12(x2, x1)
            cross_emb3 = x3 + self.cross_att_13(x3, x1)
            return [x1, cross_emb2, cross_emb3], path_prob
