import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import pickle

from .Cells import R2TCell, T2RCell, ChannelCell, SpatailCell

def unsqueeze2d(x):
    return x.unsqueeze(-1).unsqueeze(-1)

def unsqueeze3d(x):
    return x.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

def clones(module, N):
    '''Produce N identical layers.'''
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class DynamicFusion_Layer0(nn.Module):
    def __init__(self, num_cell, num_out_path, embed_size, num_modalities=2):
        super(DynamicFusion_Layer0, self).__init__()
        self.threshold = 0.0001
        self.eps = 1e-8
        self.num_cell = num_cell
        self.num_out_path = num_out_path
        self.num_modalities = num_modalities
        
        # 将 num_modalities 传入底层的 Cell 中
        self.Channel = ChannelCell(num_out_path, embed_size, num_modalities)
        self.Spatial = SpatailCell(num_out_path, embed_size, num_modalities)
        self.R2T_cross = R2TCell(num_out_path, embed_size, num_modalities)
        self.T2R_cross = T2RCell(num_out_path, embed_size, num_modalities)

    def forward(self, x1, x2, x3=None):
        path_prob = [None] * self.num_cell
        emb_lst = [None] * self.num_cell
        
        # 底层的 Cell 已经写好了兼容 x3=None 的逻辑，直接传入即可
        emb_lst[0], path_prob[0] = self.Channel(x1, x2, x3)
        emb_lst[1], path_prob[1] = self.Spatial(x1, x2, x3)
        emb_lst[2], path_prob[2] = self.R2T_cross(x1, x2, x3)
        emb_lst[3], path_prob[3] = self.T2R_cross(x1, x2, x3)
        
        all_path_prob = torch.stack(path_prob, dim=2)
        all_path_prob = all_path_prob / (all_path_prob.sum(dim=-1, keepdim=True) + self.eps)
        path_prob = [all_path_prob[:, :, i] for i in range(all_path_prob.size(2))]

        aggr_res_lst = []
        for i in range(self.num_out_path):
            res1 = 0
            res2 = 0
            if self.num_modalities == 3:
                res3 = 0 

            for j in range(self.num_cell):
                cur_path = unsqueeze3d(path_prob[j][:, i])

                if self.num_modalities == 2:
                    # 双模态逻辑
                    if emb_lst[j][0].dim() == 3:
                        cur_emb_1 = emb_lst[j][0].unsqueeze(1)
                        cur_emb_2 = emb_lst[j][1].unsqueeze(1)
                    else:   # 4
                        cur_emb_1 = emb_lst[j][0]
                        cur_emb_2 = emb_lst[j][1]
                    
                    res1 = res1 + cur_path * cur_emb_1
                    res2 = res2 + cur_path * cur_emb_2
                else:
                    # 三模态逻辑
                    if emb_lst[j][0].dim() == 3:
                        cur_emb_1 = emb_lst[j][0].unsqueeze(1)
                        cur_emb_2 = emb_lst[j][1].unsqueeze(1)
                        cur_emb_3 = emb_lst[j][2].unsqueeze(1)
                    else:   # 4
                        cur_emb_1 = emb_lst[j][0]
                        cur_emb_2 = emb_lst[j][1]
                        cur_emb_3 = emb_lst[j][2]
                    
                    res1 = res1 + cur_path * cur_emb_1
                    res2 = res2 + cur_path * cur_emb_2
                    res3 = res3 + cur_path * cur_emb_3
                
            # 根据模态数量，动态决定追加的列表长度
            if self.num_modalities == 2:
                aggr_res_lst.append([res1, res2])
            else:
                aggr_res_lst.append([res1, res2, res3])

        return aggr_res_lst


class DynamicFusion_Layer(nn.Module):
    def __init__(self, num_cell, num_out_path, embed_size, num_modalities=2):
        super(DynamicFusion_Layer, self).__init__()
        self.threshold = 0.0001
        self.eps = 1e-8
        self.num_cell = num_cell
        self.num_out_path = num_out_path
        self.num_modalities = num_modalities

        self.Channel = ChannelCell(num_out_path, embed_size, num_modalities)
        self.Spatial = SpatailCell(num_out_path, embed_size, num_modalities)
        self.R2T_cross = R2TCell(num_out_path, embed_size, num_modalities)
        self.T2R_cross = T2RCell(num_out_path, embed_size, num_modalities)

    def forward(self, aggr_embed):
        path_prob = [None] * self.num_cell
        emb_lst = [None] * self.num_cell

        # 拆分解包逻辑
        if self.num_modalities == 2:
            emb_lst[0], path_prob[0] = self.Channel(aggr_embed[0][0], aggr_embed[0][1])
            emb_lst[1], path_prob[1] = self.Spatial(aggr_embed[1][0], aggr_embed[1][1])
            emb_lst[2], path_prob[2] = self.R2T_cross(aggr_embed[2][0], aggr_embed[2][1])
            emb_lst[3], path_prob[3] = self.T2R_cross(aggr_embed[3][0], aggr_embed[3][1])
        else:
            emb_lst[0], path_prob[0] = self.Channel(aggr_embed[0][0], aggr_embed[0][1], aggr_embed[0][2])
            emb_lst[1], path_prob[1] = self.Spatial(aggr_embed[1][0], aggr_embed[1][1], aggr_embed[1][2])
            emb_lst[2], path_prob[2] = self.R2T_cross(aggr_embed[2][0], aggr_embed[2][1], aggr_embed[2][2])
            emb_lst[3], path_prob[3] = self.T2R_cross(aggr_embed[3][0], aggr_embed[3][1], aggr_embed[3][2])

        if self.num_out_path == 1:
            aggr_res_lst = []
            res1 = 0
            res2 = 0
            if self.num_modalities == 3:
                res3 = 0
                
            for j in range(self.num_cell):
                prob_unsqueeze = path_prob[j].unsqueeze(-1).unsqueeze(-1)
                
                if self.num_modalities == 2:
                    res1 += prob_unsqueeze * emb_lst[j][0]
                    res2 += prob_unsqueeze * emb_lst[j][1]
                else:
                    res1 += prob_unsqueeze * emb_lst[j][0]
                    res2 += prob_unsqueeze * emb_lst[j][1]
                    res3 += prob_unsqueeze * emb_lst[j][2]
            
            if self.num_modalities == 2:
                aggr_res_lst.append([res1, res2])
            else:
                aggr_res_lst.append([res1, res2, res3])
                
        else:
            all_path_prob = torch.stack(path_prob, dim=2)   
            all_path_prob = all_path_prob / (all_path_prob.sum(dim=-1, keepdim=True) + self.eps)

            path_prob = [all_path_prob[:, :, i] for i in range(all_path_prob.size(2))]
            aggr_res_lst = []
            
            for i in range(self.num_out_path):
                res1 = 0
                res2 = 0
                if self.num_modalities == 3:
                    res3 = 0
                    
                for j in range(self.num_cell):
                    cur_path = unsqueeze3d(path_prob[j][:, i])
                    
                    if self.num_modalities == 2:
                        res1 = res1 + cur_path * emb_lst[j][0]
                        res2 = res2 + cur_path * emb_lst[j][1]
                    else:
                        res1 = res1 + cur_path * emb_lst[j][0]
                        res2 = res2 + cur_path * emb_lst[j][1]
                        res3 = res3 + cur_path * emb_lst[j][2]
                    
                if self.num_modalities == 2:
                    aggr_res_lst.append([res1, res2])
                else:
                    aggr_res_lst.append([res1, res2, res3])

        return aggr_res_lst
