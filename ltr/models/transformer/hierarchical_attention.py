# import torch
# import torch.nn as nn
# import math
# import torch.nn.functional as F
# from torch.nn import init
# from .dftm_v2.Dynamicfusion import DynamicFusion_Layer0, DynamicFusion_Layer

# class IlluminationGate(nn.Module):
#     """
#     竞争型光照门控模块 (Competitive Illumination Gate)
#     """
#     def __init__(self, channels):
#         super(IlluminationGate, self).__init__()
#         self.gap = nn.AdaptiveAvgPool2d(1)
        
#         self.mlp = nn.Sequential(
#             nn.Linear(channels * 4, channels // 4),
#             nn.GELU(),
#             # 【核心修改】：输出 2 个值，分别代表 RGB 和 Low-light 的竞争得分
#             nn.Linear(channels // 4, 2) 
#         )

#     def forward(self, x_rgb, x_tir, x_low):
#         b, c, _, _ = x_rgb.shape
        
#         v_rgb = self.gap(x_rgb).view(b, c)
#         v_tir = self.gap(x_tir).view(b, c)
#         v_low = self.gap(x_low).view(b, c)
#         diff = torch.abs(v_rgb - v_low)
        
#         global_context = torch.cat([v_rgb, v_tir, v_low, diff], dim=1)
        
#         logits = self.mlp(global_context) # Shape: (B, 2)
        
#         # 【核心修改】：使用 Softmax 进行零和博弈
#         # 加入 0.5 的温度系数，促使权重在训练后期能够拉开差距
#         weights = F.softmax(logits / 0.5, dim=1) 
        
#         w_rgb = weights[:, 0].view(b, 1, 1, 1)
#         w_low = weights[:, 1].view(b, 1, 1, 1)
        
#         return w_rgb, w_low


# class DynamicFusionModule(nn.Module):
#     def __init__(self, num_layer_routing=3, num_cells=4, embed_size=256, num_modalities=2):
#         super(DynamicFusionModule, self).__init__()
#         self.num_modalities = num_modalities
        
#         if self.num_modalities == 3:
#             self.low_light_gate = IlluminationGate(embed_size)
#             self.last_g_low = None 

#         self.dynamic_fusion_l0 = DynamicFusion_Layer0(num_cells, num_cells, embed_size, num_modalities)
#         self.dynamic_fusion_l1 = DynamicFusion_Layer(num_cells, num_cells, embed_size, num_modalities)
#         self.dynamic_fusion_l2 = DynamicFusion_Layer(num_cells, 1, embed_size, num_modalities)

#     def forward(self, x1, x2, x3=None):
#         if self.num_modalities == 3 and x3 is not None:
#             # 1. 获取博弈权重
#             w_rgb, w_low = self.low_light_gate(x1, x2, x3)
            
#             # 记录 low-light 权重用于日志观察
#             self.last_g_low = w_low
            
#             # 2. 动态调节特征能量
#             # 【神来之笔】：为什么要乘 2.0？
#             # 因为 Softmax 初始状态下 w_rgb = 0.5, w_low = 0.5。
#             # 乘以 2.0 后，0.5 * 2.0 = 1.0。这意味着在训练的第一轮，
#             # x1 和 x3 都会以 100% 的原始能量进入融合模块，网络完全没有任何震荡！
#             # 随着训练，它会自动变成 (1.8 与 0.2) 这种此消彼长的状态。
#             x1 = x1 * (w_rgb * 2.0)
#             x3 = x3 * (w_low * 2.0)
            
#             # 注：x2 (TIR红外) 模态对光照免疫，作为稳定锚点不参与竞争，保持原样。

#             # 3. 正常进入融合
#             pairs_emb_lst1 = self.dynamic_fusion_l0(x1, x2, x3)
#             pairs_emb_lst2 = self.dynamic_fusion_l1(pairs_emb_lst1)
#             pairs_emb_lst3 = self.dynamic_fusion_l2(pairs_emb_lst2)
            
#             fusion_feat = pairs_emb_lst3[0][0] + pairs_emb_lst3[0][1] + pairs_emb_lst3[0][2]
#             return fusion_feat
            
#         else:
#             pairs_emb_lst1 = self.dynamic_fusion_l0(x1, x2)
#             pairs_emb_lst2 = self.dynamic_fusion_l1(pairs_emb_lst1)
#             pairs_emb_lst3 = self.dynamic_fusion_l2(pairs_emb_lst2)
            
#             fusion_feat = pairs_emb_lst3[0][0] + pairs_emb_lst3[0][1]
#             return fusion_feat
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from torch.nn import init
from .dftm_v2.Dynamicfusion import DynamicFusion_Layer0, DynamicFusion_Layer
# from .dftm_v2.Dynamicfusion_norouter import DynamicFusion_Layer0, DynamicFusion_Layer

class DynamicFusionModule(nn.Module):
    def __init__(self, num_layer_routing=3, num_cells=4, embed_size=256, num_modalities=2):
        super(DynamicFusionModule, self).__init__()
        self.num_modalities = num_modalities
        # 传递给下层
        self.dynamic_fusion_l0 = DynamicFusion_Layer0(num_cells, num_cells, embed_size, num_modalities)
        self.dynamic_fusion_l1 = DynamicFusion_Layer(num_cells, num_cells, embed_size, num_modalities)
        self.dynamic_fusion_l2 = DynamicFusion_Layer(num_cells, 1, embed_size, num_modalities)

    def forward(self, x1, x2, x3=None):
        if self.num_modalities == 2:
            pairs_emb_lst1 = self.dynamic_fusion_l0(x1, x2)
            pairs_emb_lst2 = self.dynamic_fusion_l1(pairs_emb_lst1)
            pairs_emb_lst3 = self.dynamic_fusion_l2(pairs_emb_lst2)
            # 原汁原味的简单相加
            return pairs_emb_lst3[0][0] + pairs_emb_lst3[0][1]
        else:
            pairs_emb_lst1 = self.dynamic_fusion_l0(x1, x2, x3)
            pairs_emb_lst2 = self.dynamic_fusion_l1(pairs_emb_lst1)
            pairs_emb_lst3 = self.dynamic_fusion_l2(pairs_emb_lst2)
            # 三模态相加基线
            return pairs_emb_lst3[0][0] + pairs_emb_lst3[0][1] + pairs_emb_lst3[0][2]

# # 消融1：去掉第二层
# class DynamicFusionModule(nn.Module):
#     def __init__(self, num_layer_routing=3, num_cells=4, embed_size=256):
#         super(DynamicFusionModule, self).__init__()
#         self.num_cells = num_cells = 4
#         self.dynamic_fusion_l0 = DynamicFusion_Layer0(num_cells, num_cells, embed_size)
#         self.dynamic_fusion_l2 = DynamicFusion_Layer(num_cells, 1, embed_size)

    
#     def forward(self, x1,x2,vis_weight=False):
#         #input_cat = torch.cat([input_feat_v,input_feat_i],1)
#         pairs_emb_lst1 = self.dynamic_fusion_l0(x1,x2,vis_weight)
#         pairs_emb_lst3 = self.dynamic_fusion_l2(pairs_emb_lst1,vis_weight)
        
#         feat1 = pairs_emb_lst3[0][0] #+ x1
#         feat2 = pairs_emb_lst3[0][1] #+ x2
#         fusion_feat = feat1 + feat2

#         return fusion_feat

# # 消融2：增加一层中间层
# class DynamicFusionModule(nn.Module):
#     def __init__(self, num_layer_routing=3, num_cells=4, embed_size=256):
#         super(DynamicFusionModule, self).__init__()
#         self.num_cells = num_cells = 4
#         self.dynamic_fusion_l0 = DynamicFusion_Layer0(num_cells, num_cells, embed_size)
#         self.dynamic_fusion_l1 = DynamicFusion_Layer(num_cells, num_cells, embed_size)
#         self.dynamic_fusion_l2 = DynamicFusion_Layer(num_cells, num_cells, embed_size)
#         self.dynamic_fusion_l3 = DynamicFusion_Layer(num_cells, 1, embed_size)

    
#     def forward(self, x1,x2,vis_weight=False):
#         #input_cat = torch.cat([input_feat_v,input_feat_i],1)
#         pairs_emb_lst1 = self.dynamic_fusion_l0(x1,x2,vis_weight)
#         pairs_emb_lst2 = self.dynamic_fusion_l1(pairs_emb_lst1,vis_weight)
#         pairs_emb_lst3 = self.dynamic_fusion_l2(pairs_emb_lst2,vis_weight)
#         pairs_emb_lst4 = self.dynamic_fusion_l3(pairs_emb_lst3,vis_weight)
        
#         feat1 = pairs_emb_lst4[0][0] #+ x1
#         feat2 = pairs_emb_lst4[0][1] #+ x2
#         fusion_feat = feat1 + feat2

#         return fusion_feat
    
# # 消融3：移除Router
# class DynamicFusionModule(nn.Module):
#     def __init__(self, num_layer_routing=3, num_cells=4, embed_size=256):
#         super(DynamicFusionModule, self).__init__()
#         self.num_cells = num_cells = 4
#         self.dynamic_fusion_l0 = DynamicFusion_Layer0(num_cells, num_cells, embed_size)
#         self.dynamic_fusion_l1 = DynamicFusion_Layer(num_cells, num_cells, embed_size)
#         self.dynamic_fusion_l2 = DynamicFusion_Layer(num_cells, 1, embed_size)

    
#     def forward(self, x1,x2,vis_weight=False):
#         #input_cat = torch.cat([input_feat_v,input_feat_i],1)
#         pairs_emb_lst1 = self.dynamic_fusion_l0(x1,x2,vis_weight)
#         pairs_emb_lst2 = self.dynamic_fusion_l1(pairs_emb_lst1,vis_weight)
#         pairs_emb_lst3 = self.dynamic_fusion_l2(pairs_emb_lst2,vis_weight)
        
#         feat1 = pairs_emb_lst3[0][0] #+ x1
#         feat2 = pairs_emb_lst3[0][1] #+ x2
#         fusion_feat = feat1 + feat2

#         return fusion_feat