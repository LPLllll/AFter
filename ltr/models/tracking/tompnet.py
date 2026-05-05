import math,sys,os
import torch.nn as nn
from collections import OrderedDict

import ltr.models.target_classifier.features as clf_features
import ltr.models.backbone as backbones
from ltr import model_constructor
from ltr.admin import loading
import ltr.models.transformer.transformer as trans
import ltr.models.transformer.hierarchical_attention as han
import ltr.models.transformer.filter_predictor as fp
import ltr.models.transformer.heads as heads
import pdb
import torch
import torch.nn.functional as F


class AFter(nn.Module):
    def __init__(self, feature_extractor, head, head_layer, modalities=['rgb', 'tir']):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.head = head
        self.head_layer = [head_layer] if isinstance(head_layer, str) else head_layer
        self.output_layers = sorted(list(set(self.head_layer)))
        self.modalities = modalities
        self.num_modalities = len(modalities)

    def get_positional_encoding(self, feat):
        nframes, nseq, _, h, w = feat.shape

        mask = torch.zeros((nframes * nseq, h, w), dtype=torch.bool, device=feat.device)
        pos = self.pos_encoding(mask)

        return pos.reshape(nframes, nseq, -1, h, w)

    def forward(self, train_imgs, test_imgs, train_bb, *args, **kwargs):
        # 自动计算实际帧数
        num_train_frames = train_bb.shape[0] if train_bb.dim() == 3 else train_imgs.shape[0] // self.num_modalities
        num_test_frames = test_imgs.shape[0] // self.num_modalities
        
        # 不管传来的是什么模态组合，第一部分交给 x1，第二部分交给 x2
        train_imgs_1 = train_imgs[:num_train_frames,...]
        test_imgs_1 = test_imgs[:num_test_frames,...]
        train_imgs_2 = train_imgs[num_train_frames : 2*num_train_frames,...]
        test_imgs_2 = test_imgs[num_test_frames : 2*num_test_frames,...] 

        train_feat_1 = self.extract_backbone_features(train_imgs_1.reshape(-1, *train_imgs_1.shape[-3:]))
        test_feat_1 = self.extract_backbone_features(test_imgs_1.reshape(-1, *test_imgs_1.shape[-3:]))
        train_feat_2 = self.extract_backbone_features(train_imgs_2.reshape(-1, *train_imgs_2.shape[-3:]))
        test_feat_2 = self.extract_backbone_features(test_imgs_2.reshape(-1, *test_imgs_2.shape[-3:]))
        
        train_feat_head_1 = self.get_backbone_head_feat(train_feat_1)
        test_feat_head_1 = self.get_backbone_head_feat(test_feat_1)
        train_feat_head_2 = self.get_backbone_head_feat(train_feat_2)
        test_feat_head_2 = self.get_backbone_head_feat(test_feat_2)

        if self.num_modalities == 3:
            train_imgs_3 = train_imgs[2*num_train_frames:,...]
            test_imgs_3 = test_imgs[2*num_test_frames:,...]
            train_feat_3 = self.extract_backbone_features(train_imgs_3.reshape(-1, *train_imgs_3.shape[-3:]))
            test_feat_3 = self.extract_backbone_features(test_imgs_3.reshape(-1, *test_imgs_3.shape[-3:]))
            kwargs['train_feat_head_3'] = self.get_backbone_head_feat(train_feat_3)
            kwargs['test_feat_head_3'] = self.get_backbone_head_feat(test_feat_3)

        return self.head(train_feat_head_1, train_feat_head_2, test_feat_head_1, test_feat_head_2, train_bb, *args, **kwargs)
        
    def get_backbone_head_feat(self, backbone_feat):
        feat = OrderedDict({l: backbone_feat[l] for l in self.head_layer})
        if len(self.head_layer) == 1:
            return feat[self.head_layer[0]]
        return feat

    def extract_head_feat(self, backbone_feat):
        return self.head.extract_head_feat(self.get_backbone_clf_feat(backbone_feat))

    def extract_backbone_features(self, im, layers=None):
        if layers is None:
            layers = self.output_layers
        return self.feature_extractor(im, layers)

    def extract_features(self, im, layers=None):
        if layers is None:
            layers = ['head']
        if 'head' not in layers:
            return self.feature_extractor(im, layers)
        backbone_layers = sorted(list(set([l for l in layers + self.head_layer if l != 'head'])))
        all_feat = self.feature_extractor(im, backbone_layers)
        all_feat['classification'] = self.extract_head_feat(all_feat)
        return OrderedDict({l: all_feat[l] for l in layers})



@model_constructor
def tompnet50(filter_size=4, head_layer='layer3', backbone_pretrained=True, head_feat_blocks=0, head_feat_norm=True,
              final_conv=True, out_feature_dim=512, frozen_backbone_layers=(), nhead=8, num_encoder_layers=6,
              num_decoder_layers=6, dim_feedforward=2048, feature_sz=18, use_test_frame_encoding=False):
    # Backbone
    backbone_net = backbones.resnet50(pretrained=backbone_pretrained, frozen_layers=frozen_backbone_layers)

    # Feature normalization
    norm_scale = math.sqrt(1.0 / (out_feature_dim * filter_size * filter_size))

    # Classifier features
    if head_layer == 'layer3':
        feature_dim = 256
    elif head_layer == 'layer4':
        feature_dim = 512
    else:
        raise Exception

    head_feature_extractor = clf_features.residual_bottleneck(feature_dim=feature_dim,
                                                              num_blocks=head_feat_blocks, l2norm=head_feat_norm,
                                                              final_conv=final_conv, norm_scale=norm_scale,
                                                              out_dim=out_feature_dim)

    transformer = trans.Transformer(d_model=out_feature_dim, nhead=nhead, num_encoder_layers=num_encoder_layers,
                                    num_decoder_layers=num_decoder_layers, dim_feedforward=dim_feedforward)


    filter_predictor = fp.FilterPredictor(transformer, feature_sz=feature_sz,
                                          use_test_frame_encoding=use_test_frame_encoding)

    classifier = heads.LinearFilterClassifier(num_channels=out_feature_dim)

    bb_regressor = heads.DenseBoxRegressor(num_channels=out_feature_dim)

    head = heads.Head(filter_predictor=filter_predictor, feature_extractor=head_feature_extractor,
                      classifier=classifier, bb_regressor=bb_regressor)

    # ToMP network
    net = AFter(feature_extractor=backbone_net, head=head, head_layer=head_layer)
    return net
    
@model_constructor
def tompnet50_rgbt(filter_size=1, head_layer='layer3', backbone_pretrained=True, head_feat_blocks=0, head_feat_norm=True,
              final_conv=True, out_feature_dim=256, frozen_backbone_layers=['conv1', 'bn1', 'layer1', 'layer2'], nhead=8, num_encoder_layers=6,
              num_decoder_layers=6,fia_layers=1, dim_feedforward=2048, feature_sz=18, use_test_frame_encoding=False):
    # Backbone
    backbone_net = backbones.resnet50(pretrained=backbone_pretrained, frozen_layers=frozen_backbone_layers)

    # Feature normalization
    norm_scale = math.sqrt(1.0 / (out_feature_dim * filter_size * filter_size))

    # Classifier features
    if head_layer == 'layer3':
        feature_dim = 256
    elif head_layer == 'layer4':
        feature_dim = 512
    else:
        raise Exception
    #pdb.set_trace()
    head_feature_extractor = clf_features.residual_bottleneck(feature_dim=feature_dim,
                                                              num_blocks=head_feat_blocks, l2norm=head_feat_norm,
                                                              final_conv=final_conv, norm_scale=norm_scale,
                                                              out_dim=out_feature_dim)
    #pdb.set_trace()
    transformer = trans.Transformer(d_model=out_feature_dim, nhead=nhead, num_encoder_layers=num_encoder_layers,
                                    num_decoder_layers=num_decoder_layers, dim_feedforward=dim_feedforward)

    han_fusion = han.DynamicFusionModule()

    filter_predictor = fp.FilterPredictor(transformer, feature_sz=feature_sz,
                                          use_test_frame_encoding=use_test_frame_encoding)

    classifier = heads.LinearFilterClassifier(num_channels=out_feature_dim)

    bb_regressor = heads.DenseBoxRegressor(num_channels=out_feature_dim)

    head = heads.Head(filter_predictor=filter_predictor, feature_extractor=head_feature_extractor,
                      classifier=classifier, bb_regressor=bb_regressor,modals_fusion=han_fusion)
    # ToMP network
    net = AFter(feature_extractor=backbone_net, head=head, head_layer=head_layer)

    usepretrain = True
    # usepretrain = False
    if usepretrain:
        models_path = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
        pretrained_path = os.path.join(models_path, 'pretrained/tomp50.pth.tar')
        pretrainmodel = torch.load(pretrained_path)['net']
        net.load_state_dict(pretrainmodel, strict=False)
    return net

@model_constructor
def tompnet50_rgbt2(filter_size=1, head_layer='layer3', backbone_pretrained=True, head_feat_blocks=0, head_feat_norm=True,
              final_conv=True, out_feature_dim=256, frozen_backbone_layers=['conv1', 'bn1', 'layer1', 'layer2'], nhead=8, num_encoder_layers=6,
              num_decoder_layers=6, fia_layers=1, dim_feedforward=2048, feature_sz=18, use_test_frame_encoding=False,
              modalities=['rgb', 'tir']): # THREE-MODALITY ADAPTATION: 默认开启三模态
    
    # 1. Backbone: ResNet50
    backbone_net = backbones.resnet50(pretrained=backbone_pretrained, frozen_layers=frozen_backbone_layers)

    # Feature normalization
    norm_scale = math.sqrt(1.0 / (out_feature_dim * filter_size * filter_size))

    # Classifier features
    if head_layer == 'layer3':
        feature_dim = 256
    elif head_layer == 'layer4':
        feature_dim = 512
    else:
        raise Exception

    head_feature_extractor = clf_features.residual_bottleneck(feature_dim=feature_dim,
                                                              num_blocks=head_feat_blocks, l2norm=head_feat_norm,
                                                              final_conv=final_conv, norm_scale=norm_scale,
                                                              out_dim=out_feature_dim)
    
    transformer = trans.Transformer(d_model=out_feature_dim, nhead=nhead, num_encoder_layers=num_encoder_layers,
                                    num_decoder_layers=num_decoder_layers, dim_feedforward=dim_feedforward)

    han_fusion = han.DynamicFusionModule(num_modalities=len(modalities))

    filter_predictor = fp.FilterPredictor(transformer, feature_sz=feature_sz,
                                          use_test_frame_encoding=use_test_frame_encoding)

    classifier = heads.LinearFilterClassifier(num_channels=out_feature_dim)

    bb_regressor = heads.DenseBoxRegressor(num_channels=out_feature_dim)

    head = heads.Head(filter_predictor=filter_predictor, feature_extractor=head_feature_extractor,
                      classifier=classifier, bb_regressor=bb_regressor, modals_fusion=han_fusion)
    
    net = AFter(feature_extractor=backbone_net, head=head, head_layer=head_layer, modalities=modalities)

    usepretrain = True
    if usepretrain:
        import os
        models_path = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
        pretrained_path = os.path.join(models_path, 'pretrained/tomp50.pth.tar')
        if os.path.exists(pretrained_path):
            pretrainmodel = torch.load(pretrained_path)['net']
            # 使用 strict=False，完美加载 Backbone 和 Head 的权重
            net.load_state_dict(pretrainmodel, strict=False)
            print("Successfully loaded pretrained weights for tompnet50_rgbt2 (strict=False)")
            
    return net

@model_constructor
def tompnet_tamos_swin_base_rgbt(filter_size=1, head_layer='layer3', backbone_pretrained=True, head_feat_blocks=0, head_feat_norm=True,
              final_conv=True, out_feature_dim=256, frozen_backbone_layers=['conv1', 'bn1', 'layer1', 'layer2'], nhead=8, num_encoder_layers=6,
              num_decoder_layers=6, fia_layers=1, dim_feedforward=2048, feature_sz=18, use_test_frame_encoding=False):
    
    import os
    # 局部导入适配器，不影响原代码空间
    from ltr.models.backbone.tamos_swin_adapter import TaMOsSwinWrapper
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir))) 
    
    # 【配置】TaMOs-SwinBase 的跟踪预训练权重绝对路径
    tamos_path = os.path.join(project_root, 'pretrained',  'tamos_swin_base.pth.tar')
    if not backbone_pretrained:
        tamos_path = None

    # ============ 替换 Backbone ============
    backbone_net = TaMOsSwinWrapper(pretrained_path=tamos_path, frozen_layers=frozen_backbone_layers)
    # =======================================

    # 后续组件与 ResNet 实例构建完全一致 (无任何改动)
    norm_scale = math.sqrt(1.0 / (out_feature_dim * filter_size * filter_size))

    if head_layer == 'layer3':
        feature_dim = 256
    elif head_layer == 'layer4':
        feature_dim = 512
    else:
        raise Exception

    head_feature_extractor = clf_features.residual_bottleneck(feature_dim=feature_dim,
                                                              num_blocks=head_feat_blocks, l2norm=head_feat_norm,
                                                              final_conv=final_conv, norm_scale=norm_scale,
                                                              out_dim=out_feature_dim)
    
    transformer = trans.Transformer(d_model=out_feature_dim, nhead=nhead, num_encoder_layers=num_encoder_layers,
                                    num_decoder_layers=num_decoder_layers, dim_feedforward=dim_feedforward)

    han_fusion = han.DynamicFusionModule(
        num_cells=4, 
        embed_size=out_feature_dim
    )

    filter_predictor = fp.FilterPredictor(transformer, feature_sz=feature_sz,
                                          use_test_frame_encoding=use_test_frame_encoding)

    classifier = heads.LinearFilterClassifier(num_channels=out_feature_dim)

    bb_regressor = heads.DenseBoxRegressor(num_channels=out_feature_dim)

    head = heads.Head(filter_predictor=filter_predictor, feature_extractor=head_feature_extractor,
                      classifier=classifier, bb_regressor=bb_regressor, modals_fusion=han_fusion)
    
    # 实例化终态模型
    net = AFter(feature_extractor=backbone_net, head=head, head_layer=head_layer)

    # 尝试加载后续 Head / Fusion 模块的预训练权重（通过 strict=False 忽略 backbone 的不匹配）
    usepretrain = True
    if usepretrain:
        models_dir = os.path.dirname(current_dir)
        pretrained_path = os.path.join(models_dir, 'pretrained', 'tomp50.pth.tar')
        if os.path.exists(pretrained_path):
            pretrainmodel = torch.load(pretrained_path)['net']
            net.load_state_dict(pretrainmodel, strict=False)

    return net

@model_constructor
def tompnet101(filter_size=1, head_layer='layer3', backbone_pretrained=True, head_feat_blocks=0, head_feat_norm=True,
               final_conv=True, out_feature_dim=512, frozen_backbone_layers=(), nhead=8, num_encoder_layers=6,
               num_decoder_layers=6, dim_feedforward=2048, feature_sz=18, use_test_frame_encoding=True):
    # Backbone
    backbone_net = backbones.resnet101(pretrained=backbone_pretrained, frozen_layers=frozen_backbone_layers)

    # Feature normalization
    norm_scale = math.sqrt(1.0 / (out_feature_dim * filter_size * filter_size))

    # Classifier features
    if head_layer == 'layer3':
        feature_dim = 256
    elif head_layer == 'layer4':
        feature_dim = 512
    else:
        raise Exception

    head_feature_extractor = clf_features.residual_bottleneck(feature_dim=feature_dim,
                                                              num_blocks=head_feat_blocks, l2norm=head_feat_norm,
                                                              final_conv=final_conv, norm_scale=norm_scale,
                                                              out_dim=out_feature_dim)

    transformer = trans.Transformer(d_model=out_feature_dim, nhead=nhead, num_encoder_layers=num_encoder_layers,
                                    num_decoder_layers=num_decoder_layers, dim_feedforward=dim_feedforward)


    filter_predictor = fp.FilterPredictor(transformer, feature_sz=feature_sz,
                                          use_test_frame_encoding=use_test_frame_encoding)

    classifier = heads.LinearFilterClassifier(num_channels=out_feature_dim)

    bb_regressor = heads.DenseBoxRegressor(num_channels=out_feature_dim)

    head = heads.Head(filter_predictor=filter_predictor, feature_extractor=head_feature_extractor,
                      classifier=classifier, bb_regressor=bb_regressor)


    # load pretrained model

    # ToMP network
    net = AFter(feature_extractor=backbone_net, head=head, head_layer=head_layer)
    return net

@model_constructor
def tompnet101_rgbt(filter_size=1, head_layer='layer3', backbone_pretrained=True, head_feat_blocks=0,
                    head_feat_norm=True,
                    final_conv=True, out_feature_dim=256, frozen_backbone_layers=['conv1', 'bn1', 'layer1', 'layer2'],
                    nhead=8, num_encoder_layers=6,
                    num_decoder_layers=6, fia_layers=1, dim_feedforward=2048, feature_sz=18,
                    use_test_frame_encoding=False):
    # 1. Backbone: ResNet101
    backbone_net = backbones.resnet101(pretrained=backbone_pretrained, frozen_layers=frozen_backbone_layers)

    # Feature normalization
    norm_scale = math.sqrt(1.0 / (out_feature_dim * filter_size * filter_size))

    # 2. Classifier features (ResNet101 Layer3 output is 1024 channels, same as ResNet50)
    if head_layer == 'layer3':
        feature_dim = 256  # residual_bottleneck treats this as input 4*256 = 1024
    elif head_layer == 'layer4':
        feature_dim = 512
    else:
        raise Exception

    head_feature_extractor = clf_features.residual_bottleneck(feature_dim=feature_dim,
                                                              num_blocks=head_feat_blocks, l2norm=head_feat_norm,
                                                              final_conv=final_conv, norm_scale=norm_scale,
                                                              out_dim=out_feature_dim)

    transformer = trans.Transformer(d_model=out_feature_dim, nhead=nhead, num_encoder_layers=num_encoder_layers,
                                    num_decoder_layers=num_decoder_layers, dim_feedforward=dim_feedforward)

    han_fusion = han.DynamicFusionModule()

    filter_predictor = fp.FilterPredictor(transformer, feature_sz=feature_sz,
                                          use_test_frame_encoding=use_test_frame_encoding)

    classifier = heads.LinearFilterClassifier(num_channels=out_feature_dim)

    bb_regressor = heads.DenseBoxRegressor(num_channels=out_feature_dim)

    head = heads.Head(filter_predictor=filter_predictor, feature_extractor=head_feature_extractor,
                      classifier=classifier, bb_regressor=bb_regressor, modals_fusion=han_fusion)

    # 3. Build AFter Network
    net = AFter(feature_extractor=backbone_net, head=head, head_layer=head_layer)

    usepretrain = True
    # usepretrain = False
    if usepretrain:
        models_path = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
        pretrained_path = os.path.join(models_path, 'pretrained/tomp101.pth.tar')
        pretrainmodel = torch.load(pretrained_path)['net']
        net.load_state_dict(pretrainmodel, strict=False)

    return net

