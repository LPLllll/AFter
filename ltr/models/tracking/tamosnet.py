import math,os
import torch
import torch.nn as nn
from collections import OrderedDict
import ltr.models.target_classifier.features as clf_features
import ltr.models.backbone as backbones
from ltr import model_constructor

import ltr.models.transformer.transformer as trans
import ltr.models.transformer.filter_predictor as fp
import ltr.models.transformer.heads as heads
# 引入 AFter 的融合模块
import ltr.models.transformer.hierarchical_attention as han

# 引入构建 Feature Block 所需的模块
from torchvision.models.resnet import Bottleneck
from ltr.models.layers.normalization import InstanceL2Norm
from ltr.models.layers.transform import InterpCat


def tamos_residual_bottleneck(feature_dim=256, input_dim=None, num_blocks=1, l2norm=True, final_conv=False, norm_scale=1.0, out_dim=None,
                        interp_cat=False, final_relu=False, final_pool=False):
    """
    Local implementation of residual_bottleneck for TaMOs that supports 'input_dim'.
    This allows handling backbones like Swin Transformer where output channels might not match 4*feature_dim.
    """
    if out_dim is None:
        out_dim = feature_dim
    
    # Default behavior matches AFter's features.py if input_dim is not provided
    if input_dim is None:
        input_dim = 4 * feature_dim

    feat_layers = []
    if interp_cat:
        feat_layers.append(InterpCat())
    
    in_planes = input_dim
    for i in range(num_blocks):
        # Determine output planes for the bottleneck block (which internally expands by 4)
        # We want the output of the block to be compatible with the next block or final conv.
        # If it's the last block and there's a final conv, we might keep it wide? 
        # But standard logic in AFter is:
        planes = feature_dim if i < num_blocks - 1 + int(final_conv) else out_dim // 4
        
        # torchvision Bottleneck signature: (inplanes, planes, stride=1, ...)
        # It produces output channels = planes * 4
        # It handles projection automatically if inplanes != planes * 4
        feat_layers.append(Bottleneck(in_planes, planes))
        in_planes = planes * 4
        
    if final_conv:
        feat_layers.append(nn.Conv2d(in_planes, out_dim, kernel_size=3, padding=1, bias=False))
        if final_relu:
            feat_layers.append(nn.ReLU(inplace=True))
        if final_pool:
            feat_layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
            
    if l2norm:
        feat_layers.append(InstanceL2Norm(scale=norm_scale))
        
    return nn.Sequential(*feat_layers)


class TaMOsNet(nn.Module):
    """The TaMOs network.
    Modified to support RGB+T fusion based on AFter logic.
    """

    def __init__(self, feature_extractor, head, head_layer, fusion_module=None):
        super().__init__()

        self.feature_extractor = feature_extractor
        self.head = head
        self.head_layer = [head_layer] if isinstance(head_layer, str) else head_layer
        self.output_layers = sorted(list(set(self.head_layer)))
        self.fusion_module = fusion_module

    def forward(self, train_imgs, test_imgs, train_bb, *args, **kwargs):
        """Runs the network.
        Modified to handle both RGB (original) and RGB+T (AFter style) inputs.
        """
        
        # 判断是否需要进行多模态处理 (依据是否传入了 fusion_module)
        if self.fusion_module is not None:
            # --- RGB+T Logic (Referencing AFter/ToMP) ---
            assert train_imgs.dim() == 5 and test_imgs.dim() == 5, 'Expect 5 dimensional inputs'
            
            # AFter 的数据切分逻辑: 
            # Train: 前2帧为RGB(Visible), 后2帧为T(Thermal)
            # Test: 前1帧为RGB(Visible), 后1帧为T(Thermal)
            train_imgs_v = train_imgs[:2, ...]
            test_imgs_v = test_imgs[:1, ...]
            train_imgs_t = train_imgs[2:, ...]
            test_imgs_t = test_imgs[1:, ...]

            # 分别提取骨干特征
            # Reshape to (Batch * Seq, C, H, W) for backbone
            train_feat_v = self.extract_backbone_features(train_imgs_v.reshape(-1, *train_imgs_v.shape[-3:]))
            test_feat_v = self.extract_backbone_features(test_imgs_v.reshape(-1, *test_imgs_v.shape[-3:]))
            train_feat_t = self.extract_backbone_features(train_imgs_t.reshape(-1, *train_imgs_t.shape[-3:]))
            test_feat_t = self.extract_backbone_features(test_imgs_t.reshape(-1, *test_imgs_t.shape[-3:]))

            # 执行特征融合
            # 注意：TaMOs 的 Head (FPNHead) 通常只接受单一特征流。
            # 为了复用 Head，我们在 Backbone 之后、Head 之前进行 Early Fusion。
            train_feat = self.fuse_features(train_feat_v, train_feat_t)
            test_feat = self.fuse_features(test_feat_v, test_feat_t)

        else:
            # --- Original RGB Only Logic ---
            assert train_imgs.dim() == 5 and test_imgs.dim() == 5, 'Expect 5 dimensional inputs'
            
            train_feat = self.extract_backbone_features(train_imgs.reshape(-1, *train_imgs.shape[-3:]))
            test_feat = self.extract_backbone_features(test_imgs.reshape(-1, *test_imgs.shape[-3:]))

        # Classification features preparation
        train_feat_head = self.get_backbone_head_feat(train_feat)
        test_feat_head = self.get_backbone_head_feat(test_feat)

        # Run head module
        test_scores, bbox_preds = self.head(train_feat_head, test_feat_head, train_bb, *args, **kwargs)

        return test_scores, bbox_preds

    def fuse_features(self, feat_v, feat_t):
        """Helper function to fuse feature dictionaries layer by layer."""
        fused_feat = OrderedDict()
        for layer_name in feat_v.keys():
            # [Fix] 支持 ModuleDict，根据 layer_name 选择对应的融合模块
            # 这是为了解决 Swin Backbone 不同层通道数不同（如256, 512）的问题
            if isinstance(self.fusion_module, nn.ModuleDict):
                if layer_name in self.fusion_module:
                    fused_feat[layer_name] = self.fusion_module[layer_name](feat_v[layer_name], feat_t[layer_name])
                else:
                    raise KeyError(f"Layer {layer_name} not found in fusion_module dict. Available: {self.fusion_module.keys()}")
            else:
                # 兼容旧逻辑：如果只有一个融合模块（通常只用于单一维度特征）
                fused_feat[layer_name] = self.fusion_module(feat_v[layer_name], feat_t[layer_name])
                
        return fused_feat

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
def tamosnet_resnet50(filter_size=4, head_layer='layer3', backbone_pretrained=True, head_feat_blocks=0, head_feat_norm=True,
                      final_conv=True, out_feature_dim=512, frozen_backbone_layers=(), nhead=8, num_encoder_layers=6,
                      num_decoder_layers=6, dim_feedforward=2048, feature_sz=18, num_tokens=10, label_enc='gaussian', box_enc='ltrb',
                      fpn_head_cls_output_mode=['high'], fpn_head_bbreg_output_mode=['high'], **kwargs):
    # Backbone
    backbone_net = backbones.resnet50(pretrained=backbone_pretrained, frozen_layers=frozen_backbone_layers)

    # Feature normalization
    norm_scale = math.sqrt(1.0 / (out_feature_dim * filter_size * filter_size))

    # Classifier features
    if head_layer == 'layer3':
        feature_dim = 256
    elif head_layer == 'layer4':
        feature_dim = 512
    elif isinstance(head_layer, list):
        if head_layer[-1] == 'layer3':
            feature_dim = 256
        elif head_layer[-1] == 'layer4':
            feature_dim = 512
    else:
        raise Exception

    head_feature_extractor = clf_features.residual_bottleneck(feature_dim=feature_dim,
                                                              num_blocks=head_feat_blocks, l2norm=head_feat_norm,
                                                              final_conv=final_conv, norm_scale=norm_scale,
                                                              out_dim=out_feature_dim)

    transformer = trans.Transformer(d_model=out_feature_dim, nhead=nhead, num_encoder_layers=num_encoder_layers,
                                    num_decoder_layers=num_decoder_layers, dim_feedforward=dim_feedforward)

    filter_predictor = fp.GOTFilterPredictor(transformer, feature_sz=feature_sz, num_tokens=num_tokens,
                                             label_enc=label_enc, box_enc=box_enc)

    classifier = heads.LinearFilterClassifier(num_channels=out_feature_dim)

    bb_regressor = heads.DenseBoxRegressor(num_channels=out_feature_dim)

    fpn = heads.FPN()

    head = heads.FPNHead(filter_predictor=filter_predictor, feature_extractor=head_feature_extractor,
                    classifier=classifier, bb_regressor=bb_regressor, fpn=fpn, head_layer=head_layer[-1],
                    cls_output_mode=fpn_head_cls_output_mode, bbreg_output_mode=fpn_head_bbreg_output_mode)


    # ToMP network
    net = TaMOsNet(feature_extractor=backbone_net, head=head, head_layer=head_layer)
    return net


@model_constructor
def tamosnet_swin_base(filter_size=4, head_layer='2', backbone_pretrained=True, head_feat_blocks=0, head_feat_norm=True,
                    final_conv=True, out_feature_dim=512, frozen_backbone_layers=(), nhead=8, num_encoder_layers=6,
                    num_decoder_layers=6, dim_feedforward=2048, feature_sz=18, num_tokens=10, label_enc='gaussian', box_enc='ltrb',
                    fpn_head_cls_output_mode=['high'], fpn_head_bbreg_output_mode=['high'], **kwargs):
    # Backbone
    backbone_net = backbones.swin_base384_flex(pretrained=backbone_pretrained, frozen_layers=frozen_backbone_layers)

    # Feature normalization
    norm_scale = math.sqrt(1.0 / (out_feature_dim * filter_size * filter_size))

    # Classifier features
    if head_layer == '2':
        feature_dim = 256
    elif head_layer == '3':
        feature_dim = 512
    elif isinstance(head_layer, list):
        if head_layer[-1] == '2':
            feature_dim = 256
        elif head_layer[-1] == '3':
            feature_dim = 512
    else:
        raise Exception

    head_feature_extractor = tamos_residual_bottleneck(input_dim=512, feature_dim=feature_dim,
                                                              num_blocks=head_feat_blocks, l2norm=head_feat_norm,
                                                              final_conv=final_conv, norm_scale=norm_scale,
                                                              out_dim=out_feature_dim)

    transformer = trans.Transformer(d_model=out_feature_dim, nhead=nhead, num_encoder_layers=num_encoder_layers,
                                    num_decoder_layers=num_decoder_layers, dim_feedforward=dim_feedforward)


    filter_predictor = fp.GOTFilterPredictor(transformer, feature_sz=feature_sz, num_tokens=num_tokens,
                                             label_enc=label_enc, box_enc=box_enc)

    classifier = heads.LinearFilterClassifier(num_channels=out_feature_dim)

    bb_regressor = heads.DenseBoxRegressor(num_channels=out_feature_dim)

    fpn = heads.FPN(high_res_layer='1', output_dim=256, input_dims=(256, 256))

    head = heads.FPNHead(filter_predictor=filter_predictor, feature_extractor=head_feature_extractor,
                         classifier=classifier, bb_regressor=bb_regressor, fpn=fpn, head_layer=head_layer[-1],
                         cls_output_mode=fpn_head_cls_output_mode, bbreg_output_mode=fpn_head_bbreg_output_mode)


    # TaMOs network
    net = TaMOsNet(feature_extractor=backbone_net, head=head, head_layer=head_layer)
    return net


@model_constructor
def tamosnet_swin_base_rgbt(filter_size=4, head_layer='2', backbone_pretrained=True, head_feat_blocks=0, head_feat_norm=True,
                    final_conv=True, out_feature_dim=512, frozen_backbone_layers=(), nhead=8, num_encoder_layers=6,
                    num_decoder_layers=6, dim_feedforward=2048, feature_sz=18, num_tokens=1, label_enc='gaussian', box_enc='ltrb',
                    fpn_head_cls_output_mode=['high'], fpn_head_bbreg_output_mode=['high'], **kwargs):
    """
    RGBT version of TaMOs with Swin backbone.
    """
    # Backbone
    backbone_net = backbones.swin_base384_flex(pretrained=backbone_pretrained, frozen_layers=frozen_backbone_layers)

    # Feature normalization
    norm_scale = math.sqrt(1.0 / (out_feature_dim * filter_size * filter_size))

    # Determine which layers are being used
    if isinstance(head_layer, str):
        head_layers_list = [head_layer]
    else:
        head_layers_list = head_layer

    # Check for feature dim compatibility mainly for the head feature extractor input
    # (Though we handled it dynamically with input_dim=512 below, this check remains from original logic)
    if head_layer == '2':
        feature_dim = 256
    elif head_layer == '3':
        feature_dim = 512
    elif isinstance(head_layer, list):
        if head_layer[-1] == '2':
            feature_dim = 256
        elif head_layer[-1] == '3':
            feature_dim = 512
    else:
        raise Exception

    # --- AFter style Fusion Module Setup ---
    # [Fix] Create a ModuleDict of fusion modules, one for each layer in head_layer.
    # We must match the embed_size to the channel count of the Swin output layer.
    # Swin Base Channels: Layer 0: 128, Layer 1: 256, Layer 2: 512, Layer 3: 1024
    swin_channels = {'0': 128, '1': 256, '2': 512, '3': 1024}
    
    fusion_modules = OrderedDict()
    for layer_name in head_layers_list:
        l_str = str(layer_name)
        if l_str in swin_channels:
            # Instantiate fusion module with correct embedding size
            fusion_modules[l_str] = han.DynamicFusionModule(embed_size=swin_channels[l_str])
        else:
            # Default fallback (likely 256)
            print(f"[Warning] Unknown layer {l_str} for Swin channels. Defaulting fusion to 256.")
            fusion_modules[l_str] = han.DynamicFusionModule(embed_size=256)
            
    han_fusion = nn.ModuleDict(fusion_modules)

    # USE LOCAL helper for Swin to support input_dim
    head_feature_extractor = tamos_residual_bottleneck(input_dim=512, feature_dim=feature_dim,
                                                              num_blocks=head_feat_blocks, l2norm=head_feat_norm,
                                                              final_conv=final_conv, norm_scale=norm_scale,
                                                              out_dim=out_feature_dim)

    transformer = trans.Transformer(d_model=out_feature_dim, nhead=nhead, num_encoder_layers=num_encoder_layers,
                                    num_decoder_layers=num_decoder_layers, dim_feedforward=dim_feedforward)


    filter_predictor = fp.GOTFilterPredictor(transformer, feature_sz=feature_sz, num_tokens=num_tokens,
                                             label_enc=label_enc, box_enc=box_enc)

    classifier = heads.LinearFilterClassifier(num_channels=out_feature_dim)

    bb_regressor = heads.DenseBoxRegressor(num_channels=out_feature_dim)

    fpn = heads.FPN(high_res_layer='1', output_dim=256, input_dims=(256, 256))

    head = heads.FPNHead(filter_predictor=filter_predictor, feature_extractor=head_feature_extractor,
                         classifier=classifier, bb_regressor=bb_regressor, fpn=fpn, head_layer=head_layer[-1],
                         cls_output_mode=fpn_head_cls_output_mode, bbreg_output_mode=fpn_head_bbreg_output_mode)


    # TaMOs network with Fusion
    net = TaMOsNet(feature_extractor=backbone_net, head=head, head_layer=head_layer, fusion_module=han_fusion)
    
    usepretrain = True
    # usepretrain = False
    if usepretrain:
        models_path = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
        pretrained_path = os.path.join(models_path, 'pretrained/tamos_swin_base.pth.tar')
        pretrainmodel = torch.load(pretrained_path)['net']
        net.load_state_dict(pretrainmodel, strict=False)

    return net