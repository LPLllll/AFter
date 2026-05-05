import torch
import torch.optim as optim
import numpy as np

# 引入 AFter 支持的 RGBT 数据集
from ltr.dataset import LasHeR_trainingSet, RGBT234, UniRTL
from ltr.data import processing, sampler, LTRLoader
from ltr.models.tracking import tamosnet
import ltr.models.loss as ltr_losses
import ltr.actors.tracking as actors
from ltr.trainers import LTRTrainer
import ltr.data.transforms as tfm
from ltr import MultiGPU
from ltr.models.loss.bbr_loss import GIoULoss

def run(settings):
    settings.description = 'TaMOs-Swin-Base-RGBT'
    settings.multi_gpu = True
    settings.batch_size = 2 # 根据显存调整
    settings.num_workers = 1
    fail_safe = True
    load_latest = True

    settings.print_interval = 1
    settings.save_checkpoint_freq = 10
    settings.normalize_mean = [0.485, 0.456, 0.406]
    settings.normalize_std = [0.229, 0.224, 0.225]
    settings.search_area_factor = 5.0
    settings.output_sigma_factor = 1 / 4
    settings.target_filter_sz = 1
    settings.feature_sz = (36, 24) # TaMOs Swin 默认设置
    # 注意：AFter 的 processing 通常假设方形输出，这里保留 TaMOs 的矩形设置，
    # 但需确保 processing_rgbt 能处理非方形，或者调整为方形 (比如 24,24)。
    # 如果报错尺寸不匹配，建议改为 settings.feature_sz = 24
    
    settings.output_sz = (16 * settings.feature_sz[0], 16 * settings.feature_sz[1])  # w, h
    settings.center_jitter_factor = {'train': 0., 'test': 4.5}
    settings.scale_jitter_factor = {'train': 0., 'test': 0.5}
    settings.hinge_threshold = 0.05
    
    # AFter RGBT 训练通常需要 2 train frames (1 RGB + 1 T 历史) ? 
    # 或者 TaMOs 逻辑是 1 frame。
    # 参照 AFter tompnet50_v1.py: num_train_frames = 2 (RGB, T各一帧作为模板?)
    # 但根据 TaMOsNet forward 的修改: 
    # train_imgs[:2] 是 RGB, train_imgs[2:] 是 T。
    # 所以 num_train_frames 应该设为 2 (即 2个时间步，每个时间步包含RGB和T，但在sampler里可能表现为叠加)
    # 修正：AFter 的 DiMPSampler_RGBT 通常返回 (RGB_train, T_train, RGB_test, T_test)
    # 这里我们保持 settings.num_train_frames = 2 以匹配 AFter 的处理逻辑
    settings.num_train_frames = 2 
    settings.num_test_frames = 1
    
    settings.num_encoder_layers = 6
    settings.num_decoder_layers = 6
    settings.frozen_backbone_layers = ['0', '1'] # Swin stage names
    settings.freeze_backbone_bn_layers = True

    settings.crop_type = 'inside_major'
    settings.max_scale_change = 1.5
    settings.max_gap = 200
    settings.train_samples_per_epoch = 40000
    settings.val_samples_per_epoch = 5000
    settings.val_epoch_interval = 4
    settings.num_epochs = 20

    settings.weight_giou = 1.0
    settings.weight_clf = 100.0
    settings.normalized_bbreg_coords = True
    settings.center_sampling_radius = 1.0
    
    settings.grad_clip_max_norm = 0.1
    settings.max_num_objects = 1

    # --- Datasets (RGBT) ---
    # 使用 AFter 提供的 LasHeR 路径变量
    unirtl_train = UniRTL(settings.env.UniRTL_dir, split='train')
    unirtl_val = UniRTL(settings.env.UniRTL_dir, split='val')

    # --- Data Transforms ---
    transform_joint = tfm.Transform(tfm.ToGrayscale(probability=0.05),
                                    tfm.RandomHorizontalFlip(probability=0.5))

    transform_train = tfm.Transform(
        tfm.RandomAffine(p_flip=0.5, max_rotation=1.0, max_scale=np.log(1.5)),
        tfm.ToTensorAndJitter(0.2),
        tfm.Normalize(mean=settings.normalize_mean, std=settings.normalize_std))

    transform_val = tfm.Transform(tfm.ToTensor(),
                                  tfm.Normalize(mean=settings.normalize_mean, std=settings.normalize_std))

    # --- Processing ---
    # 使用 AFter 的 RGBT 处理类
    output_sigma = settings.output_sigma_factor / settings.search_area_factor
    label_params = {'feature_sz': settings.feature_sz, 'sigma_factor': output_sigma,
                    'kernel_sz': settings.target_filter_sz}

    # 注意：这里调用 processing.LTRBDenseRegressionProcessing_rgbt 
    # 它是 AFter 专门为 RGBT 设计的，能够处理多模态输入并生成相应的 Target
    data_processing_train = processing.LTRBDenseRegressionProcessing_rgbt(
        search_area_factor=settings.search_area_factor,
        output_sz=settings.output_sz,
        center_jitter_factor=settings.center_jitter_factor,
        scale_jitter_factor=settings.scale_jitter_factor,
        crop_type=settings.crop_type,
        max_scale_change=settings.max_scale_change,
        mode='sequence',
        label_function_params=label_params,
        transform=transform_train,
        joint_transform=transform_joint,
        use_normalized_coords=settings.normalized_bbreg_coords,
        center_sampling_radius=settings.center_sampling_radius
    )

    data_processing_val = processing.LTRBDenseRegressionProcessing_rgbt(
        search_area_factor=settings.search_area_factor,
        output_sz=settings.output_sz,
        center_jitter_factor=settings.center_jitter_factor,
        scale_jitter_factor=settings.scale_jitter_factor,
        crop_type=settings.crop_type,
        max_scale_change=settings.max_scale_change,
        mode='sequence',
        label_function_params=label_params,
        transform=transform_val,
        joint_transform=transform_joint,
        use_normalized_coords=settings.normalized_bbreg_coords,
        center_sampling_radius=settings.center_sampling_radius
    )

    # --- Sampler ---
    # 使用 AFter 的 RGBT 采样器
    dataset_train = sampler.DiMPSampler_RGBT([unirtl_train], [1],
                                             samples_per_epoch=settings.train_samples_per_epoch,
                                             max_gap=settings.max_gap,
                                             num_test_frames=settings.num_test_frames,
                                             num_train_frames=settings.num_train_frames,
                                             processing=data_processing_train)

    loader_train = LTRLoader('train', dataset_train, training=True, batch_size=settings.batch_size,
                             num_workers=settings.num_workers,
                             shuffle=True, drop_last=True, stack_dim=1)

    dataset_val = sampler.DiMPSampler_RGBT([unirtl_val], [1],
                                           samples_per_epoch=settings.val_samples_per_epoch,
                                           max_gap=settings.max_gap,
                                           num_test_frames=settings.num_test_frames,
                                           num_train_frames=settings.num_train_frames,
                                           processing=data_processing_val)

    loader_val = LTRLoader('val', dataset_val, training=False, batch_size=settings.batch_size,
                           num_workers=settings.num_workers,
                           shuffle=False, drop_last=True, epoch_interval=settings.val_epoch_interval, stack_dim=1)

    # --- Network ---
    # 调用新的 tamosnet_swin_base_rgbt
    net = tamosnet.tamosnet_swin_base_rgbt(
        filter_size=settings.target_filter_sz, 
        backbone_pretrained=False,
        head_feat_blocks=0,
        head_feat_norm=True, 
        final_conv=True, 
        out_feature_dim=256,
        feature_sz=settings.feature_sz,
        frozen_backbone_layers=settings.frozen_backbone_layers,
        num_encoder_layers=settings.num_encoder_layers,
        num_decoder_layers=settings.num_decoder_layers,
        head_layer=['1', '2'],
        num_tokens=settings.max_num_objects, 
        label_enc='gaussian', 
        box_enc='ltrb_token',
        fpn_head_cls_output_mode=['low', 'high', 'trafo'],
        fpn_head_bbreg_output_mode=['low', 'high', 'trafo']
    )

    # Wrap for Multi-GPU
    if settings.multi_gpu:
        net = MultiGPU(net, dim=1)

    objective = {'giou': GIoULoss(), 'test_clf': ltr_losses.FocalLoss()}
    loss_weight = {'giou': settings.weight_giou, 'test_clf': settings.weight_clf}

    # Actor (保持 TaMOsActor)
    actor = actors.TaMOsActor(net=net, objective=objective, loss_weight=loss_weight, prob=True, fg_cls_loss=True)

    # --- Optimizer ---
    # 调整 Learning Rates，并加入 fusion_module 的参数
    # 参考 AFter 的设置，给 head 和 fusion 较高的学习率
    lr_w = 1.0 # 基础乘数
    
    param_list = [
        {'params': actor.net.head.parameters(), 'lr': lr_w * 1e-4},
        # 如果 TaMOs 的 Swin backbone 层命名不同，请检查 layer names。这里假设取最后几层微调。
        # Swin 的 layers 通常是 layers.0, layers.1, ...
        # 这里给予 backbone 较小的学习率
        {'params': actor.net.feature_extractor.parameters(), 'lr': lr_w * 2e-5},
    ]
    
    # 如果 fusion_module 存在，加入参数列表
    if hasattr(actor.net, 'fusion_module') and actor.net.fusion_module is not None:
        param_list.append({'params': actor.net.fusion_module.parameters(), 'lr': lr_w * 1e-4})

    optimizer = optim.AdamW(param_list, lr=2e-4, weight_decay=0.0001)

    lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, 80], gamma=0.2)

    # Trainer
    trainer = LTRTrainer(actor, [loader_train, loader_val], optimizer, settings, lr_scheduler,
                         freeze_backbone_bn_layers=settings.freeze_backbone_bn_layers)

    trainer.train(settings.num_epochs, load_latest=load_latest, fail_safe=fail_safe)