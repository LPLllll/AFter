import torch.optim as optim

from ltr.dataset import RGBT234, RGBT210, GTOT, LasHeR_better,LasHeR,MSCOCOSeq,Lasot,Got10k,TrackingNet,LasHeR_trainingSet,LasHeR_testingSet,VTUAV,UniRTL
from ltr.data import processing, sampler, LTRLoader
from ltr.models.tracking import tompnet
import ltr.models.loss as ltr_losses
import ltr.actors.tracking as actors
from ltr.trainers import LTRTrainer
import ltr.data.transforms as tfm
from ltr import MultiGPU
from ltr.models.loss.bbr_loss import GIoULoss
import pdb

def run(settings):
    settings.description = 'ToMP50'
    settings.batch_size = 4
    settings.num_workers = 1
    settings.multi_gpu = True
    settings.use_gpu = True

    # =================================================================
    # 【核心修改区】：模态控制台
    # 你可以在这里任选双模态或三模态，例如：
    # 三模态: ['rgb', 'tir', 'low']
    # 双模态: ['rgb', 'tir'] 或 ['rgb', 'low'] 或 ['tir', 'low']
    # =================================================================
    settings.modalities = ['rgb', 'tir', 'low']

    settings.print_interval = 1
    settings.normalize_mean = [0.485, 0.456, 0.406]
    settings.normalize_std = [0.229, 0.224, 0.225]
    settings.search_area_factor = 5.0
    settings.output_sigma_factor = 1/4
    settings.target_filter_sz = 1
    settings.feature_sz = 18
    settings.output_sz = settings.feature_sz * 16
    settings.center_jitter_factor = {'train': 0., 'test': 4.5}
    settings.scale_jitter_factor = {'train': 0., 'test': 0.5}
    settings.hinge_threshold = 0.05
    settings.num_train_frames = 2
    settings.num_test_frames = 1
    settings.num_encoder_layers = 6
    settings.num_decoder_layers = 6
    settings.frozen_backbone_layers = ['conv1', 'bn1', 'layer1', 'layer2']
    settings.freeze_backbone_bn_layers = True

    settings.crop_type = 'inside_major'
    settings.max_scale_change = 1.5
    settings.max_gap = 200
    settings.train_samples_per_epoch = 40000
    settings.val_samples_per_epoch = 5000
    settings.val_epoch_interval = 2
    settings.num_epochs = 20

    settings.weight_giou = 1.0
    settings.weight_clf = 100.0
    settings.normalized_bbreg_coords = True
    settings.center_sampling_radius = 1.0
    settings.use_test_frame_encoding = False  # Set to True to use the same as in the paper but is less stable to train.
    settings.UniRTL_dir = R"D:\AFter-main\datasets\UniRTL"
    settings.LasHeR_dir = R"D:\AFter-main\datasets\LasHeR0327" 

    # 【修改点】：用 modalities 列表替换 use_lowlight=True
    unirtl_train = UniRTL(settings.env.UniRTL_dir, split='train', modalities=settings.modalities)
    unirtl_val = UniRTL(settings.env.UniRTL_dir, split='val', modalities=settings.modalities)
    # LasHeR_train = LasHeR_trainingSet(settings.env.LasHeR_trainingSet_dir)
    # LasHeR_val = LasHeR_testingSet(settings.env.LasHeR_testingSet_dir) 

    # Data transform
    transform_joint = tfm.Transform(tfm.ToGrayscale(probability=0.05),
                                    tfm.RandomHorizontalFlip(probability=0.5))
    transform_train = tfm.Transform(tfm.ToTensorAndJitter(0.2),
                                    tfm.Normalize(mean=settings.normalize_mean, std=settings.normalize_std))

    transform_val = tfm.Transform(tfm.ToTensor(),
                                  tfm.Normalize(mean=settings.normalize_mean, std=settings.normalize_std))

    # The tracking pairs processing module
    output_sigma = settings.output_sigma_factor / settings.search_area_factor
    label_params = {'feature_sz': settings.feature_sz, 'sigma_factor': output_sigma, 'kernel_sz': settings.target_filter_sz}

    data_processing_train = processing.LTRBDenseRegressionProcessing_rgbt(search_area_factor=settings.search_area_factor,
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
                                                                         center_sampling_radius=settings.center_sampling_radius)

    data_processing_val = processing.LTRBDenseRegressionProcessing_rgbt(search_area_factor=settings.search_area_factor,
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
                                                                       center_sampling_radius=settings.center_sampling_radius)

    # Train sampler and loader
    dataset_train = sampler.DiMPSampler_RGBT([unirtl_train], [1],
                                        samples_per_epoch=settings.train_samples_per_epoch, max_gap=settings.max_gap,
                                        num_test_frames=settings.num_test_frames, num_train_frames=settings.num_train_frames,
                                        processing=data_processing_train)

    loader_train = LTRLoader('train', dataset_train, training=True, batch_size=settings.batch_size, num_workers=settings.num_workers,
                             shuffle=True, drop_last=True, stack_dim=1, pin_memory=True)

    # Validation samplers and loaders
    dataset_val = sampler.DiMPSampler_RGBT([unirtl_val], [1], samples_per_epoch=settings.val_samples_per_epoch,
                                      max_gap=settings.max_gap, num_test_frames=settings.num_test_frames,
                                      num_train_frames=settings.num_train_frames, processing=data_processing_val)

    loader_val = LTRLoader('val', dataset_val, training=False, batch_size=settings.batch_size, num_workers=settings.num_workers,
                           shuffle=False, drop_last=True, epoch_interval=settings.val_epoch_interval, stack_dim=1, pin_memory=True)

    # Create network and actor
    # 【修改点】：将 modalities 传给网络，移除 use_lowlight=True
    net = tompnet.tompnet50_rgbt2(filter_size=settings.target_filter_sz, backbone_pretrained=False, head_feat_blocks=0,
                            head_feat_norm=True, final_conv=True, out_feature_dim=256, feature_sz=settings.feature_sz,
                            frozen_backbone_layers=settings.frozen_backbone_layers,
                            num_encoder_layers=settings.num_encoder_layers,
                            num_decoder_layers=settings.num_decoder_layers,                       
                            use_test_frame_encoding=settings.use_test_frame_encoding,
                            modalities=settings.modalities)


    # Wrap the network for multi GPU training
    if settings.multi_gpu:
        net = MultiGPU(net, dim=1)

    objective = {'giou': GIoULoss(), 'test_clf': ltr_losses.LBHinge(threshold=settings.hinge_threshold)}

    loss_weight = {'giou': settings.weight_giou, 'test_clf': settings.weight_clf}

    actor = actors.ToMPActor(net=net, objective=objective, loss_weight=loss_weight)

    # Optimizer
    lr_w=1e-1
    optimizer = optim.AdamW([
        {'params': actor.net.head.filter_predictor.parameters(), 'lr': lr_w*1e-4},    
        {'params': actor.net.head.classifier.parameters(), 'lr': lr_w*1e-4},
        {'params': actor.net.head.bb_regressor.parameters(), 'lr': lr_w*1e-4},  
        {'params': actor.net.head.feature_extractor.parameters(), 'lr': lr_w*1e-4},                                       
        # # 把新加的低光门控单独拿出来，可以尝试给更大的 lr (比如 lr_w*1e-3)
        # {'params': actor.net.head.transformer_fusion.low_light_gate.parameters(), 'lr': lr_w*1e-3},
        
        # # 剩下的 Transformer fusion 参数维持原样（需要过滤掉 gate 的参数避免重复传入）
        # {'params': [p for n, p in actor.net.head.transformer_fusion.named_parameters() if 'low_light_gate' not in n], 'lr': lr_w*2e-4},
        {'params': actor.net.head.transformer_fusion.parameters(), 'lr': lr_w*2e-4},
        {'params': actor.net.feature_extractor.layer3.parameters(), 'lr': lr_w*2e-5}
    ], lr=2e-4, weight_decay=0.0001)

    lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[15], gamma=0.2)

    trainer = LTRTrainer(actor, [loader_train, loader_val], optimizer, settings, lr_scheduler,
                         freeze_backbone_bn_layers=settings.freeze_backbone_bn_layers)
    
    # resume_checkpoint_dir = R"D:\AFter-main\work_dir\checkpoints\ltr\tomp\AFter_RGBTL2_illuminance2" 

    # try:
    #     print(f"[*] 正在尝试从目录加载最新断点: {resume_checkpoint_dir}")
    #     # 显式指定从你给定的绝对路径加载最新的权重、优化器状态和 Epoch 进度
    #     trainer.load_checkpoint(checkpoint=resume_checkpoint_dir)
    #     print(f"[+] 成功加载！模型当前进度为第 {trainer.epoch} 轮，即将从第 {trainer.epoch + 1} 轮继续训练。")
    # except Exception as e:
    #     print(f"[-] 断点加载失败，请检查路径是否正确。将从第 1 轮重新开始。错误详情: {e}")

    trainer.train(settings.num_epochs, load_latest=False, fail_safe=True)