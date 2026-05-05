import yaml
import torch.optim as optim
from ltr.dataset import LasHeR_trainingSet, LasHeR_testingSet, UniRTL
from ltr.data import processing, sampler, LTRLoader
from ltr.models.tracking import tompnet
import ltr.models.loss as ltr_losses
import ltr.actors.tracking as actors
from ltr.trainers import LTRTrainer
import ltr.data.transforms as tfm
from ltr import MultiGPU
from ltr.models.loss.bbr_loss import GIoULoss

def run(settings, cfg_path=r'D:\AFter-main\experiments\config.yaml'):
    # 1. 加载 YAML 配置
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # 2. 将基础配置注入到 settings 对象中
    settings.description = cfg['description']
    settings.batch_size = cfg['batch_size']
    settings.num_workers = cfg['num_workers']
    settings.multi_gpu = cfg['multi_gpu']
    settings.use_gpu = cfg['use_gpu']
    settings.print_interval = cfg['print_interval']
    
    # 覆盖 env 的路径配置
    settings.env.UniRTL_train_dir = cfg['env']['UniRTL_dir']
    settings.env.UniRTL_val_dir = cfg['env']['UniRTL_dir']

    # 3. 初始化数据集
    UniRTL_train = UniRTL(settings.env.UniRTL_train_dir, split='train')
    UniRTL_val = UniRTL(settings.env.UniRTL_val_dir, split='val') 

    # 4. 数据变换 (Data Transform)
    transform_joint = tfm.Transform(tfm.ToGrayscale(probability=0.05),
                                    tfm.RandomHorizontalFlip(probability=0.5))
    transform_train = tfm.Transform(tfm.ToTensorAndJitter(0.2),
                                    tfm.Normalize(mean=cfg['processing']['normalize_mean'], std=cfg['processing']['normalize_std']))
    transform_val = tfm.Transform(tfm.ToTensor(),
                                  tfm.Normalize(mean=cfg['processing']['normalize_mean'], std=cfg['processing']['normalize_std']))

    # 5. 追踪数据处理模块
    output_sigma = cfg['processing']['output_sigma_factor'] / cfg['processing']['search_area_factor']
    label_params = {'feature_sz': cfg['processing']['feature_sz'], 'sigma_factor': output_sigma, 'kernel_sz': cfg['processing']['target_filter_sz']}

    data_processing_train = processing.LTRBDenseRegressionProcessing_rgbt(
        search_area_factor=cfg['processing']['search_area_factor'],
        output_sz=cfg['processing']['output_sz'],
        center_jitter_factor=cfg['processing']['center_jitter_factor'],
        scale_jitter_factor=cfg['processing']['scale_jitter_factor'],
        crop_type=cfg['processing']['crop_type'],
        max_scale_change=cfg['processing']['max_scale_change'],
        mode='sequence',
        label_function_params=label_params,
        transform=transform_train,
        joint_transform=transform_joint,
        use_normalized_coords=cfg['processing']['normalized_bbreg_coords'],
        center_sampling_radius=cfg['processing']['center_sampling_radius']
    )

    data_processing_val = processing.LTRBDenseRegressionProcessing_rgbt(
        search_area_factor=cfg['processing']['search_area_factor'],
        output_sz=cfg['processing']['output_sz'],
        center_jitter_factor=cfg['processing']['center_jitter_factor'],
        scale_jitter_factor=cfg['processing']['scale_jitter_factor'],
        crop_type=cfg['processing']['crop_type'],
        max_scale_change=cfg['processing']['max_scale_change'],
        mode='sequence',
        label_function_params=label_params,
        transform=transform_val,
        joint_transform=transform_joint,
        use_normalized_coords=cfg['processing']['normalized_bbreg_coords'],
        center_sampling_radius=cfg['processing']['center_sampling_radius']
    )

    # 6. Sampler & Loader
    dataset_train = sampler.DiMPSampler_RGBT([UniRTL_train], [1],
                                        samples_per_epoch=cfg['dataset']['train_samples_per_epoch'], 
                                        max_gap=cfg['dataset']['max_gap'],
                                        num_test_frames=cfg['dataset']['num_test_frames'], 
                                        num_train_frames=cfg['dataset']['num_train_frames'],
                                        processing=data_processing_train)
    loader_train = LTRLoader('train', dataset_train, training=True, batch_size=settings.batch_size, num_workers=settings.num_workers,
                             shuffle=True, drop_last=True, stack_dim=1, pin_memory=True)

    dataset_val = sampler.DiMPSampler_RGBT([UniRTL_val], [1], 
                                      samples_per_epoch=cfg['dataset']['val_samples_per_epoch'],
                                      max_gap=cfg['dataset']['max_gap'], 
                                      num_test_frames=cfg['dataset']['num_test_frames'],
                                      num_train_frames=cfg['dataset']['num_train_frames'], 
                                      processing=data_processing_val)
    loader_val = LTRLoader('val', dataset_val, training=False, batch_size=settings.batch_size, num_workers=settings.num_workers,
                           shuffle=False, drop_last=True, epoch_interval=cfg['dataset']['val_epoch_interval'], stack_dim=1, pin_memory=True)

    # 7. 创建 Network 
    net = tompnet.tompnet_tamos_swin_base_rgbt(
        filter_size=cfg['processing']['target_filter_sz'], backbone_pretrained=False, head_feat_blocks=0,
        head_feat_norm=True, final_conv=True, out_feature_dim=256, feature_sz=cfg['processing']['feature_sz'],
        frozen_backbone_layers=cfg['model']['frozen_backbone_layers'],
        num_encoder_layers=cfg['model']['num_encoder_layers'],
        num_decoder_layers=cfg['model']['num_decoder_layers'],                      
        use_test_frame_encoding=cfg['model']['use_test_frame_encoding']
    )

    # ==== 注入我们的实验模块开关 (STEP 1~6的参数) ====
    # 将模型结构中的并行开关记录到 settings 对象中，供 trainer 调用或传参
    settings.entropy_lambda  = cfg['model']['router']['entropy_lambda']
    settings.router_config   = cfg['model']['router']

    if settings.multi_gpu:
        net = MultiGPU(net, dim=1)

    objective = {'giou': GIoULoss(), 'test_clf': ltr_losses.LBHinge(threshold=cfg['train']['hinge_threshold'])}
    loss_weight = {'giou': cfg['train']['weight_giou'], 'test_clf': cfg['train']['weight_clf']}

    actor = actors.ToMPActor(net=net, objective=objective, loss_weight=loss_weight)
    
    # 8. Optimizer & Scheduler
    lr_w = cfg['train']['optimizer']['lr_w']
    base_lr = cfg['train']['optimizer']['base_lr']
    weight_decay = cfg['train']['optimizer']['weight_decay']

    optimizer = optim.AdamW([
        {'params': actor.net.head.filter_predictor.parameters(), 'lr': lr_w*1e-4},    
        {'params': actor.net.head.classifier.parameters(),       'lr': lr_w*1e-4},
        {'params': actor.net.head.bb_regressor.parameters(),     'lr': lr_w*1e-4},  
        {'params': actor.net.head.feature_extractor.parameters(),'lr': lr_w*1e-4},                                          
        {'params': actor.net.head.transformer_fusion.parameters(),'lr': lr_w*2e-4},
        {'params': actor.net.feature_extractor.layer3.parameters(), 'lr': lr_w*2e-5}
    ], lr=base_lr, weight_decay=weight_decay)

    lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, 
                                                  milestones=cfg['train']['lr_scheduler']['milestones'], 
                                                  gamma=cfg['train']['lr_scheduler']['gamma'])

    trainer = LTRTrainer(actor, [loader_train, loader_val], optimizer, settings, lr_scheduler,
                         freeze_backbone_bn_layers=cfg['model']['freeze_backbone_bn_layers'])

    trainer.train(cfg['train']['num_epochs'], load_latest=False, fail_safe=True)