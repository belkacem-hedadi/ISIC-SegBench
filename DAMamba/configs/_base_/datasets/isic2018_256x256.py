dataset_type = 'CustomDataset'
data_root = '/mnt/c/Users/Utilisateur/Desktop/ISIC_2018' # IMPORTANT: Change this to your actual ISIC2018 dataset root path
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True) # ImageNet mean/std, consider dataset-specific values for better performance
crop_size = (256, 256)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False), # Set to False for binary segmentation where 0 (background) is a valid class
    dict(type='Resize', img_scale=(256, 256), ratio_range=(0.5, 2.0)), # Adjusted img_scale for typical medical image sizes, and ratio_range for scale augmentation
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75), # Adjust cat_max_ratio if needed for small lesions, ensures a minimum foreground ratio
    dict(type='RandomFlip', prob=0.5), # Horizontal flip
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255), # Pad images to crop_size, seg_pad_val=255 for masks
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(256, 256), # Adjusted img_scale for testing
        # img_ratios=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75], # Uncomment and adjust for Multi-Scale (MS) testing
        flip=False, # Set to True for test-time flipping augmentation
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'), # This RandomFlip is for test-time augmentation, usually set to False for deterministic evaluation
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]

data = dict(
    samples_per_gpu=8,
    workers_per_gpu=8,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='ISIC2018_Task1-2_Training_Input',
        ann_dir='ISIC2018_Task1_Training_GroundTruth',
        img_suffix='.jpg',  # or '.png' if images are PNG
        seg_map_suffix='_segmentation.png',  # Match your GT file names
        pipeline=train_pipeline,
        classes=('background', 'lesion'),
        palette=[[0, 0, 0], [255, 255, 255]]
    ),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='ISIC2018_Task1-2_Validation_Input',
        ann_dir='ISIC2018_Task1_Validation_GroundTruth',
        img_suffix='.jpg',
        seg_map_suffix='_segmentation.png',
        pipeline=test_pipeline,
        classes=('background', 'lesion'),
        palette=[[0, 0, 0], [255, 255, 255]]
    ),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='ISIC2018_Task1-2_Test_Input',
        ann_dir='ISIC2018_Task1_Test_GroundTruth',
        img_suffix='.jpg',
        seg_map_suffix='_segmentation.png',
        pipeline=test_pipeline,
        classes=('background', 'lesion'),
        palette=[[0, 0, 0], [255, 255, 255]]
    ))
