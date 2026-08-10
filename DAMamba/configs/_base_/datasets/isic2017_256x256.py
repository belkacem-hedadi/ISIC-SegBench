dataset_type = 'CustomDataset'
data_root = '/mnt/c/Users/Utilisateur/Desktop/ISIC2017'  # CHANGE to your ISIC2017 path
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = (256, 256)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='Resize', img_scale=(256, 256), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(256, 256),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ])
]

data = dict(
    samples_per_gpu=8,
    workers_per_gpu=1,

    train=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='ISIC-2017_Training_Data',
        ann_dir='ISIC-2017_Training_Part1_GroundTruth',
        img_suffix='.jpg',
        seg_map_suffix='_segmentation.png',
        pipeline=train_pipeline,
        classes=('background', 'lesion'),
        palette=[[0, 0, 0], [255, 255, 255]]
    ),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='ISIC-2017_Validation_Data',
        ann_dir='ISIC-2017_Validation_Part1_GroundTruth',
        img_suffix='.jpg',
        seg_map_suffix='_segmentation.png',
        pipeline=test_pipeline,
        classes=('background', 'lesion'),
        palette=[[0, 0, 0], [255, 255, 255]]
    ),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='ISIC-2017_Test_v2_Data',
        ann_dir='ISIC-2017_Test_v2_Part1_GroundTruth',
        img_suffix='.jpg',
        seg_map_suffix='_segmentation.png',
        pipeline=test_pipeline,
        classes=('background', 'lesion'),
        palette=[[0, 0, 0], [255, 255, 255]]
    ))