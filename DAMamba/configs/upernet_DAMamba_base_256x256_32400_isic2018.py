_base_ = [
    '_base_/models/upernet_DAMamba.py',
    '_base_/datasets/isic2018_256x256.py',
    '_base_/default_runtime.py',
    '_base_/schedules/schedule_32400.py'
]

crop_size = (256, 256)

# model
model = dict(
    backbone=dict(
        pretrained=None,  # Set to your actual pretrained path if available
        type='DAMamba_base',
    ),
    decode_head=dict(
        in_channels=[112, 224, 448, 640],  # Correct channels for DAMamba_base
        num_classes=2  # Binary segmentation
    ),
    auxiliary_head=dict(
        in_channels=448,  # Third stage output channels
        num_classes=2  # Binary segmentation
    )
)

# optimizer
optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=0.00006,
    betas=(0.9, 0.999),
    weight_decay=0.05,
    paramwise_cfg=dict(
        custom_keys={
            'query_embedding': dict(decay_mult=0.),
            'relative_pos_bias_local': dict(decay_mult=0.),
            'cpb': dict(decay_mult=0.),
            'temperature': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.)
        }
    )
)

lr_config = dict(
    _delete_=True,
    policy='poly',
    warmup='linear',
    warmup_iters=305,  # ~1 epoch warmup (324 iters/epoch)
    warmup_ratio=1e-6,
    power=1.0,
    min_lr=0.0,
    by_epoch=False
)

# Adjust based on your GPU memory
data = dict(samples_per_gpu=8, workers_per_gpu=8)
