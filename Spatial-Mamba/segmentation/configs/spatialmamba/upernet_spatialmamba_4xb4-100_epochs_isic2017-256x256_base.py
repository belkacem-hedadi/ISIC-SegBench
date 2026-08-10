_base_ = [
    '../_base_/models/upernet_swin.py',
    '../_base_/datasets/isic2017.py',
    '../_base_/default_runtime.py',
    '../_base_/schedules/isic2017.py',
]

crop_size = (256, 256)
data_preprocessor = dict(size=crop_size)

model = dict(
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='MM_SpatialMamba',
        out_indices=(0, 1, 2, 3),
        pretrained="",
        dims=96,
        d_state=1,
        depths=(2, 4, 21, 5),
        drop_path_rate=0.5,
    ),
    decode_head=dict(in_channels=[96, 192, 384, 768], num_classes=2),
    auxiliary_head=dict(in_channels=384, num_classes=2)
)
