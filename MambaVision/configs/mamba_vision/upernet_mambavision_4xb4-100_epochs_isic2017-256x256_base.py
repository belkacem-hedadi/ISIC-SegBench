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
        type='MM_mamba_vision',
        out_indices=(0, 1, 2, 3),
        pretrained='https://huggingface.co/nvidia/MambaVision-B-1K/resolve/main/mambavision_base_1k.pth.tar',
        dim=128,
        in_dim=64,
        depths=(3, 3, 10, 5),
        num_heads=(2, 4, 8, 16),
        window_size=(8, 8, 64, 32),
        mlp_ratio=4,
        drop_path_rate=0.4,
        norm_layer="ln2d",
        layer_scale=1e-5,
    ),
    decode_head=dict(in_channels=[128, 256, 512, 1024], num_classes=2),
    auxiliary_head=dict(in_channels=512, num_classes=2)
)
