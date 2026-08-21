"""
Configuration classes for ASP-VMUNet, covering its 4 structural variants
(default, no-shift, stru2, stru18) and their hyperparameter settings
across ISIC 2016, 2017, and 2018.

Each class is instantiated with the target dataset:

    cfg = setting_config_atrousv2_ULPSR_step222224_CNN_SE_SK_small('isic16')
"""

from datetime import datetime

from torchvision import transforms

from utils import (
    BceDiceLoss, myNormalize, myToTensor,
    myRandomHorizontalFlip, myRandomVerticalFlip, myRandomRotation, myResize,
)


# Same three paths that were hardcoded (one per copy) across the original
# configs/isic16/, configs/isic17/, configs/isic18/ config_setting_atrous.py
# files. Confirm/update these for your environment -- they were not
# re-verified as part of this migration.
DATA_PATHS = {
    'isic16': '/mnt/c/Users/Utilisateur/Desktop/ISIC2016',
    'isic17': '/mnt/c/Users/Utilisateur/Desktop/ISIC2017',
    'isic18': '/mnt/c/Users/Utilisateur/Desktop/ISIC_2018',
}

# Isic_datasets (dataset.py) keys off the 4-digit form; train_isic16.py
# / 17 / 18 used to set this by hand via `config.datasets = 'isic2016'`
# right after import. Kept identical here.
DATASET_LONG_NAME = {
    'isic16': 'isic2016',
    'isic17': 'isic2017',
    'isic18': 'isic2018',
}

# myNormalize (utils.py) branches on the *2-digit* form for 2017/2018
# ('isic17', 'isic18') but only has a *4-digit* branch for 2016
# ('isic2016') -- there is no plain 'isic16' branch. Passing the 2-digit
# form for 2016 would silently fall through to myNormalize's generic
# fallback stats (mean=158.0/std=30.0) instead of the isic2016-specific
# ones it defines (157.561/26.706 train, 149.034/32.022 test). Since that
# branch has no other apparent caller, this maps each dataset to whichever
# string actually reaches its own specific branch. Flagging this because
# it's inferred from utils.py, not confirmed against your original
# per-dataset config copies -- if your real isic16 setup relied on the
# generic fallback, change 'isic16' below back to 'isic16'.
NORMALIZE_KEY = {
    'isic16': 'isic2016',
    'isic17': 'isic17',
    'isic18': 'isic18',
}


class _BaseConfig:
    """Settings shared by every variant below."""

    network = 'atrous_UL_CNN'
    network_name = 'override_in_subclass'
    model_config = {}

    pretrained_path = './pre_trained/'
    num_classes = 1
    input_size_h = 256
    input_size_w = 256
    input_channels = 3
    distributed = False
    local_rank = -1
    num_workers = 8
    seed = 42
    world_size = None
    rank = None
    amp = False
    gpu_id = '0'
    epochs = 100
    batch_size = 8
    test_batch_size = 1
    val_batch_size = 10

    print_interval = 20
    val_interval = 2
    save_interval = 10
    threshold = 0.5

    criterion = BceDiceLoss(wb=1, wd=1)

    # every original class set opt = 'AdamW'; this is that branch
    opt = 'AdamW'
    lr = 0.001
    betas = (0.9, 0.999)
    eps = 1e-8
    weight_decay = 1e-2
    amsgrad = False

    # every original class set sch = 'CosineAnnealingLR'; this is that branch
    sch = 'CosineAnnealingLR'
    T_max = 50
    eta_min = 0.00001
    last_epoch = -1

    def __init__(self, dataset_key):
        """dataset_key: one of 'isic16', 'isic17', 'isic18'."""
        if dataset_key not in DATA_PATHS:
            raise Exception('datasets in not right!')

        self.data_path = DATA_PATHS[dataset_key]

        self.train_transformer = transforms.Compose([
            myNormalize(NORMALIZE_KEY[dataset_key], train=True),
            myToTensor(),
            myRandomHorizontalFlip(p=0.5),
            myRandomVerticalFlip(p=0.5),
            myRandomRotation(p=0.5, degree=[0, 360]),
            myResize(self.input_size_h, self.input_size_w),
        ])
        self.test_transformer = transforms.Compose([
            myNormalize(NORMALIZE_KEY[dataset_key], train=False),
            myToTensor(),
            myResize(self.input_size_h, self.input_size_w),
        ])

        # matches the `config.datasets = 'isic2016'` override train_isicXX.py
        # used to apply after import; Isic_datasets keys off this form
        self.datasets = DATASET_LONG_NAME[dataset_key]
        self.work_dir = ('results/' + self.datasets + '/' + self.network_name + '/' +
                          datetime.now().strftime('%A_%d_%B_%Y_%Hh_%Mm_%Ss') + '/')


# ---------------------------------------------------------------------------
# One subclass per hyperparameter variant. Only `network`, `network_name`,
# and `model_config` ever differed between the original 27 classes. Class
# names are unchanged from the original files so existing references still
# resolve.
# ---------------------------------------------------------------------------


class setting_config_atrousv2_ULPSR_step2_CNN_SE_SK(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step2_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [8, 16, 24, 32, 48, 64],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_step2_CNN_SE_SK_small(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step2_CNN_SE_SK_small'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_step2_CNN_SE_SK_big(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step2_CNN_SE_SK_big'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [96, 192, 288, 384, 576, 768],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_vallian_ULPSR_CNN_SE_SK(_BaseConfig):
    network_name = 'vallian_ULPSR_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [8, 16, 24, 32, 48, 64],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v1',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_vallian_ULPSR_CNN_SE_SK_small(_BaseConfig):
    network_name = 'vallian_ULPSR_CNN_SE_SK_small'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v1',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_ss2d_CNN_SE_SK(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step2_ss2d_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [8, 16, 24, 32, 48, 64],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v6',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_ss2d_CNN_SE_SK_small(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step2_ss2d_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v6',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_efficient_ULPSR_step2_CNN_SE_SK(_BaseConfig):
    network_name = 'efficient_ULPSR_step2_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [8, 16, 24, 32, 48, 64],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v4',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_efficient_ULPSR_step2_CNN_SE_SK_small(_BaseConfig):
    network_name = 'efficient_ULPSR_step2_CNN_SE_SK_small'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v4',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_ULPSR_ss2d_CNN_SE_SK(_BaseConfig):
    network_name = 'ULPSR_ss2d_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [8, 16, 24, 32, 48, 64],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v0',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_ULPSR_ss2d_CNN_SE_SK_small(_BaseConfig):
    network_name = 'ULPSR_ss2d_CNN_SE_SK_small'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v0',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_step2_CNN_SE_SK_small_stru2(_BaseConfig):
    network = 'atrous_UL_CNN_stru2'
    network_name = 'atrousv2_ULPSR_step2_CNN_SE_SK_small_stru2'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_step2_CNN_SE_SK_small_stru18(_BaseConfig):
    network = 'atrous_UL_CNN_stru18'
    network_name = 'atrousv2_ULPSR_step2_CNN_SE_SK_small_stru18'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_ULP_small(_BaseConfig):
    network = 'atrous_UL_CNN_noshift'
    network_name = 'ULP_small'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': False,
            'if_ss2d': True,
            'forward_type': 'v1',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': False,
            'if_SE': False,
            'if_SK': False,
        }

class setting_config_ULPS_small(_BaseConfig):
    network_name = 'ULPS_small'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': False,
            'if_ss2d': True,
            'forward_type': 'v1',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': False,
            'if_SE': False,
            'if_SK': False,
        }

class setting_config_ULPSR_small(_BaseConfig):
    network_name = 'ULPSR_small'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v1',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': False,
            'if_SE': False,
            'if_SK': False,
        }

class setting_config_atrousv2_ULPSR_small(_BaseConfig):
    network_name = 'atrous_ULPSR_small'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': False,
            'if_SE': False,
            'if_SK': False,
        }

class setting_config_atrousv2_ULPSR_CNN_small(_BaseConfig):
    network_name = 'atrous_ULPSR_CNN_small'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': False,
            'if_SK': False,
        }

class setting_config_atrousv2_ULPSR_CNN_SE_small(_BaseConfig):
    network_name = 'atrous_ULPSR_CNN_SE_small'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': False,
        }

class setting_config_atrousv2_ULPSR_CNN_SK_small(_BaseConfig):
    network_name = 'atrous_ULPSR_CNN_SK_small'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [2, 2]],
            'decoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': False,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_step3_CNN_SE_SK_small(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step3_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[3, 3], [3, 3], [3, 3], [3, 3, 3, 3, 3, 3], [3, 3]],
            'decoder_atrous_step': [[3, 3], [3, 3], [3, 3], [3, 3], [3, 3]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_step4_CNN_SE_SK_small(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step4_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[4, 4], [4, 4], [4, 4], [4, 4, 4, 4, 4, 4], [4, 4]],
            'decoder_atrous_step': [[4, 4], [4, 4], [4, 4], [4, 4], [4, 4]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_step8_CNN_SE_SK_small(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step8_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[8, 8], [8, 8], [8, 8], [8, 8, 8, 8, 8, 8], [8, 8]],
            'decoder_atrous_step': [[8, 8], [8, 8], [8, 8], [8, 8], [8, 8]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_step23_CNN_SE_SK_small(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step23_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 3], [2, 3], [2, 3], [2, 3, 2, 3, 2, 3], [2, 3]],
            'decoder_atrous_step': [[2, 3], [2, 3], [2, 3], [2, 3], [2, 3]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_step12_CNN_SE_SK_small(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step12_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[1, 2], [1, 2], [1, 2], [1, 2, 1, 2, 1, 2], [1, 2]],
            'decoder_atrous_step': [[1, 2], [1, 2], [1, 2], [1, 2], [1, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_step222221_CNN_SE_SK_small(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step222221_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [1, 1]],
            'decoder_atrous_step': [[1, 1], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }

class setting_config_atrousv2_ULPSR_step222224_CNN_SE_SK_small(_BaseConfig):
    network_name = 'atrousv2_ULPSR_step22224_CNN_SE_SK'
    model_config = {
            'num_classes': 1,
            'input_channels': 3,
            'c_list': [32, 64, 96, 128, 256, 384],
            'split_att': 'fc',
            'bridge': True,
            'd_conv': 3,
            'if_shifted_round': True,
            'if_ss2d': True,
            'forward_type': 'v5',
            'encoder_atrous_step': [[2, 2], [2, 2], [2, 2], [2, 2, 2, 2, 2, 2], [4, 4]],
            'decoder_atrous_step': [[4, 4], [2, 2], [2, 2], [2, 2], [2, 2]],
            'if_CNN': True,
            'if_SE': True,
            'if_SK': True,
        }
