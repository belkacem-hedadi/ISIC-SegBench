from torchvision import transforms
from utils import *
from datetime import datetime

class setting_config:
    """
    the config of training setting.
    """

    network = 'SkinMamba'
    model_config = {
        'num_classes': 1, 
        'input_channels': 3,
    }

    # Per-dataset roots. `datasets` below picks the default used when this
    # config is imported as-is; train.py overrides it at runtime via
    # set_dataset() (see bottom of this class) so one script can target any
    # of the three without editing this file.
    _dataset_paths = {
        'isic16': '/mnt/c/Users/Utilisateur/Desktop/ISIC2016/',
        'isic18': '/mnt/c/Users/Utilisateur/Desktop/isic2018/',
        'isic17': '/mnt/c/Users/Utilisateur/Desktop/isic2017/',   # <- set to your ISIC2017 root
    }

    datasets = 'isic17'
    if datasets not in _dataset_paths:
        raise Exception('datasets is not right!')
    data_path = _dataset_paths[datasets]
    test_data_path = _dataset_paths[datasets]

    criterion = BceDiceLoss(wb=1, wd=1)
    pretrained_path = './pre_trained/'
    num_classes = 1
    input_size_h = 224
    input_size_w = 224
    input_channels = 3
    distributed = False
    local_rank = -1
    num_workers = 8
    seed = 42
    world_size = None
    rank = None
    amp = False  # Mixed precision training
    gpu_id = '0'
    batch_size = 8
    epochs = 100
    accumulation_steps = 2  # Gradient accumulation for memory safety
    
    work_dir = 'results/' + network + '_' + datasets + '_' + datetime.now().strftime('%A_%d_%B_%Y_%Hh_%Mm_%Ss') + '/'

    print_interval = 20
    val_interval = 1
    save_interval = 1
    threshold = 0.5
    
    # Test configuration
    only_test_and_save_figs = False
    best_ckpt_path = './results/SkinMamba_isic17_Wednesday_28_January_2026_12h_43m_14s/checkpoints/best-epoch65-loss0.2504.pth'   # update as needed
    img_save_path = './results/test_images/'
    calculate_macs = True  # Flag to calculate MACs

    # Early stopping
    patience = 50
    delta = 0

    train_transformer = transforms.Compose([
        myNormalize(datasets, train=True),
        myToTensor(),
        myRandomHorizontalFlip(p=0.5),
        myRandomVerticalFlip(p=0.5),
        myRandomRotation(p=0.5, degree=[0, 360]),
        myResize(input_size_h, input_size_w)
    ])
    test_transformer = transforms.Compose([
        myNormalize(datasets, train=False),
        myToTensor(),
        myResize(input_size_h, input_size_w)
    ])

    opt = 'AdamW'
    assert opt in ['Adadelta', 'Adagrad', 'Adam', 'AdamW', 'Adamax', 'ASGD', 'RMSprop', 'Rprop', 'SGD'], 'Unsupported optimizer!'
    if opt == 'Adadelta':
        lr = 0.001
        rho = 0.9
        eps = 1e-6
        weight_decay = 0.05
    elif opt == 'Adagrad':
        lr = 0.01
        lr_decay = 0
        eps = 1e-10
        weight_decay = 0.05
    elif opt == 'Adam':
        lr = 0.001
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = 0.0001
        amsgrad = False
    elif opt == 'AdamW':
        lr = 0.001
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = 1e-2
        amsgrad = False
    elif opt == 'Adamax':
        lr = 2e-3
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = 0
    elif opt == 'ASGD':
        lr = 0.0001
        lambd = 1e-4
        alpha = 0.75
        t0 = 1e6
        weight_decay = 0
    elif opt == 'RMSprop':
        lr = 1e-2
        momentum = 0
        alpha = 0.99
        eps = 1e-8
        centered = False
        weight_decay = 0
    elif opt == 'Rprop':
        lr = 1e-2
        etas = (0.5, 1.2)
        step_sizes = (1e-6, 50)
    elif opt == 'SGD':
        lr = 0.00001
        momentum = 0.9
        weight_decay = 0.05
        dampening = 0
        nesterov = False
    
    sch = 'CosineAnnealingLR'
    if sch == 'StepLR':
        step_size = epochs // 5
        gamma = 0.5
        last_epoch = -1
    elif sch == 'MultiStepLR':
        milestones = [60, 120, 150]
        gamma = 0.1
        last_epoch = -1
    elif sch == 'ExponentialLR':
        gamma = 0.99
        last_epoch = -1
    elif sch == 'CosineAnnealingLR':
        T_max = 50
        eta_min = 0.00001
        last_epoch = -1
    elif sch == 'ReduceLROnPlateau':
        mode = 'min'
        factor = 0.1
        patience = 10
        threshold = 0.0001
        threshold_mode = 'rel'
        cooldown = 0
        min_lr = 0
        eps = 1e-08
    elif sch == 'CosineAnnealingWarmRestarts':
        T_0 = 50
        T_mult = 2
        eta_min = 1e-6
        last_epoch = -1
    elif sch == 'WP_MultiStepLR':
        warm_up_epochs = 10
        gamma = 0.1
        milestones = [125, 225]
    elif sch == 'WP_CosineLR':
        warm_up_epochs = 20

    @classmethod
    def set_dataset(cls, datasets):
        """
        Recompute every field derived from `datasets` (one of 'isic16',
        'isic17', 'isic18'). Equivalent to what editing the `datasets =`
        line above and re-importing this module used to do -- lets
        train.py's --dataset flag pick the dataset at run time instead.
        """
        if datasets not in cls._dataset_paths:
            raise Exception('datasets is not right!')
        cls.datasets = datasets
        cls.data_path = cls._dataset_paths[datasets]
        cls.test_data_path = cls._dataset_paths[datasets]
        cls.work_dir = ('results/' + cls.network + '_' + datasets + '_'
                        + datetime.now().strftime('%A_%d_%B_%Y_%Hh_%Mm_%Ss') + '/')
        cls.train_transformer = transforms.Compose([
            myNormalize(datasets, train=True),
            myToTensor(),
            myRandomHorizontalFlip(p=0.5),
            myRandomVerticalFlip(p=0.5),
            myRandomRotation(p=0.5, degree=[0, 360]),
            myResize(cls.input_size_h, cls.input_size_w)
        ])
        cls.test_transformer = transforms.Compose([
            myNormalize(datasets, train=False),
            myToTensor(),
            myResize(cls.input_size_h, cls.input_size_w)
        ])
