import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
import argparse

from loader import isic_loader
from models.UltraLight_VM_UNet import UltraLight_VM_UNet
from engine import test_one_epoch, bootstrap_test_epoch

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # "0, 1, 2, 3"

from utils import set_seed, get_logger, log_config_info, get_optimizer, get_scheduler
from configs.config_setting import setting_config

import warnings
warnings.filterwarnings("ignore")


def main(config, args):
    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')

    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    outputs_dir = os.path.join(config.work_dir, 'outputs')

    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs_dir):
        os.makedirs(outputs_dir)

    global logger
    logger = get_logger('test', log_dir)
    log_config_info(config, logger)

    print('#----------GPU init----------#')
    set_seed(config.seed)

    gpu_ids = [0]
    torch.cuda.empty_cache()

    print('#----------Preparing Models----------#')
    model_cfg = config.model_config
    model = UltraLight_VM_UNet(
        num_classes=model_cfg['num_classes'],
        input_channels=model_cfg['input_channels'],
        c_list=model_cfg['c_list'],
        split_att=model_cfg['split_att'],
        bridge=model_cfg['bridge'],
    )
    model = torch.nn.DataParallel(model.cuda(), device_ids=gpu_ids, output_device=gpu_ids[0])

    print('#----------Preparing dataset----------#')
    test_dataset = isic_loader(path_Data=config.data_path, train=False, Test=True)
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=True,
        num_workers=config.num_workers,
        drop_last=True
    )

    print('#----------Preparing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)          # not used for inference
    scheduler = get_scheduler(config, optimizer)      # not used for inference
    _ = GradScaler(enabled=bool(getattr(config, "amp", False)))  # compatibility

    # Load checkpoint
    resume_model = args.ckpt
    if not os.path.exists(resume_model):
        raise FileNotFoundError(f"Checkpoint not found: {resume_model}")

    print(f'#----------Loading checkpoint from {resume_model}----------#')
    best_weight = torch.load(resume_model, map_location=torch.device('cpu'))
    model.module.load_state_dict(best_weight)

    # Choose inference mode
    if args.bootstrap:
        print('#----------Running Bootstrap Inference (5 seeds)----------#')
        bootstrap_results = bootstrap_test_epoch(
            test_loader,
            model,
            criterion,
            logger,
            config,
            dataset_name='test',
            num_bootstrap=5,
            seeds=[42, 123, 456, 789, 2024]
        )

        # Save mean/std metrics to file
        mean_std_file = os.path.join(config.work_dir, 'mean_std_metrics.txt')
        with open(mean_std_file, 'w') as f:
            f.write(f"Bootstrapped Metrics (Mean ± Std) over 5 runs\n")
            f.write("="*60 + "\n")
            metric_keys = ['dice', 'iou', 'accuracy', 'sensitivity', 'specificity', 'precision',
                           'mean_dice', 'mean_iou', 'mean_hd95']
            for key in metric_keys:
                mean_val = bootstrap_results[f'{key}_mean']
                std_val = bootstrap_results[f'{key}_std']
                f.write(f"{key.capitalize()}: {mean_val:.4f} ± {std_val:.4f}\n")
        print(f"Mean/Std metrics saved to {mean_std_file}")
        logger.info(f"Mean/Std metrics saved to {mean_std_file}")

    else:
        print('#----------Running Standard Single-Pass Inference----------#')
        metrics = test_one_epoch(
            test_loader,
            model,
            criterion,
            logger,
            config,
            dataset_name='test'
        )
        print(metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default="/home/belkacem/UltraLight-VM-UNet/results/UltraLight_VM_UNet_ISIC2018_Thursday_05_February_2026_23h_56m_34s/checkpoints/best-epoch51-loss0.2733.pth",
                        help='Path to checkpoint')
    parser.add_argument('--bootstrap', action='store_true',
                        help='If set, run 5-seed bootstrap inference instead of single pass')
    args = parser.parse_args()

    config = setting_config
    main(config, args)
