import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Subset
import argparse
import numpy as np
import os
import sys

from loader import isic_loader
from models.UltraLight_VM_UNet import UltraLight_VM_UNet
from engine import test_one_epoch

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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
    N = len(test_dataset)

    print('#----------Preparing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)
    _ = GradScaler(enabled=bool(getattr(config, "amp", False)))

    resume_model = args.ckpt
    if not os.path.exists(resume_model):
        raise FileNotFoundError(f"Checkpoint not found: {resume_model}")

    best_weight = torch.load(resume_model, map_location=torch.device('cpu'))
    model.module.load_state_dict(best_weight)

    if args.bootstrap:
        print('#----------Bootstrap Evaluation (5 runs)----------#')
        seeds = [int(s) for s in args.seeds.split(',')]
        all_metrics = []

        # Temporarily disable image saving
        original_save_interval = config.save_interval if hasattr(config, 'save_interval') else 100
        config.save_interval = 1000000

        for seed_idx, seed in enumerate(seeds):
            print(f'\n--- Bootstrap run {seed_idx+1}/{len(seeds)} (seed={seed}) ---')
            set_seed(seed)
            np.random.seed(seed)
            indices = np.random.choice(N, N, replace=True)
            subset = Subset(test_dataset, indices)
            loader = DataLoader(
                subset,
                batch_size=1,
                shuffle=False,
                pin_memory=True,
                num_workers=config.num_workers,
                drop_last=True
            )

            metrics = test_one_epoch(
                loader,
                model,
                criterion,
                logger,
                config,
                dataset_name='test_bootstrap'
            )
            # Store relevant metrics
            run_metrics = {
                'dice': metrics['dice'],
                'iou': metrics['iou'],
                'accuracy': metrics['accuracy'],
                'precision': metrics['precision'],
                'sensitivity': metrics['sensitivity'],
                'specificity': metrics['specificity'],
                'mean_hd95': metrics['mean_hd95'],
            }
            all_metrics.append(run_metrics)

        # Restore save_interval
        config.save_interval = original_save_interval

        # Compute mean and std
        keys = ['dice', 'iou', 'accuracy', 'precision', 'sensitivity', 'specificity', 'mean_hd95']
        means = {k: np.mean([m[k] for m in all_metrics]) for k in keys}
        stds = {k: np.std([m[k] for m in all_metrics], ddof=1) for k in keys}

        result_str = f"""
{'='*60}
BOOTSTRAP EVALUATION OVER {len(seeds)} RUNS (seeds: {seeds})
{'='*60}
Metric          Mean ± Std
--------------------------------
Dice (F1)       {means['dice']:.4f} ± {stds['dice']:.4f}
IoU             {means['iou']:.4f} ± {stds['iou']:.4f}
Accuracy        {means['accuracy']:.4f} ± {stds['accuracy']:.4f}
Precision       {means['precision']:.4f} ± {stds['precision']:.4f}
Sensitivity     {means['sensitivity']:.4f} ± {stds['sensitivity']:.4f}
Specificity     {means['specificity']:.4f} ± {stds['specificity']:.4f}
HD95            {means['mean_hd95']:.4f} ± {stds['mean_hd95']:.4f}
{'='*60}
"""
        print(result_str)
        logger.info(result_str)

        save_path = os.path.join(config.work_dir, 'mean_std_metrics.txt')
        with open(save_path, 'w') as f:
            f.write(result_str)
        print(f"Results saved to {save_path}")

    else:
        print('#----------Standard Testing----------#')
        loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            pin_memory=True,
            num_workers=config.num_workers,
            drop_last=True
        )
        metrics = test_one_epoch(loader, model, criterion, logger, config, dataset_name='test')
        print(metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default='checkpoints/best.pth', help='Path to checkpoint')
    parser.add_argument('--bootstrap', action='store_true', help='Run bootstrap evaluation')
    parser.add_argument('--seeds', type=str, default='42,123,456,789,2024', help='Comma-separated seeds for bootstrap')
    args = parser.parse_args()

    config = setting_config
    main(config, args)
