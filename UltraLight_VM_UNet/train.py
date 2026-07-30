import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

from loader import isic_loader
from models.UltraLight_VM_UNet import UltraLight_VM_UNet
from engine import train_one_epoch, val_one_epoch, test_one_epoch, bootstrap_test_epoch

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # "0, 1, 2, 3"

from utils import set_seed, get_logger, log_config_info, get_optimizer, get_scheduler
from configs.config_setting import setting_config

import warnings
warnings.filterwarnings("ignore")


def main(config):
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
    logger = get_logger('train', log_dir)
    log_config_info(config, logger)

    print('#----------GPU init----------#')
    set_seed(config.seed)

    gpu_ids = [0]  # [0, 1, 2, 3]
    torch.cuda.empty_cache()

    print('#----------Preparing dataset----------#')
    train_dataset = isic_loader(path_Data=config.data_path, train=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=config.num_workers
    )

    val_dataset = isic_loader(path_Data=config.data_path, train=False)
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=True,
        num_workers=config.num_workers,
        drop_last=True
    )

    test_dataset = isic_loader(path_Data=config.data_path, train=False, Test=True)
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=True,
        num_workers=config.num_workers,
        drop_last=True
    )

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

    print('#----------Preparing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)
    scaler = GradScaler(enabled=bool(getattr(config, "amp", False)))

    print('#----------Set other params----------#')
    best_dice = -1.0          # track highest validation Dice
    start_epoch = 1
    best_epoch = 1

    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        saved_epoch = checkpoint['epoch']
        start_epoch = saved_epoch + 1
        best_dice = checkpoint.get('best_dice', best_dice)
        best_epoch = checkpoint.get('best_epoch', best_epoch)
        last_loss = checkpoint.get('loss', 999.0)

        log_info = (
            f'resuming model from {resume_model}. '
            f'resume_epoch: {saved_epoch}, best_dice: {best_dice:.4f}, '
            f'best_epoch: {best_epoch}, last_loss: {last_loss:.4f}'
        )
        logger.info(log_info)

    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):
        torch.cuda.empty_cache()

        train_loss = train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            logger,
            config,
            scaler=scaler
        )

        val_loss, val_f1 = val_one_epoch(
            val_loader,
            model,
            criterion,
            epoch,
            logger,
            config
        )

        # Save best model based on validation Dice
        if val_f1 > best_dice:
            torch.save(model.module.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
            best_dice = val_f1
            best_epoch = epoch

        # Save latest checkpoint
        ckpt = {
            'epoch': epoch,
            'best_dice': best_dice,
            'best_epoch': best_epoch,
            'loss': val_loss,
            'train_loss': train_loss,
            'model_state_dict': model.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }
        torch.save(ckpt, os.path.join(checkpoint_dir, 'latest.pth'))

    # Final bootstrap test with best model
    best_path = os.path.join(checkpoint_dir, 'best.pth')
    if os.path.exists(best_path):
        print('#----------Bootstrapping Test with Best Model----------#')
        best_weight = torch.load(best_path, map_location=torch.device('cpu'))
        model.module.load_state_dict(best_weight)

        # Perform bootstrap inference (5 runs with specified seeds)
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
            f.write("Bootstrapped Metrics (Mean ± Std) over 5 runs\n")
            f.write("="*60 + "\n")
            # Global confusion-based metrics
            global_keys = ['dice', 'iou', 'accuracy', 'sensitivity', 'specificity', 'precision']
            # Per-sample average metrics
            per_sample_keys = ['mean_dice', 'mean_iou', 'mean_hd95',
                               'mean_accuracy', 'mean_precision', 'mean_recall', 'mean_specificity']
            f.write("Global (confusion matrix) metrics:\n")
            for key in global_keys:
                mean_val = bootstrap_results[f'{key}_mean']
                std_val = bootstrap_results[f'{key}_std']
                f.write(f"  {key.capitalize()}: {mean_val:.4f} ± {std_val:.4f}\n")
            f.write("\nPer-sample average metrics (recommended):\n")
            for key in per_sample_keys:
                mean_val = bootstrap_results[f'{key}_mean']
                std_val = bootstrap_results[f'{key}_std']
                f.write(f"  {key.capitalize()}: {mean_val:.4f} ± {std_val:.4f}\n")
            f.write("="*60 + "\n")
        print(f"Mean/Std metrics saved to {mean_std_file}")
        logger.info(f"Mean/Std metrics saved to {mean_std_file}")

        # Rename best model file to include Dice and epoch
        new_name = f'best-epoch{best_epoch}-dice{best_dice:.4f}.pth'
        os.rename(best_path, os.path.join(checkpoint_dir, new_name))
        print(f'Best model saved as: {new_name}')
        logger.info(f'Best model renamed to: {new_name}')


if __name__ == '__main__':
    config = setting_config
    main(config)
