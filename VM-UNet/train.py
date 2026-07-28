import torch
from torch.utils.data import DataLoader, Subset
import timm
from mydatasets.dataset import NPY_datasets
from tensorboardX import SummaryWriter
from models.vmunet.vmunet import VMUNet

from engine import *
import os
import sys
import gc
import traceback
import random

from utils import *
from configs.config_setting import setting_config

import warnings
warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------
# Bootstrap evaluation (inference-only variance estimation)
# ----------------------------------------------------------------------------
def bootstrap_test_evaluation(model, test_dataset, config, logger, seeds=[42, 123, 456, 789, 2024]):
    """
    Runs inference on the test set using bootstrap resampling (with replacement)
    for each given seed. Returns means and standard deviations of all metrics.
    """
    metrics_list = []
    original_save_interval = config.save_interval

    for seed in seeds:
        # Set all random seeds for reproducibility of this bootstrap sample
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # Sample indices with replacement (bootstrap)
        n = len(test_dataset)
        indices = random.choices(range(n), k=n)
        subset = Subset(test_dataset, indices)

        # Create a DataLoader for this bootstrap sample
        loader = DataLoader(
            subset,
            batch_size=1,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=True,
            drop_last=False
        )

        # Disable image saving during bootstrap to avoid clutter
        config.save_interval = 999999

        metrics = test_one_epoch(
            loader,
            model,
            config.criterion,
            logger,
            config,
            dataset_name='bootstrap'
        )

        # Restore original save interval
        config.save_interval = original_save_interval

        # Compute Precision from confusion matrix
        cm = metrics['confusion_matrix']
        TN, FP, FN, TP = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        metrics['precision'] = precision

        metrics_list.append(metrics)

    # Aggregate results: mean and sample standard deviation (ddof=1)
    keys = ['dice', 'iou', 'mean_hd95', 'accuracy', 'sensitivity', 'specificity', 'precision']
    means = {}
    stds = {}
    for key in keys:
        vals = [m[key] for m in metrics_list]
        means[key] = np.mean(vals)
        stds[key] = np.std(vals, ddof=1)

    return means, stds, metrics_list
# ----------------------------------------------------------------------------


def main(config):
    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('train', log_dir)
    global writer
    writer = SummaryWriter(config.work_dir + 'summary')

    log_config_info(config, logger)

    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(config.seed)
    
    # Clear GPU memory at start
    torch.cuda.empty_cache()
    gc.collect()

    print('#----------Preparing dataset----------#')
    train_dataset = NPY_datasets(config.data_path, config, train=True)
    train_loader = DataLoader(train_dataset,
                              batch_size=config.batch_size,
                              shuffle=True,
                              pin_memory=True,
                              num_workers=config.num_workers)
    val_dataset = NPY_datasets(config.data_path, config, train=False)
    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            pin_memory=True,
                            num_workers=config.num_workers,
                            drop_last=True)

    # Add test dataset loading – now with explicit split='test'
    print('#----------Preparing test dataset----------#')
    try:
        test_dataset = NPY_datasets(config.test_data_path, config, train=False, split='test')
        test_loader = DataLoader(test_dataset,
                                 batch_size=1,
                                 shuffle=False,
                                 pin_memory=True,
                                 num_workers=config.num_workers,
                                 drop_last=True)
        test_available = True
        logger.info("Test dataset loaded successfully")
    except Exception as e:
        logger.warning(f"Test dataset not available: {e}")
        test_available = False
        test_loader = None
        test_dataset = None

    print('#----------Preparing Model----------#')
    model_cfg = config.model_config
    if config.network == 'vmunet':
        model = VMUNet(
            num_classes=model_cfg['num_classes'],
            input_channels=model_cfg['input_channels'],
            depths=model_cfg['depths'],
            depths_decoder=model_cfg['depths_decoder'],
            drop_path_rate=model_cfg['drop_path_rate'],
            load_ckpt_path=model_cfg['load_ckpt_path'],
        )
        model.load_from()
    else:
        raise Exception('network is not right!')
    
    model = model.cuda()
    
    # Add mixed precision training for memory efficiency
    scaler = torch.cuda.amp.GradScaler(enabled=config.amp)

    # Calculate model complexity
    cal_params_flops_macs(model, 256, logger)

    print('#----------Preparing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)

    print('#----------Set other params----------#')
    min_loss = 999
    start_epoch = 1
    min_epoch = 1

    # Test-only mode: load a checkpoint and run bootstrap evaluation on the test set
    if config.only_test_and_save_figs:
        print('#----------Loading checkpoint for testing----------#')
        checkpoint = torch.load(config.best_ckpt_path, map_location=torch.device('cpu'))
    
        # Check checkpoint structure and load accordingly
        if 'model_state_dict' in checkpoint:
            model_state_dict = checkpoint['model_state_dict']
            new_state_dict = {}
            for key, value in model_state_dict.items():
                if key.startswith('module.'):
                    new_key = key[7:]
                else:
                    new_key = key
                if not new_key.startswith('vmunet.') and hasattr(model, 'vmunet'):
                    new_key = 'vmunet.' + new_key
                new_state_dict[new_key] = value
            missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
            print(f"Missing keys: {len(missing_keys)}")
            print(f"Unexpected keys: {len(unexpected_keys)}")
            if missing_keys:
                print("Sample missing keys:", missing_keys[:5])
            if unexpected_keys:
                print("Sample unexpected keys:", unexpected_keys[:5])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)
    
        # Override work_dir to the image save path
        config.work_dir = config.img_save_path
        if not os.path.exists(config.work_dir + 'outputs/'):
            os.makedirs(config.work_dir + 'outputs/')
    
        # Run bootstrap on test set if available, otherwise fallback to validation
        if test_available and test_dataset is not None:
            print('#----------Bootstrap Test Set Evaluation (5 seeds)----------#')
            seeds = [42, 123, 456, 789, 2024]
            means, stds, _ = bootstrap_test_evaluation(
                model, test_dataset, config, logger, seeds=seeds
            )

            boot_summary = f"""
{'=' * 80}
BOOTSTRAP TEST RESULTS (mean ± std, N={len(seeds)})
{'=' * 80}
Dice (F1):          {means['dice']:.4f} ± {stds['dice']:.4f}
IoU (mIoU):         {means['iou']:.4f} ± {stds['iou']:.4f}
HD95:               {means['mean_hd95']:.4f} ± {stds['mean_hd95']:.4f}
Accuracy:           {means['accuracy']:.4f} ± {stds['accuracy']:.4f}
Sensitivity (Rec):  {means['sensitivity']:.4f} ± {stds['sensitivity']:.4f}
Specificity:        {means['specificity']:.4f} ± {stds['specificity']:.4f}
Precision:          {means['precision']:.4f} ± {stds['precision']:.4f}
{'=' * 80}
"""
            print(boot_summary)
            logger.info(boot_summary)

            boot_file = os.path.join(config.work_dir, 'mean_std_metrics.txt')
            with open(boot_file, 'w') as f:
                f.write(boot_summary)
            print(f'✅ Bootstrap metrics saved to {boot_file}')
        else:
            # Fallback to validation set (single run) if test not available
            print('#----------Test dataset not available, using validation set----------#')
            loss = test_one_epoch(
                val_loader,
                model,
                criterion,
                logger,
                config,
                dataset_name='validation'
            )
        return  # Exit after testing

    # Regular training path
    # Check for existing checkpoint and resume
    if os.path.exists(resume_model):
        print('#----------Resuming from checkpoint----------#')
        try:
            checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
            
            # Load model state
            model.load_state_dict(checkpoint['model_state_dict'])
            
            # Load optimizer state
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # Load scheduler state
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            # Load training state
            saved_epoch = checkpoint['epoch']
            start_epoch = saved_epoch + 1  # Start from next epoch after saved one
            min_loss, min_epoch, loss = checkpoint['min_loss'], checkpoint['min_epoch'], checkpoint['loss']

            log_info = f'Resumed from {resume_model}. Last epoch: {saved_epoch}, Best loss: {min_loss:.4f} (epoch {min_epoch}), Last loss: {loss:.4f}'
            print(log_info)
            logger.info(log_info)
            
            # Test model can run on GPU after loading
            print("Verifying model can run on GPU after loading...")
            test_input = torch.randn(1, 3, 256, 256).cuda()
            with torch.no_grad():
                _ = model(test_input)
            print("Model verification successful.")
            
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            print("Starting training from scratch...")
            start_epoch = 1
            min_loss = 999
            min_epoch = 1
    else:
        print('#----------Starting fresh training----------#')

    step = 0
    print('#----------Training----------#')
    
    # Training loop with memory safety
    for epoch in range(start_epoch, config.epochs + 1):
        print(f'\n{"="*60}')
        print(f'Starting Epoch {epoch}/{config.epochs}')
        print(f'{"="*60}')
        
        # Clear memory at start of each epoch
        torch.cuda.empty_cache()
        gc.collect()
        
        try:
            # Train one epoch with memory safety
            step = train_one_epoch_memory_safe(
                train_loader,
                model,
                criterion,
                optimizer,
                scheduler,
                epoch,
                step,
                logger,
                config,
                writer,
                scaler
            )

            # Validate
            loss = val_one_epoch(
                val_loader,
                model,
                criterion,
                epoch,
                logger,
                config
            )

            # Update best model
            if loss < min_loss:
                torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
                min_loss = loss
                min_epoch = epoch
                print(f'✅ New best model! Loss: {loss:.4f} at epoch {epoch}')

            # Save checkpoint after each epoch
            checkpoint = {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'latest.pth'))
            print(f'✅ Checkpoint saved for epoch {epoch}')
            
        except RuntimeError as e:
            error_msg = str(e)
            if "CUDA out of memory" in error_msg or "CUDA error" in error_msg:
                print(f'\n⚠️ CUDA memory error detected at epoch {epoch}')
                print(f'Error: {error_msg}')
                
                # Clear memory
                torch.cuda.empty_cache()
                gc.collect()
                
                # Try to reduce batch size
                if config.batch_size > 1:
                    old_batch_size = config.batch_size
                    config.batch_size = max(1, config.batch_size // 2)
                    
                    print(f'Reducing batch size from {old_batch_size} to {config.batch_size}')
                    logger.warning(f'Reduced batch size from {old_batch_size} to {config.batch_size} due to CUDA error')
                    
                    # Recreate data loader with new batch size
                    train_loader = DataLoader(train_dataset,
                                            batch_size=config.batch_size,
                                            shuffle=True,
                                            pin_memory=True,
                                            num_workers=config.num_workers)
                    
                    # Save recovery info
                    recovery_file = os.path.join(config.work_dir, 'recovery_info.txt')
                    with open(recovery_file, 'a') as f:
                        f.write(f'Epoch {epoch}: Reduced batch size from {old_batch_size} to {config.batch_size}\n')
                    
                    # Skip this epoch and retry next epoch
                    continue
                else:
                    print('Batch size already at minimum (1). Cannot recover from CUDA error.')
                    logger.error(f'Fatal CUDA error at epoch {epoch}: {error_msg}')
                    raise e
            else:
                # Re-raise if not a CUDA memory error
                logger.error(f'Error at epoch {epoch}: {traceback.format_exc()}')
                raise e
                
        except Exception as e:
            print(f'\n⚠️ Unexpected error at epoch {epoch}: {e}')
            logger.error(f'Unexpected error at epoch {epoch}: {traceback.format_exc()}')
            
            # Try to save checkpoint before exiting
            try:
                emergency_checkpoint = {
                    'epoch': epoch,
                    'min_loss': min_loss,
                    'min_epoch': min_epoch,
                    'loss': loss if 'loss' in locals() else 999,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                }
                torch.save(emergency_checkpoint, os.path.join(checkpoint_dir, 'emergency.pth'))
                print('Emergency checkpoint saved.')
            except:
                pass
            
            # Ask user if they want to continue
            response = input(f'Error at epoch {epoch}. Do you want to try to continue? (y/n): ')
            if response.lower() == 'y':
                print('Continuing to next epoch...')
                continue
            else:
                raise e

    print('#----------Training Complete----------#')
    print(f'Best loss: {min_loss:.4f} at epoch {min_epoch}')
    
    # Final testing with best model
    if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
        print('#----------Testing with Best Model----------#')
        
        # Load best model
        best_weight = torch.load(os.path.join(checkpoint_dir, 'best.pth'), 
                                map_location=torch.device('cpu'))
        model.load_state_dict(best_weight)

        # Calculate model complexity metrics
        if config.calculate_macs:
            print('#----------Calculating model complexity----------#')
            complexity_stats = cal_params_flops_macs(
                model,
                config.input_size_h,
                logger,
                config.input_channels
            )

            # Save complexity metrics to file
            complexity_file = os.path.join(config.work_dir, 'model_complexity.txt')
            with open(complexity_file, 'w') as f:
                f.write(f"Model Complexity Analysis\n")
                f.write(f"{'=' * 40}\n")
                f.write(f"Params: {complexity_stats['params_m']:.2f}M\n")
                f.write(f"FLOPs: {complexity_stats['flops_g']:.2f}G\n")
                f.write(f"MACs: {complexity_stats['macs_g']:.2f}G\n")
                f.write(f"{'=' * 40}\n")

            logger.info(f"Model complexity saved to {complexity_file}")

        # Validation set evaluation (single run, unchanged)
        print('#----------Validation set evaluation----------#')
        val_metrics = test_one_epoch(
            val_loader,
            model,
            criterion,
            logger,
            config,
            dataset_name='validation'
        )

        # Bootstrap test set evaluation (5 seeds) – inference only
        if test_available and test_dataset is not None:
            print('#----------Bootstrap Test Set Evaluation (5 seeds)----------#')
            seeds = [42, 123, 456, 789, 2024]
            means, stds, _ = bootstrap_test_evaluation(
                model, test_dataset, config, logger, seeds=seeds
            )

            boot_summary = f"""
{'=' * 80}
BOOTSTRAP TEST RESULTS (mean ± std, N={len(seeds)})
{'=' * 80}
Dice (F1):          {means['dice']:.4f} ± {stds['dice']:.4f}
IoU (mIoU):         {means['iou']:.4f} ± {stds['iou']:.4f}
HD95:               {means['mean_hd95']:.4f} ± {stds['mean_hd95']:.4f}
Accuracy:           {means['accuracy']:.4f} ± {stds['accuracy']:.4f}
Sensitivity (Rec):  {means['sensitivity']:.4f} ± {stds['sensitivity']:.4f}
Specificity:        {means['specificity']:.4f} ± {stds['specificity']:.4f}
Precision:          {means['precision']:.4f} ± {stds['precision']:.4f}
{'=' * 80}
"""
            print(boot_summary)
            logger.info(boot_summary)

            boot_file = os.path.join(config.work_dir, 'mean_std_metrics.txt')
            with open(boot_file, 'w') as f:
                f.write(boot_summary)
            print(f'✅ Bootstrap metrics saved to {boot_file}')

        # Rename best model file with metrics
        new_best_name = f'best-epoch{min_epoch}-loss{min_loss:.4f}.pth'
        os.rename(
            os.path.join(checkpoint_dir, 'best.pth'),
            os.path.join(checkpoint_dir, new_best_name)
        )
        print(f'✅ Best model renamed to: {new_best_name}')
        
        # Save final summary
        summary_file = os.path.join(config.work_dir, 'training_summary.txt')
        with open(summary_file, 'w') as f:
            f.write(f"Training Summary\n")
            f.write(f"{'='*60}\n")
            f.write(f"Model: {config.network}\n")
            f.write(f"Dataset: {config.datasets}\n")
            f.write(f"Total epochs: {config.epochs}\n")
            f.write(f"Best epoch: {min_epoch}\n")
            f.write(f"Best validation loss: {min_loss:.4f}\n")
            if config.calculate_macs and 'complexity_stats' in locals():
                f.write(f"Params: {complexity_stats.get('params_m', 'N/A'):.2f}M\n")
                f.write(f"FLOPs: {complexity_stats.get('flops_g', 'N/A'):.2f}G\n")
                f.write(f"MACs: {complexity_stats.get('macs_g', 'N/A'):.2f}G\n")
            f.write(f"{'='*60}\n")
        
        print(f'✅ Training summary saved to {summary_file}')


if __name__ == '__main__':
    config = setting_config
    main(config)