import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Subset

from loader_isic2018 import ISIC2018_loader
from loader_isic2016 import ISIC2016_loader   
from loader_isic2017 import ISIC2017_loader   

from models.H_vmunet import H_vmunet
from engine import *
import os
import sys
import numpy as np
import random
import scipy.ndimage as ndimage
from sklearn.metrics import confusion_matrix

os.environ["CUDA_VISIBLE_DEVICES"] = "0" # "0, 1, 2, 3"

from utils import *
from configs.config_setting import setting_config

import warnings
warnings.filterwarnings("ignore")

# ---------- Helper function for HD95 ----------
def compute_hd95(pred_mask, gt_mask, spacing=(1, 1)):
    pred_bin = (pred_mask > 0.5).astype(np.uint8)
    gt_bin = (gt_mask > 0.5).astype(np.uint8)

    sum_pred = np.sum(pred_bin)
    sum_gt = np.sum(gt_bin)

    if sum_pred == 0 and sum_gt == 0:
        return 0.0
    if sum_pred == 0 or sum_gt == 0:
        return float(np.sqrt(pred_bin.shape[0]**2 + pred_bin.shape[1]**2))

    # Extract 1-pixel outer boundaries
    pred_border = pred_bin ^ ndimage.binary_erosion(pred_bin)
    gt_border = gt_bin ^ ndimage.binary_erosion(gt_bin)

    # Compute distance transforms to boundary pixels
    dist_gt = ndimage.distance_transform_edt(1 - gt_border, sampling=spacing)
    dist_pred = ndimage.distance_transform_edt(1 - pred_border, sampling=spacing)

    # Extract directed distances along edges
    d_pred_to_gt = dist_gt[pred_border == 1]
    d_gt_to_pred = dist_pred[gt_border == 1]

    p95_pred_to_gt = np.percentile(d_pred_to_gt, 95)
    p95_gt_to_pred = np.percentile(d_gt_to_pred, 95)

    return float(max(p95_pred_to_gt, p95_gt_to_pred))

# ---------- Bootstrap Evaluation ----------
def bootstrap_evaluate(model, test_dataset, config, logger, seeds):
    """
    Perform 5 inference runs with different seeds, each using a bootstrap sample
    of the test dataset (sampling with replacement). Compute metrics and return
    mean and std over the runs.
    """
    all_metrics = {
        'dice': [],
        'miou': [],
        'hd95': [],
        'accuracy': [],
        'precision': [],
        'recall': [],
        'specificity': []
    }
    
    for seed in seeds:
        # Set seed for reproducibility
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # Bootstrap sample indices (with replacement)
        n_samples = len(test_dataset)
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        bootstrap_dataset = Subset(test_dataset, indices)
        
        # Create DataLoader for this bootstrap sample
        bootstrap_loader = DataLoader(
            bootstrap_dataset,
            batch_size=1,
            shuffle=False,
            pin_memory=True,
            num_workers=config.num_workers,
            drop_last=True  # match test_loader's setting so batch shapes stay consistent
        )
        
        model.eval()
        preds = []
        gts = []
        hd95s = []
        
        with torch.no_grad():
            for data in bootstrap_loader:
                img, msk = data
                img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()
                out = model(img)
                if type(out) is tuple:
                    out = out[0]
                # Convert to numpy and threshold
                msk_np = msk.squeeze(1).cpu().detach().numpy()
                out_np = out.squeeze(1).cpu().detach().numpy()
                # Threshold predictions
                pred_bin = (out_np >= config.threshold).astype(np.float32)
                gt_bin = (msk_np >= 0.5).astype(np.float32)
                # Store for confusion matrix (flattened)
                preds.append(pred_bin.flatten())
                gts.append(gt_bin.flatten())
                # Compute HD95 per image
                hd95 = compute_hd95(pred_bin.squeeze(), gt_bin.squeeze())
                if np.isfinite(hd95):
                    hd95s.append(hd95)
                # Non-finite HD95 (no positive pixels in pred or gt) is skipped, not averaged in
        
        # Combine all predictions and ground truths
        preds = np.concatenate(preds)
        gts = np.concatenate(gts)
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(gts, preds).ravel()
        
        # Compute metrics
        total = tp + tn + fp + fn
        accuracy = (tp + tn) / total if total > 0 else 0.0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # recall
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        miou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        
        # Average HD95 over images (skip inf)
        hd95_valid = [h for h in hd95s if np.isfinite(h)]
        avg_hd95 = np.mean(hd95_valid) if hd95_valid else float('nan')
        
        # Store
        all_metrics['dice'].append(dice)
        all_metrics['miou'].append(miou)
        all_metrics['hd95'].append(avg_hd95)
        all_metrics['accuracy'].append(accuracy)
        all_metrics['precision'].append(precision)
        all_metrics['recall'].append(sensitivity)
        all_metrics['specificity'].append(specificity)
        
        # Log per seed
        log_msg = (f"Bootstrap seed {seed}: Dice={dice:.4f}, mIoU={miou:.4f}, "
                   f"HD95={avg_hd95:.4f}, Acc={accuracy:.4f}, Prec={precision:.4f}, "
                   f"Rec={sensitivity:.4f}, Spec={specificity:.4f}")
        print(log_msg)
        logger.info(log_msg)
    
    # Compute mean and std over the 5 seeds
    mean_std = {}
    for key, values in all_metrics.items():
        # Filter out NaN for HD95 if any, but we keep them
        values_arr = np.array(values)
        mean_std[key] = (np.nanmean(values_arr), np.nanstd(values_arr, ddof=1))
    
    # Save to file
    result_path = os.path.join(config.work_dir, 'mean_std_metrics.txt')
    with open(result_path, 'w') as f:
        f.write("Metric (Mean ± Std Dev over 5 bootstrap seeds)\n")
        for key, (mean_val, std_val) in mean_std.items():
            f.write(f"{key}: {mean_val:.6f} ± {std_val:.6f}\n")
    print(f"Mean ± Std metrics saved to {result_path}")
    logger.info(f"Mean ± Std metrics saved to {result_path}")
    for key, (mean_val, std_val) in mean_std.items():
        logger.info(f"{key}: {mean_val:.6f} ± {std_val:.6f}")
    
    return mean_std

# ---------- Main ----------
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

    log_config_info(config, logger)

    print('#----------GPU init----------#')
    set_seed(config.seed)
    gpu_ids = [0]# [0, 1, 2, 3]
    torch.cuda.empty_cache()

    print('#----------Preparing dataset----------#')
    if config.datasets == 'ISIC2018':
        train_dataset = ISIC2018_loader(path_Data = config.data_path, train = True, input_size=(config.input_size_h, config.input_size_w))
        val_dataset = ISIC2018_loader(path_Data = config.data_path, train = False, input_size=(config.input_size_h, config.input_size_w))
        test_dataset = ISIC2018_loader(path_Data = config.data_path, train = False, Test = True, input_size=(config.input_size_h, config.input_size_w))
    elif config.datasets == 'ISIC2016':
        train_dataset = ISIC2016_loader(path_Data = config.data_path, train = True, input_size=(config.input_size_h, config.input_size_w))
        val_dataset = ISIC2016_loader(path_Data = config.data_path, train = False, input_size=(config.input_size_h, config.input_size_w))
        test_dataset = ISIC2016_loader(path_Data = config.data_path, train = False, Test = True, input_size=(config.input_size_h, config.input_size_w))
    elif config.datasets == 'ISIC2017':
        train_dataset = ISIC2017_loader(path_Data = config.data_path, train = True, input_size=(config.input_size_h, config.input_size_w))
        val_dataset = ISIC2017_loader(path_Data = config.data_path, train = False, input_size=(config.input_size_h, config.input_size_w))
        test_dataset = ISIC2017_loader(path_Data = config.data_path, train = False, Test = True, input_size=(config.input_size_h, config.input_size_w))
    else:
        # Fallback for other datasets (e.g., Spleen, CVC‑ClinicDB)
        train_dataset = isic_loader(path_Data = config.data_path, train = True)
        val_dataset = isic_loader(path_Data = config.data_path, train = False)
        test_dataset = isic_loader(path_Data = config.data_path, train = False, Test = True)

    train_loader = DataLoader(train_dataset,
                                batch_size=config.batch_size, 
                                shuffle=True,
                                pin_memory=True,
                                num_workers=config.num_workers)
    val_loader = DataLoader(val_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True, 
                                num_workers=config.num_workers,
                                drop_last=True)
    test_loader = DataLoader(test_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True, 
                                num_workers=config.num_workers,
                                drop_last=True)

    print('#----------Prepareing Models----------#')
    model_cfg = config.model_config
    model = H_vmunet(num_classes=model_cfg['num_classes'], 
                    input_channels=model_cfg['input_channels'], 
                    c_list=model_cfg['c_list'], 
                    split_att=model_cfg['split_att'], 
                    bridge=model_cfg['bridge'],
                    drop_path_rate=model_cfg['drop_path_rate'])
    
    model = torch.nn.DataParallel(model.cuda(), device_ids=gpu_ids, output_device=gpu_ids[0])

    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)
    scaler = GradScaler()

    print('#----------Set other params----------#')
    min_loss = 999
    start_epoch = 1
    min_epoch = 1

    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        min_loss, min_epoch, loss = checkpoint['min_loss'], checkpoint['min_epoch'], checkpoint['loss']

        log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}'
        logger.info(log_info)

    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):

        torch.cuda.empty_cache()

        train_one_epoch(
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

        loss = val_one_epoch(
                val_loader,
                model,
                criterion,
                epoch,
                logger,
                config
            )

        if loss < min_loss:
            torch.save(model.module.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
            min_loss = loss
            min_epoch = epoch

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth')) 

    # ---------- Bootstrap Inference ----------
    if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
        print('#----------Loading best model for bootstrap inference----------#')
        best_weight = torch.load(os.path.join(checkpoint_dir, 'best.pth'), map_location=torch.device('cpu'))
        model.module.load_state_dict(best_weight)
        
        # Define 5 seeds for bootstrap
        seeds = [42, 123, 456, 789, 2024]
        print('#----------Starting bootstrap evaluation (5 seeds)----------#')
        bootstrap_evaluate(model, test_dataset, config, logger, seeds)
        
        # Rename best model for record
        os.rename(
            os.path.join(checkpoint_dir, 'best.pth'),
            os.path.join(checkpoint_dir, f'best-epoch{min_epoch}-loss{min_loss:.4f}.pth')
        )

if __name__ == '__main__':
    config = setting_config
    main(config)