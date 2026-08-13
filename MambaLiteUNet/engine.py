import os
import numpy as np
from tqdm import tqdm
import torch
from torch.cuda.amp import autocast
from sklearn.metrics import confusion_matrix
from scipy.ndimage import distance_transform_edt, binary_erosion
from utils import save_imgs


def train_one_epoch(train_loader,
                    model,
                    criterion, 
                    optimizer, 
                    scheduler,
                    epoch, 
                    logger, 
                    config, 
                    scaler=None):
    '''
    train model for one epoch
    '''
    # switch to train mode
    model.train() 
 
    loss_list = []

    for iter, data in enumerate(train_loader):
        optimizer.zero_grad()
        images, targets = data
        images, targets = images.cuda(non_blocking=True).float(), targets.cuda(non_blocking=True).float()
        if config.amp:
            with autocast():
                out = model(images)
                loss = criterion(out, targets)      
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(images)
            loss = criterion(out, targets)
            loss.backward()
            optimizer.step()
        
        loss_list.append(loss.item())

        now_lr = optimizer.state_dict()['param_groups'][0]['lr']
        if iter % config.print_interval == 0:
            log_info = f'train: epoch {epoch}, iter:{iter}, loss: {np.mean(loss_list):.4f}, lr: {now_lr}'
            print(log_info)
            logger.info(log_info)
    scheduler.step() 


def val_one_epoch(test_loader,
                    model,
                    criterion, 
                    epoch, 
                    logger,
                    config):
    # switch to evaluate mode
    model.eval()
    preds = []
    gts = []
    loss_list = []
    with torch.no_grad():
        for data in tqdm(test_loader):
            img, msk = data
            img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()
            out = model(img)
            loss = criterion(out, msk)
            loss_list.append(loss.item())
            gts.append(msk.squeeze(1).cpu().detach().numpy())
            if type(out) is tuple:
                out = out[0]
            out = out.squeeze(1).cpu().detach().numpy()
            preds.append(out) 

    if epoch % config.val_interval == 0:
        preds = np.array(preds).reshape(-1)
        gts = np.array(gts).reshape(-1)

        y_pre = np.where(preds>=config.threshold, 1, 0)
        y_true = np.where(gts>=0.5, 1, 0)

        confusion = confusion_matrix(y_true, y_pre)
        TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1] 

        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

        log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}, miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
                specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

    else:
        log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}'
        print(log_info)
        logger.info(log_info)
    
    return np.mean(loss_list)


def compute_hd95(pred_binary, gt_binary, spacing=(1,1)):
    """
    Compute 95th percentile Surface Hausdorff distance between two binary masks.
    Masks should be 2D numpy arrays (H, W).
    """
    pred_mask = pred_binary.astype(bool)
    gt_mask = gt_binary.astype(bool)

    sum_pred = np.sum(pred_mask)
    sum_gt = np.sum(gt_mask)
    
    # Perfect True Negative
    if sum_pred == 0 and sum_gt == 0:
        return 0.0
    
    # Complete Miss (False Positive or False Negative)
    if sum_pred == 0 or sum_gt == 0:
        return float(np.sqrt(pred_mask.shape[0]**2 + pred_mask.shape[1]**2))

    # Extract 1-pixel outer boundaries
    pred_edge = pred_mask ^ binary_erosion(pred_mask)
    gt_edge = gt_mask ^ binary_erosion(gt_mask)

    # Fallback if erosion wipes out extremely small masks
    if not np.any(pred_edge): pred_edge = pred_mask
    if not np.any(gt_edge): gt_edge = gt_mask

    # Distance transforms strictly along the boundary edges
    dt_gt = distance_transform_edt(~gt_edge, sampling=spacing)
    distances_pred_to_gt = dt_gt[pred_edge]

    dt_pred = distance_transform_edt(~pred_edge, sampling=spacing)
    distances_gt_to_pred = dt_pred[gt_edge]

    hd95_pred_to_gt = np.percentile(distances_pred_to_gt, 95)
    hd95_gt_to_pred = np.percentile(distances_gt_to_pred, 95)

    return float(max(hd95_pred_to_gt, hd95_gt_to_pred))


def test_one_epoch(test_loader,
                    model,
                    criterion,
                    logger,
                    config,
                    test_data_name=None,
                    bootstrap_indices=None):
    # switch to evaluate mode
    model.eval()
    preds = []
    gts = []
    loss_list = []
    per_image_hd95 = []
    
    with torch.no_grad():
        # If bootstrap_indices is provided, iterate over those indices
        if bootstrap_indices is not None:
            # Get all data from the loader first
            all_data = []
            for data in test_loader:
                all_data.append(data)
            
            # Sample according to bootstrap indices
            for idx in bootstrap_indices:
                img, msk = all_data[idx]
                img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()
                out = model(img)
                loss = criterion(out, msk)
                loss_list.append(loss.item())
                
                msk_np = msk.squeeze(1).cpu().detach().numpy()
                if type(out) is tuple:
                    out = out[0]
                out_np = out.squeeze(1).cpu().detach().numpy()
                
                gts.append(msk_np)
                preds.append(out_np)
                
                # Compute per-image HD95 before flattening
                for b in range(msk_np.shape[0]):
                    pred_bin = out_np[b] >= config.threshold
                    gt_bin = msk_np[b] >= 0.5
                    per_image_hd95.append(compute_hd95(pred_bin, gt_bin))

        else:
            # Standard evaluation over the entire test set
            for i, data in enumerate(tqdm(test_loader)):
                img, msk = data
                img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()
                out = model(img)
                loss = criterion(out, msk)
                loss_list.append(loss.item())
                
                msk_np = msk.squeeze(1).cpu().detach().numpy()
                if type(out) is tuple:
                    out = out[0]
                out_np = out.squeeze(1).cpu().detach().numpy()
                
                gts.append(msk_np)
                preds.append(out_np) 

                # Compute per-image HD95 before flattening
                for b in range(msk_np.shape[0]):
                    pred_bin = out_np[b] >= config.threshold
                    gt_bin = msk_np[b] >= 0.5
                    per_image_hd95.append(compute_hd95(pred_bin, gt_bin))

                # Save img, gt, and pred together
                save_imgs(img, msk_np, out_np, i, config.work_dir + 'outputs/', config.datasets, config.threshold, test_data_name=test_data_name)
            
        preds = np.array(preds).reshape(-1)
        gts = np.array(gts).reshape(-1)

        y_pre = np.where(preds>=config.threshold, 1, 0)
        y_true = np.where(gts>=0.5, 1, 0)

        confusion = confusion_matrix(y_true, y_pre)
        # Handle case where confusion matrix might be 2x2 only if both classes exist
        if confusion.shape == (2, 2):
            TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1]
        else:
            # Only one class present
            if confusion.shape == (1, 1):
                if y_true[0] == 0:
                    TN = confusion[0,0]
                    TP = FP = FN = 0
                else:
                    TP = confusion[0,0]
                    TN = FP = FN = 0
            else:
                # Fallback
                TN = FP = FN = TP = 0

        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        precision = float(TP) / float(TP + FP) if float(TP + FP) != 0 else 0
        f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

        # compute average HD95 based on the per-image list
        hd95 = np.mean(per_image_hd95) if per_image_hd95 else 0.0

        log_info = f'test of best model{" (bootstrap)" if bootstrap_indices is not None else ""}, loss: {np.mean(loss_list):.4f}, miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, precision: {precision}, specificity: {specificity}, sensitivity: {sensitivity}, HD95: {hd95:.4f}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

    return {
        'loss': np.mean(loss_list),
        'miou': miou,
        'f1_or_dsc': f1_or_dsc,
        'accuracy': accuracy,
        'specificity': specificity,
        'sensitivity': sensitivity,
        'precision': precision,
        'hd95': hd95,
        'confusion_matrix': confusion,
        'TP': TP,
        'TN': TN,
        'FP': FP,
        'FN': FN
    }


def evaluate_bootstrap(test_loader, model, criterion, logger, config, test_data_name=None):
    """
    Perform bootstrap inference evaluation with 5 fixed seeds.
    
    Returns:
        dict: Contains individual results for each seed and aggregated mean/std.
    """
    bootstrap_seeds = [42, 123, 456, 789, 2024]
    all_results = {}
    metrics_values = {
        'miou': [],
        'f1_or_dsc': [],
        'accuracy': [],
        'specificity': [],
        'sensitivity': [],
        'precision': [],
        'hd95': []
    }
    
    # Get all data from the loader to enable bootstrap sampling
    all_data = []
    for data in test_loader:
        all_data.append(data)
    n_samples = len(all_data)
    
    print(f"\n{'='*50}")
    print(f"BOOTSTRAP EVALUATION (Inference Only)")
    print(f"Test set size: {n_samples}")
    print(f"Bootstrap seeds: {bootstrap_seeds}")
    print(f"{'='*50}\n")
    
    for seed in bootstrap_seeds:
        # Set seed for reproducibility
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        
        # Generate bootstrap indices with replacement
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        
        print(f"Running bootstrap inference with seed {seed}...")
        
        # Run inference on bootstrap sample
        result = test_one_epoch(
            test_loader,
            model,
            criterion,
            logger,
            config,
            test_data_name=test_data_name,
            bootstrap_indices=indices
        )
        
        # Store results
        all_results[seed] = {
            'miou': result['miou'],
            'f1_or_dsc': result['f1_or_dsc'],
            'accuracy': result['accuracy'],
            'specificity': result['specificity'],
            'sensitivity': result['sensitivity'],
            'precision': result['precision'],
            'hd95': result['hd95'],
            'loss': result['loss']
        }
        
        # Collect for aggregation
        metrics_values['miou'].append(result['miou'])
        metrics_values['f1_or_dsc'].append(result['f1_or_dsc'])
        metrics_values['accuracy'].append(result['accuracy'])
        metrics_values['specificity'].append(result['specificity'])
        metrics_values['sensitivity'].append(result['sensitivity'])
        metrics_values['precision'].append(result['precision'])
        metrics_values['hd95'].append(result['hd95'])
    
    # Calculate mean and sample standard deviation (ddof=1)
    aggregated = {}
    for metric_name, values in metrics_values.items():
        aggregated[metric_name] = {
            'mean': np.mean(values),
            'std': np.std(values, ddof=1),
            'values': values
        }
    
    # Save individual results and aggregated results
    save_bootstrap_results(all_results, aggregated, config, n_samples, bootstrap_seeds)
    
    return all_results, aggregated


def save_bootstrap_results(all_results, aggregated, config, n_samples, bootstrap_seeds):
    """Save bootstrap results to a text file."""
    output_dir = config.work_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    filepath = os.path.join(output_dir, 'mean_std_metrics.txt')
    
    with open(filepath, 'w') as f:
        f.write("Bootstrap Inference Results\n")
        f.write("=" * 30 + "\n\n")
        f.write(f"Number of bootstrap runs: {len(bootstrap_seeds)}\n")
        f.write(f"Seeds: {bootstrap_seeds}\n")
        f.write(f"Bootstrap sample size: {n_samples}\n\n")
        
        f.write("Individual Bootstrap Results\n")
        f.write("=" * 30 + "\n\n")
        
        for seed in bootstrap_seeds:
            res = all_results[seed]
            f.write(f"Seed {seed}:\n")
            f.write(f"  Dice (F1):       {res['f1_or_dsc']:.6f}\n")
            f.write(f"  mIoU:            {res['miou']:.6f}\n")
            f.write(f"  HD95:            {res['hd95']:.6f}\n")
            f.write(f"  Accuracy:        {res['accuracy']:.6f}\n")
            f.write(f"  Precision:       {res['precision']:.6f}\n")
            f.write(f"  Recall (Sens):   {res['sensitivity']:.6f}\n")
            f.write(f"  Specificity:     {res['specificity']:.6f}\n")
            f.write(f"  Loss:            {res['loss']:.6f}\n\n")
        
        f.write("\nFinal Mean ± Sample Standard Deviation\n")
        f.write("=" * 40 + "\n\n")
        
        metric_names = {
            'f1_or_dsc': 'Dice (F1)',
            'miou': 'mIoU',
            'hd95': 'HD95',
            'accuracy': 'Accuracy',
            'precision': 'Precision',
            'sensitivity': 'Recall (Sensitivity)',
            'specificity': 'Specificity'
        }
        
        for metric_key, display_name in metric_names.items():
            mean_val = aggregated[metric_key]['mean']
            std_val = aggregated[metric_key]['std']
            f.write(f"{display_name:25s}: {mean_val:.6f} ± {std_val:.6f}\n")
        
        f.write("\n" + "=" * 40 + "\n")
        f.write(f"Bootstrap runs: {len(bootstrap_seeds)}\n")
        f.write(f"Seeds: {bootstrap_seeds}\n")
        f.write(f"Bootstrap sample size: {n_samples}\n")
    
    # Also print to console
    print("\n" + "=" * 50)
    print("FINAL BOOTSTRAP TEST RESULTS")
    print("=" * 50)
    print()
    for metric_key, display_name in metric_names.items():
        mean_val = aggregated[metric_key]['mean']
        std_val = aggregated[metric_key]['std']
        print(f"{display_name:25s}: {mean_val:.6f} ± {std_val:.6f}")
    print()
    print(f"Seeds: {bootstrap_seeds}")
    print(f"Bootstrap runs: {len(bootstrap_seeds)}")
    print(f"Bootstrap sample size: {n_samples}")
    print("=" * 50)