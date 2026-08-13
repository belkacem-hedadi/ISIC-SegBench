import random
import torch
from torch.utils.data import DataLoader, Subset
import numpy as np

from config import DEVICE, BATCH_SIZE
from metrics import dice_coeff, mIoU, calculate_hd95, accuracy, precision, recall, specificity


# Comprehensive evaluation function 
def evaluate_model(model, test_loader):
    model.eval()
    test_dice, test_iou, test_hd95 = 0.0, 0.0, 0.0
    hd95_valid_count = 0
    all_images, all_masks, all_preds = [], [], []
    
    with torch.no_grad():
        for images, masks in test_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            outputs = model(images)
            
            # Save samples for visualization
            if len(all_images) < 15:
                all_images.append(images.cpu())
                all_masks.append(masks.cpu())
                all_preds.append(outputs.cpu())
            
            # Calculate metrics per image
            for i in range(outputs.shape[0]):
                test_dice += dice_coeff(outputs[i], masks[i]).item()
                test_iou += mIoU(outputs[i], masks[i]).item()
                
                # Calculate HD95
                pred_np = outputs[i].squeeze().cpu().numpy()
                target_np = masks[i].squeeze().cpu().numpy()
                hd95_val = calculate_hd95(pred_np, target_np)
                if not np.isnan(hd95_val):
                    test_hd95 += hd95_val
                    hd95_valid_count += 1
    
    avg_dice = test_dice / len(test_loader.dataset)
    avg_iou = test_iou / len(test_loader.dataset)
    avg_hd95 = test_hd95 / hd95_valid_count if hd95_valid_count > 0 else np.nan
    
    # Concatenate saved samples
    if all_images:
        sample_images = torch.cat(all_images)[:15]
        sample_masks = torch.cat(all_masks)[:15]
        sample_preds = torch.cat(all_preds)[:15]
    else:
        sample_images, sample_masks, sample_preds = None, None, None
    
    return avg_dice, avg_iou, avg_hd95, sample_images, sample_masks, sample_preds

# Bootstrap evaluation function 
def bootstrap_evaluation(model, test_dataset, seed_list=[42, 123, 456, 789, 2024]):
    """
    Perform bootstrap resampling on the test set to compute mean and std of metrics.
    Only inference is performed; the model is not retrained.
    Computes: Dice, IoU, HD95, Accuracy, Precision, Recall, Specificity.
    """
    model.eval()
    # Lists to store per-seed averaged metrics
    all_dice = []
    all_iou = []
    all_hd95 = []
    all_accuracy = []
    all_precision = []
    all_recall = []
    all_specificity = []
    per_seed_results = []
    
    for seed in seed_list:
        # Set seed for reproducible bootstrap sampling
        np.random.seed(seed)
        torch.manual_seed(seed)
        random.seed(seed)
        
        # Bootstrap sample indices (same size as test set, with replacement)
        n_test = len(test_dataset)
        indices = np.random.choice(n_test, size=n_test, replace=True)
        
        # Create a subset sampler
        bootstrap_dataset = Subset(test_dataset, indices)
        bootstrap_loader = DataLoader(bootstrap_dataset, batch_size=BATCH_SIZE, 
                                      shuffle=False, num_workers=4, pin_memory=True)
        
        # Accumulators for this seed
        dice_sum = 0.0
        iou_sum = 0.0
        hd95_sum = 0.0
        hd95_count = 0
        acc_sum = 0.0
        prec_sum = 0.0
        recall_sum = 0.0
        spec_sum = 0.0
        
        with torch.no_grad():
            for images, masks in bootstrap_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                outputs = model(images)
                
                for i in range(outputs.shape[0]):
                    # Existing metrics
                    dice_sum += dice_coeff(outputs[i], masks[i]).item()
                    iou_sum += mIoU(outputs[i], masks[i]).item()
                    
                    pred_np = outputs[i].squeeze().cpu().numpy()
                    target_np = masks[i].squeeze().cpu().numpy()
                    hd95_val = calculate_hd95(pred_np, target_np)
                    if not np.isnan(hd95_val):
                        hd95_sum += hd95_val
                        hd95_count += 1
                    
                    #  Accuracy, Precision, Recall, Specificity
                    acc_sum += accuracy(outputs[i], masks[i]).item()
                    prec_sum += precision(outputs[i], masks[i]).item()
                    recall_sum += recall(outputs[i], masks[i]).item()
                    spec_sum += specificity(outputs[i], masks[i]).item()
        
        # Average over the bootstrap sample
        n_bootstrap = len(bootstrap_dataset)
        avg_dice = dice_sum / n_bootstrap
        avg_iou = iou_sum / n_bootstrap
        avg_hd95 = hd95_sum / hd95_count if hd95_count > 0 else np.nan
        avg_acc = acc_sum / n_bootstrap
        avg_prec = prec_sum / n_bootstrap
        avg_recall = recall_sum / n_bootstrap
        avg_spec = spec_sum / n_bootstrap
        
        all_dice.append(avg_dice)
        all_iou.append(avg_iou)
        all_hd95.append(avg_hd95)
        all_accuracy.append(avg_acc)
        all_precision.append(avg_prec)
        all_recall.append(avg_recall)
        all_specificity.append(avg_spec)
        per_seed_results.append((seed, avg_dice, avg_iou, avg_hd95, avg_acc, avg_prec, avg_recall, avg_spec))
        
        print(f"Bootstrap seed {seed}: Dice={avg_dice:.4f}, IoU={avg_iou:.4f}, HD95={avg_hd95:.2f}, "
              f"Acc={avg_acc:.4f}, Prec={avg_prec:.4f}, Recall={avg_recall:.4f}, Spec={avg_spec:.4f}")
    
    # Compute mean and std for each metric (ignore NaN for HD95)
    def mean_std(values):
        valid = [v for v in values if not np.isnan(v)]
        if valid:
            return np.mean(valid), np.std(valid, ddof=1)
        else:
            return np.nan, np.nan
    
    dice_mean, dice_std = mean_std(all_dice)
    iou_mean, iou_std = mean_std(all_iou)
    hd95_mean, hd95_std = mean_std(all_hd95)
    acc_mean, acc_std = mean_std(all_accuracy)
    prec_mean, prec_std = mean_std(all_precision)
    recall_mean, recall_std = mean_std(all_recall)
    spec_mean, spec_std = mean_std(all_specificity)
    
    return {
        'dice': (dice_mean, dice_std),
        'iou': (iou_mean, iou_std),
        'hd95': (hd95_mean, hd95_std),
        'accuracy': (acc_mean, acc_std),
        'precision': (prec_mean, prec_std),
        'recall': (recall_mean, recall_std),
        'specificity': (spec_mean, spec_std),
        'per_seed': per_seed_results
    }
