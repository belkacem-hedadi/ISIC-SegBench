import random
import torch
import torch.utils.data as data
import numpy as np
from tqdm import tqdm

from config import BATCH_SIZE, DEVICE
from metrics import dice_coeff, mIoU, compute_hd95, compute_accuracy, compute_precision, compute_recall, compute_specificity


def bootstrap_evaluation(model, test_dataset, seeds=[42, 123, 456, 789, 2024],
                         batch_size=BATCH_SIZE, device=DEVICE):
    """
    Perform bootstrapped inference on test dataset with given seeds.
    Returns mean and std for Dice, IoU, HD95, Accuracy, Precision, Recall, Specificity.
    """
    model.eval()
    n_samples = len(test_dataset)
    
    # Lists to store per-bootstrap average metrics
    all_dice = []
    all_iou = []
    all_hd95 = []
    all_accuracy = []
    all_precision = []
    all_recall = []
    all_specificity = []
    
    print("\n" + "="*70)
    print("BOOTSTRAP INFERENCE (5 seeds, sampling with replacement)")
    print("="*70)
    
    for seed_idx, seed in enumerate(seeds):
        # Set all random seeds for reproducibility
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        # Generate bootstrap indices
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        subset = torch.utils.data.Subset(test_dataset, indices)
        loader = data.DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        # Lists for per-image metrics in this bootstrap run
        dice_list = []
        iou_list = []
        hd95_list = []
        acc_list = []
        prec_list = []
        rec_list = []
        spec_list = []
        
        with torch.no_grad():
            for images, masks in tqdm(loader, desc=f"Seed {seed} (pass {seed_idx+1}/5)"):
                images, masks = images.to(device), masks.to(device)
                outputs, _ = model(images)
                outputs = torch.sigmoid(outputs)
                # Per-image metrics
                for i in range(images.size(0)):
                    pred = outputs[i]
                    target = masks[i]
                    
                    dice = dice_coeff(pred.unsqueeze(0), target.unsqueeze(0)).item()
                    iou = mIoU(pred.unsqueeze(0), target.unsqueeze(0)).item()
                    hd = compute_hd95(pred, target)
                    acc = compute_accuracy(pred, target)
                    prec = compute_precision(pred, target)
                    rec = compute_recall(pred, target)
                    spec = compute_specificity(pred, target)
                    
                    dice_list.append(dice)
                    iou_list.append(iou)
                    if hd is not None:
                        hd95_list.append(hd)
                    acc_list.append(acc)
                    prec_list.append(prec)
                    rec_list.append(rec)
                    spec_list.append(spec)
        
        # Average over images for this bootstrap sample
        avg_dice = np.mean(dice_list)
        avg_iou = np.mean(iou_list)
        valid_hd = [h for h in hd95_list if h is not None and h != float('inf')]
        avg_hd95 = np.mean(valid_hd) if valid_hd else None
        avg_acc = np.mean(acc_list)
        avg_prec = np.mean(prec_list)
        avg_rec = np.mean(rec_list)
        avg_spec = np.mean(spec_list)
        
        all_dice.append(avg_dice)
        all_iou.append(avg_iou)
        all_hd95.append(avg_hd95)
        all_accuracy.append(avg_acc)
        all_precision.append(avg_prec)
        all_recall.append(avg_rec)
        all_specificity.append(avg_spec)
        
        print(f"  Seed {seed}: Dice={avg_dice:.4f}, IoU={avg_iou:.4f}, HD95={avg_hd95 if avg_hd95 is not None else 'N/A'}, "
              f"Acc={avg_acc:.4f}, Prec={avg_prec:.4f}, Rec={avg_rec:.4f}, Spec={avg_spec:.4f}")
    
    # Compute mean and sample standard deviation across bootstrap runs
    mean_dice = np.mean(all_dice)
    std_dice = np.std(all_dice, ddof=1)
    mean_iou = np.mean(all_iou)
    std_iou = np.std(all_iou, ddof=1)
    valid_hd_all = [h for h in all_hd95 if h is not None]
    if valid_hd_all:
        mean_hd95 = np.mean(valid_hd_all)
        std_hd95 = np.std(valid_hd_all, ddof=1)
    else:
        mean_hd95 = None
        std_hd95 = None
    mean_acc = np.mean(all_accuracy)
    std_acc = np.std(all_accuracy, ddof=1)
    mean_prec = np.mean(all_precision)
    std_prec = np.std(all_precision, ddof=1)
    mean_rec = np.mean(all_recall)
    std_rec = np.std(all_recall, ddof=1)
    mean_spec = np.mean(all_specificity)
    std_spec = np.std(all_specificity, ddof=1)
    
    return (mean_dice, std_dice, mean_iou, std_iou, mean_hd95, std_hd95,
            mean_acc, std_acc, mean_prec, std_prec, mean_rec, std_rec,
            mean_spec, std_spec,
            all_dice, all_iou, all_hd95, all_accuracy, all_precision, all_recall, all_specificity)
