import random
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import numpy as np

from config import DEVICE, BATCH_SIZE
from metrics import calculate_metrics, compute_hd95, compute_additional_metrics


# ---------- Bootstrap evaluation  ----------
def bootstrap_evaluation(model, dataset, seeds, batch_size=BATCH_SIZE, device=DEVICE):
    """
    Perform inference on bootstrap samples of the dataset for each seed.
    Returns dict with mean and std for dice, iou, hd95, accuracy, precision, recall, specificity.
    """
    model.eval()
    # Lists to store per-run averages
    dice_list = []
    iou_list = []
    hd95_list = []
    acc_list = []
    prec_list = []
    rec_list = []
    spec_list = []
    
    for seed in seeds:
        print(f"\n--- Bootstrap run with seed {seed} ---")
        # Set all seeds for reproducibility
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        
        # Create bootstrap indices: sample with replacement, same size as dataset
        n = len(dataset)
        indices = torch.randint(0, n, (n,), generator=torch.Generator().manual_seed(seed)).tolist()
        bootstrap_dataset = Subset(dataset, indices)
        bootstrap_loader = DataLoader(
            bootstrap_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=torch.cuda.is_available()
        )
        
        run_dice = 0.0
        run_iou = 0.0
        run_hd95 = 0.0
        run_acc = 0.0
        run_prec = 0.0
        run_rec = 0.0
        run_spec = 0.0
        valid_samples = 0
        
        with torch.no_grad():
            for images, masks, _ in tqdm(bootstrap_loader, desc=f"Seed {seed}"):
                if masks is None:
                    continue
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                
                # Compute per-image metrics
                for i in range(images.size(0)):
                    pred = outputs[i]
                    target = masks[i]
                    # Compute HD95; skip if inf (empty mask)
                    hd95 = compute_hd95(pred, target)
                    if np.isinf(hd95):
                        continue  # skip this sample entirely
                    
                    # Dice and IoU
                    dice, iou = calculate_metrics(pred.unsqueeze(0), target.unsqueeze(0))
                    # Additional metrics
                    acc, prec, rec, spec = compute_additional_metrics(pred.unsqueeze(0), target.unsqueeze(0))
                    
                    run_dice += dice
                    run_iou += iou
                    run_hd95 += hd95
                    run_acc += acc
                    run_prec += prec
                    run_rec += rec
                    run_spec += spec
                    valid_samples += 1
        
        if valid_samples == 0:
            print(f"Warning: No valid samples for seed {seed}. Skipping.")
            continue
        
        avg_dice = run_dice / valid_samples
        avg_iou = run_iou / valid_samples
        avg_hd95 = run_hd95 / valid_samples
        avg_acc = run_acc / valid_samples
        avg_prec = run_prec / valid_samples
        avg_rec = run_rec / valid_samples
        avg_spec = run_spec / valid_samples
        
        dice_list.append(avg_dice)
        iou_list.append(avg_iou)
        hd95_list.append(avg_hd95)
        acc_list.append(avg_acc)
        prec_list.append(avg_prec)
        rec_list.append(avg_rec)
        spec_list.append(avg_spec)
        
        print(f"Seed {seed}: Dice={avg_dice:.4f}, IoU={avg_iou:.4f}, HD95={avg_hd95:.4f}, "
              f"Acc={avg_acc:.4f}, Prec={avg_prec:.4f}, Rec={avg_rec:.4f}, Spec={avg_spec:.4f}")
    
    if len(dice_list) == 0:
        return None
    
    # Compute mean and std (sample std, ddof=1)
    results = {
        'dice': (np.mean(dice_list), np.std(dice_list, ddof=1)),
        'iou': (np.mean(iou_list), np.std(iou_list, ddof=1)),
        'hd95': (np.mean(hd95_list), np.std(hd95_list, ddof=1)),
        'accuracy': (np.mean(acc_list), np.std(acc_list, ddof=1)),
        'precision': (np.mean(prec_list), np.std(prec_list, ddof=1)),
        'recall': (np.mean(rec_list), np.std(rec_list, ddof=1)),
        'specificity': (np.mean(spec_list), np.std(spec_list, ddof=1))
    }
    return results
