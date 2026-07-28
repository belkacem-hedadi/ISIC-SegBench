import torch
import numpy as np
from tqdm import tqdm
from SegDT.utils.misc import rgb_to_grayscale   

def evaluate(
    args,
    model,
    vae,
    scheduler,
    dataloader,
    coordinator,
    writer,
    global_step,
    device,
    sp_rank
):
    model.eval()
    metrics = {
        "accuracy": [],
        "sensitivity": [],
        "specificity": [],
        "precision": [],
        "f1_score": [],
        "jaccard_similarity": [],
        "dice_coefficient": []
    }

    with tqdm(
            enumerate(dataloader),
            desc=f"Validation Step {global_step}",
            disable=not coordinator.is_master() if coordinator else False,
            total=len(dataloader),
        ) as pbar:

        for step, batch in pbar:
            images = batch["images"].to(device)
            masks = batch["masks"].to(device)
            masks = (masks > 0.5).float()

            y = vae.encode(images.float()).latents
            z = torch.randn(y.shape[0], 4, 32, 32, device=device)

            model_kwargs = dict(y=y)
            z_sample = scheduler.sample(
                model, z.shape, z, device=device,
                model_kwargs=model_kwargs,
                num_timesteps=scheduler.num_sampling_steps
            )

            samples = vae.decode(z_sample.float()).sample
            samples_gray = rgb_to_grayscale(samples)

            labels = (masks > args.threshold).float().cpu()
            outputs = (samples_gray > args.threshold).float().cpu()

            for i in range(labels.size(0)):
                gt = labels[i]
                pred = outputs[i]
                gt_bin = (gt > 0.5).float()
                pred_bin = (pred > 0.5).float()

                tp = ((pred_bin == 1) & (gt_bin == 1)).sum().item()
                tn = ((pred_bin == 0) & (gt_bin == 0)).sum().item()
                fp = ((pred_bin == 1) & (gt_bin == 0)).sum().item()
                fn = ((pred_bin == 0) & (gt_bin == 1)).sum().item()

                metrics["accuracy"].append((tp + tn) / (tp + tn + fp + fn + 1e-8))
                metrics["sensitivity"].append(tp / (tp + fn + 1e-8))
                metrics["specificity"].append(tn / (tn + fp + 1e-8))
                metrics["precision"].append(tp / (tp + fp + 1e-8))
                dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
                metrics["dice_coefficient"].append(dice)
                metrics["f1_score"].append(dice)
                metrics["jaccard_similarity"].append(tp / (tp + fp + fn + 1e-8))

    averaged_metrics = {k: np.mean(v) for k, v in metrics.items() if v}
    if writer is not None:
        for metric, value in averaged_metrics.items():
            writer.add_scalar(f"Evaluation/{metric}", value, global_step)
    return averaged_metrics

def find_optimal_threshold(model, vae, scheduler, val_loader,
                          device, coordinator=None):
    print("\n🔍 Sweeping thresholds on validation set (0.1 to 0.5, step 0.05)...")
    thresholds = np.arange(0.1, 0.55, 0.05)
    best_dice, best_thr = 0.0, 0.2

    class DummyArgs:
        def __init__(self, thr):
            self.threshold = thr
            self.experiment_directory = "."

    for thr in thresholds:
        args = DummyArgs(thr)
        metrics = evaluate(
            args, model, vae, scheduler, val_loader, coordinator,
            None, 0, device, 0
        )
        dice = metrics["dice_coefficient"]
        print(f"   thr={thr:.2f} → Dice={dice:.4f}")
        if dice > best_dice:
            best_dice, best_thr = dice, thr

    print(f"✅ Selected threshold = {best_thr:.2f} (Dice={best_dice:.4f})")
    return best_thr, best_dice



def compute_accuracy(pred, gt, threshold=0.5):
    pred_bin = (pred > threshold).float()
    gt_bin = (gt > threshold).float()
    correct = (pred_bin == gt_bin).sum().item()
    total = pred.numel()
    return correct / total

def compute_sensitivity(pred, gt, threshold=0.5):
    pred_bin = (pred > threshold).float()
    gt_bin = (gt > threshold).float()
    tp = ((pred_bin == 1) & (gt_bin == 1)).sum().item()
    fn = ((pred_bin == 0) & (gt_bin == 1)).sum().item()
    return tp / (tp + fn + 1e-8)

def compute_specificity(pred, gt, threshold=0.5):
    pred_bin = (pred > threshold).float()
    gt_bin = (gt > threshold).float()
    tn = ((pred_bin == 0) & (gt_bin == 0)).sum().item()
    fp = ((pred_bin == 1) & (gt_bin == 0)).sum().item()
    return tn / (tn + fp + 1e-8)

def compute_precision(pred, gt, threshold=0.5):
    pred_bin = (pred > threshold).float()
    gt_bin = (gt > threshold).float()
    tp = ((pred_bin == 1) & (gt_bin == 1)).sum().item()
    fp = ((pred_bin == 1) & (gt_bin == 0)).sum().item()
    return tp / (tp + fp + 1e-8)

def compute_f1_score(pred, gt, threshold=0.5):
    precision = compute_precision(pred, gt, threshold)
    recall = compute_sensitivity(pred, gt, threshold)
    return 2 * precision * recall / (precision + recall + 1e-8)

def compute_jaccard_similarity(pred, gt, threshold=0.5):
    pred_bin = (pred > threshold).float()
    gt_bin = (gt > threshold).float()
    intersection = ((pred_bin == 1) & (gt_bin == 1)).sum().item()
    union = ((pred_bin == 1) | (gt_bin == 1)).sum().item()
    return intersection / (union + 1e-8)

def compute_dice_coefficient(pred, gt, threshold=0.5):
    pred_bin = (pred > threshold).float()
    gt_bin = (gt > threshold).float()
    intersection = ((pred_bin == 1) & (gt_bin == 1)).sum().item()
    pred_sum = (pred_bin == 1).sum().item()
    gt_sum = (gt_bin == 1).sum().item()
    return 2 * intersection / (pred_sum + gt_sum + 1e-8)