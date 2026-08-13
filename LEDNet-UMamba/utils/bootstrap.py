"""Bootstrap resampling evaluation on the test set (mean ± std of segmentation metrics)."""
import os
import torch
import numpy as np
from utils.metrics import compute_metrics

def bootstrap_evaluation(model, test_loader, seeds, device, output_dir):
    """
    Perform bootstrap inference on the test set.
    model: trained PyTorch model (in eval mode)
    test_loader: DataLoader with batch_size=1
    seeds: list of int
    device: 'cuda' or 'cpu'
    output_dir: where to save results
    Returns dict of (mean, std) for each metric.
    """
    # Gather all test images and masks (batch size = 1)
    all_images = []
    all_masks = []
    for img, mask in test_loader:
        all_images.append(img.squeeze(0))  # remove batch dim
        all_masks.append(mask.squeeze(0))
    N = len(all_images)

    bootstrap_results = []  # list of dicts per seed

    for seed in seeds:
        rng = np.random.default_rng(seed)
        indices = rng.choice(N, size=N, replace=True)

        preds_list = []
        trues_list = []
        with torch.no_grad():
            for idx in indices:
                img = all_images[idx].unsqueeze(0).to(device)
                mask = all_masks[idx].unsqueeze(0).to(device)
                
                seg_out = model(img)          
                
                # --- Cast both to binary integers (0 or 1) immediately ---
                pred = (torch.sigmoid(seg_out) > 0.5).int()
                mask = (mask > 0.5).int()
                
                preds_list.append(pred.cpu().numpy())
                trues_list.append(mask.cpu().numpy())

        preds = np.array(preds_list).squeeze(1)   # (N, H, W) ints
        trues = np.array(trues_list).squeeze(1)   # (N, H, W) ints

        metrics = compute_metrics(preds, trues)
        bootstrap_results.append(metrics)

    # Save individual results
    individual_path = os.path.join(output_dir, 'individual_bootstrap_results.txt')
    with open(individual_path, 'w') as f:
        f.write("Individual Bootstrap Results\n")
        f.write("============================\n\n")
        for seed, metrics in zip(seeds, bootstrap_results):
            f.write(f"Seed {seed}:\n")
            for k, v in metrics.items():
                f.write(f"  {k}: {v:.6f}\n")
            f.write("\n")

    # Compute mean and sample std (ddof=1)
    aggregated = {}
    for metric in bootstrap_results[0].keys():
        values = [res[metric] for res in bootstrap_results]
        mean = np.mean(values)
        std = np.std(values, ddof=1)
        aggregated[metric] = (mean, std)

    # Save aggregated results
    mean_std_path = os.path.join(output_dir, 'mean_std_metrics.txt')
    with open(mean_std_path, 'w') as f:
        f.write("Bootstrap Inference Results\n")
        f.write("===========================\n\n")
        f.write(f"Number of bootstrap runs: {len(seeds)}\n")
        f.write(f"Seeds: {seeds}\n")
        f.write(f"Bootstrap sample size: {N}\n\n")

        f.write("Individual Bootstrap Results\n")
        f.write("============================\n\n")
        for seed, metrics in zip(seeds, bootstrap_results):
            f.write(f"Seed {seed}:\n")
            for k, v in metrics.items():
                f.write(f"  {k}: {v:.6f}\n")
            f.write("\n")

        f.write("\nFinal Mean ± Sample Standard Deviation\n")
        f.write("======================================\n\n")
        for metric, (mean, std) in aggregated.items():
            f.write(f"{metric:12s}: {mean:.6f} ± {std:.6f}\n")

    return aggregated