import argparse
import os
import sys
import random
import numpy as np
import torch as th
import torchvision.transforms as transforms
from torch.utils.data import Subset, DataLoader
from collections import OrderedDict
import json
from scipy.spatial import cKDTree

sys.path.append(".")
from guided_diffusion import dist_util, logger
from guided_diffusion.bratsloader import BRATSDataset3D
from guided_diffusion.isicloader import ISICDataset
from guided_diffusion.custom_dataset_loader import CustomDataset
from guided_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
)

# ------------------- Metric functions -------------------
def iou_score(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 1.0
    return intersection / union

def dice_score(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    denom = pred_mask.sum() + gt_mask.sum()
    if denom == 0:
        return 1.0
    return (2. * intersection) / denom

def accuracy(pred_mask, gt_mask):
    return (pred_mask == gt_mask).mean()

def precision_recall_specificity(pred_mask, gt_mask):
    tp = np.logical_and(pred_mask, gt_mask).sum()
    fp = np.logical_and(pred_mask, np.logical_not(gt_mask)).sum()
    fn = np.logical_and(np.logical_not(pred_mask), gt_mask).sum()
    tn = np.logical_and(np.logical_not(pred_mask), np.logical_not(gt_mask)).sum()
    eps = 1e-8
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    spec = tn / (tn + fp + eps)
    return prec, rec, spec

def hausdorff95(pred_mask, gt_mask):
    pred_points = np.argwhere(pred_mask)
    gt_points = np.argwhere(gt_mask)
    
    if len(pred_points) == 0 and len(gt_points) == 0:
        return 0.0 
    elif len(pred_points) == 0 or len(gt_points) == 0:
        return np.sqrt(pred_mask.shape[0]**2 + pred_mask.shape[1]**2) 
        
    tree_pred = cKDTree(pred_points)
    tree_gt = cKDTree(gt_points)
    
    d_pred_to_gt, _ = tree_gt.query(pred_points)
    d_gt_to_pred, _ = tree_pred.query(gt_points)
    
    hd95_1 = np.percentile(d_pred_to_gt, 95)
    hd95_2 = np.percentile(d_gt_to_pred, 95)
    
    return max(hd95_1, hd95_2)

def eval_seg_single(pred_tensor, gt_tensor, threshold=0.5):
    """
    pred_tensor: [1, H, W] or [H, W] (torch tensor) – assumed in [0,1]
    gt_tensor: [1, H, W] or [H, W]
    Returns dict of metrics.
    """
    if pred_tensor.dim() == 3:
        pred = pred_tensor.squeeze().cpu().numpy()
    else:
        pred = pred_tensor.cpu().numpy()
    if gt_tensor.dim() == 3:
        gt = gt_tensor.squeeze().cpu().numpy()
    else:
        gt = gt_tensor.cpu().numpy()
    # No normalization needed – pred is already in [0,1]
    pred_bin = (pred >= threshold).astype(np.uint8)
    gt_bin = (gt >= threshold).astype(np.uint8)
    return {
        'iou': iou_score(pred_bin, gt_bin),
        'dice': dice_score(pred_bin, gt_bin),
        'acc': accuracy(pred_bin, gt_bin),
        'prec': precision_recall_specificity(pred_bin, gt_bin)[0],
        'rec': precision_recall_specificity(pred_bin, gt_bin)[1],
        'spec': precision_recall_specificity(pred_bin, gt_bin)[2],
        'hd95': hausdorff95(pred_bin, gt_bin)
    }

# -----------------------------------------------------------------

def set_seed(seed):
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def main():
    args = create_argparser().parse_args()
    dist_util.setup_dist(args)
    logger.configure(dir=args.out_dir)

    logger.log(f"Data name: {args.data_name}")
    logger.log(f"Data directory: {args.data_dir}")
    logger.log(f"Output directory: {args.out_dir}")
    logger.log(f"Model path: {args.model_path}")

    # Load dataset
    
    if args.data_name == 'ISIC_2018':
        tran_list = [transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor()]
        transform_test = transforms.Compose(tran_list)
        ds = ISICDataset(args, args.data_dir, transform_test, mode='Test')
        args.in_ch = 4
    elif args.data_name == 'ISIC_2017':
        tran_list = [transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor()]
        transform_test = transforms.Compose(tran_list)
        ds = ISICDataset(args, args.data_dir, transform_test, mode='Test')
        args.in_ch = 4
    elif args.data_name == 'ISIC_2016':          
        tran_list = [transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor()]
        transform_test = transforms.Compose(tran_list)
        ds = ISICDataset(args, args.data_dir, transform_test, mode='Test')
        args.in_ch = 4
    elif args.data_name == 'BRATS':
        tran_list = [transforms.Resize((args.image_size, args.image_size))]
        transform_test = transforms.Compose(tran_list)
        ds = BRATSDataset3D(args.data_dir, transform_test)
        args.in_ch = 5
    elif args.data_name == 'CUSTOM':
        tran_list = [transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor()]
        transform_test = transforms.Compose(tran_list)
        ds = CustomDataset(args, args.data_dir, transform_test, mode='Test')
        args.in_ch = 4
    else:
        tran_list = [transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor()]
        transform_test = transforms.Compose(tran_list)
        ds = CustomDataset(args, args.data_dir, transform_test, mode='Test')
        args.in_ch = 4

    logger.log(f"Dataset length: {len(ds)}")

    # Load model
    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )

    try:
        checkpoint = dist_util.load_state_dict(args.model_path, map_location="cpu")
        logger.log(f"Loaded checkpoint from {args.model_path}")
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if k.startswith("module."):
                name = k[7:]
            else:
                name = k
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict, strict=False)
        logger.log("Model weights loaded.")
    except Exception as e:
        logger.log(f"Error loading model: {str(e)}")
        raise

    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    logger.log(f"Using device: {device}")
    model.to(device)
    if args.use_fp16 and device.type == 'cuda':
        model.convert_to_fp16()
    model.eval()

    # Bootstrap inference
    bootstrap_seeds = args.bootstrap_seeds
    num_bootstrap = len(bootstrap_seeds)
    total_images = len(ds)
    logger.log(f"Test set size: {total_images}")
    all_metrics = []  # list of dict per bootstrap

    for seed_idx, seed in enumerate(bootstrap_seeds):
        logger.log(f"--- Bootstrap iteration {seed_idx+1}/{num_bootstrap}, seed={seed} ---")
        set_seed(seed)

        indices = random.choices(range(total_images), k=total_images)
        bootstrap_subset = Subset(ds, indices)
        datal = DataLoader(
            bootstrap_subset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0
        )

        batch_metrics = []  # per-sample metrics

        for batch_idx, (b, m, path) in enumerate(datal):
            c = th.randn_like(b[:, :1, ...])
            img = th.cat((b, c), dim=1).to(device)

            # Ensemble
            enslist = []
            for i in range(args.num_ensemble):
                sample_fn = diffusion.p_sample_loop_known if not args.use_ddim else diffusion.ddim_sample_loop_known
                sample, x_noisy, org, cal, cal_out = sample_fn(
                    model,
                    (args.batch_size, 3, args.image_size, args.image_size),
                    img,
                    step=args.diffusion_steps,
                    clip_denoised=args.clip_denoised,
                    model_kwargs={},
                )
                # cal_out is already in [0,1] and shape (batch,1,H,W)
                co = cal_out.clone().detach()
                # Use cal_out as the probability map; squeeze channel dimension
                enslist.append(co.squeeze(1).cpu())  # shape: (batch, H, W)

            # Staple ensemble
            # Stack over ensemble dimension -> (num_ensemble, batch, H, W)
            stacked = th.stack(enslist, dim=0)  # (num_ensemble, batch, H, W)
            # Average over ensemble
            ensres = stacked.mean(dim=0)         # (batch, H, W)
            gt = m.cpu()  # (batch, 1, H, W)

            for j in range(ensres.shape[0]):
                pred_single = ensres[j:j+1]        # (1, H, W)
                gt_single = gt[j, 0, :, :]         # (H, W)
                metrics = eval_seg_single(pred_single, gt_single, threshold=args.threshold)
                batch_metrics.append(metrics)

        # Aggregate over bootstrap sample
        if batch_metrics:
            avg_metrics = {k: np.mean([m[k] for m in batch_metrics]) for k in batch_metrics[0].keys()}
        else:
            avg_metrics = {}
        all_metrics.append(avg_metrics)
        logger.log(f"Bootstrap {seed_idx+1}: " + ", ".join([f"{k}={v:.4f}" for k, v in avg_metrics.items()]))

    # Compute mean and std across bootstrap runs
    if all_metrics:
        metric_names = all_metrics[0].keys()
        stats = {}
        for name in metric_names:
            values = [m[name] for m in all_metrics]
            mean_val = np.mean(values)
            std_val = np.std(values, ddof=1)
            stats[name] = {'mean': mean_val, 'std': std_val}
            logger.log(f"{name}: Mean={mean_val:.4f} ± {std_val:.4f}")

        output_file = os.path.join(args.out_dir, 'mean_std_metrics.txt')
        with open(output_file, 'w') as f:
            f.write("Metric\tMean\tStd\n")
            for name, stat in stats.items():
                f.write(f"{name}\t{stat['mean']:.6f}\t{stat['std']:.6f}\n")
        logger.log(f"Saved mean/std metrics to {output_file}")

        full_results_file = os.path.join(args.out_dir, 'bootstrap_results.json')
        with open(full_results_file, 'w') as f:
            json.dump(all_metrics, f, indent=2)
        logger.log(f"Saved full bootstrap results to {full_results_file}")
    else:
        logger.log("No metrics computed.")

def create_argparser():
    defaults = dict(
        data_name='CUSTOM',
        data_dir="",
        clip_denoised=True,
        num_samples=1,
        batch_size=1,
        use_ddim=False,
        model_path="",
        num_ensemble=5,
        gpu_dev="0",
        out_dir='./results/',
        multi_gpu=None,
        debug=False,
        version='new',
        threshold=0.5,
        bootstrap_seeds=[42, 123, 456, 789, 2024]
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser

if __name__ == "__main__":
    main()