import argparse
import logging
import os
import random
import sys
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from networks.vit_seg_modeling import VisionTransformer as ViT_seg
from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg

# -------------------------------
# Additional imports for bootstrap
# -------------------------------
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument('--volume_path', type=str,
                    default='/mnt/c/Users/Utilisateur/Desktop/ISIC2016', help='root dir for validation volume data')
parser.add_argument('--dataset', type=str,
                    default='ISIC2016', help='experiment_name')
parser.add_argument('--num_classes', type=int,
                    default=2, help='output channel of network')
parser.add_argument('--max_iterations', type=int,default=20000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int, default=100, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=8,
                    help='batch_size per gpu')
parser.add_argument('--img_size', type=int, default=224, help='input patch size of network input')
parser.add_argument('--is_savenii', action="store_true", help='whether to save results during inference')
parser.add_argument('--n_skip', type=int, default=3, help='using number of skip-connect, default is num')
parser.add_argument('--vit_name', type=str, default='R50-ViT-B_16', help='select one vit model')
parser.add_argument('--test_save_dir', type=str, default='../predictions', help='saving prediction as nii!')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01, help='segmentation network learning rate')
parser.add_argument('--seed', type=int, default=42, help='random seed')
parser.add_argument('--vit_patches_size', type=int, default=16, help='vit_patches_size, default is 16')

# -------------------------------
# New arguments for bootstrap inference
# -------------------------------
parser.add_argument('--bootstrap_iters', type=int, default=5,
                    help='number of bootstrap iterations (inference runs with different seeds)')
parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456, 789, 2024],
                    help='list of seeds to use for bootstrap runs (must match bootstrap_iters)')
parser.add_argument('--output_metrics_file', type=str, default='mean_std_metrics.txt',
                    help='file to save mean and std of metrics across bootstrap runs')
parser.add_argument('--skip_training', action='store_true',
                    help='if set, do not run training (assume model already exists)')

args = parser.parse_args()


# ----------------------------------------------------------------------
# Metric calculation functions (unchanged)
# ----------------------------------------------------------------------
def calculate_dice(pred, target):
    smooth = 1e-5
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    intersection = (pred_flat * target_flat).sum()
    dice = (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    return dice

def calculate_iou(pred, target):
    smooth = 1e-5
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou

def calculate_precision(pred, target):
    smooth = 1e-5
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    true_positive = (pred_flat * target_flat).sum()
    false_positive = (pred_flat * (1 - target_flat)).sum()
    precision = (true_positive + smooth) / (true_positive + false_positive + smooth)
    return precision

def calculate_recall(pred, target):
    smooth = 1e-5
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    true_positive = (pred_flat * target_flat).sum()
    false_negative = ((1 - pred_flat) * target_flat).sum()
    recall = (true_positive + smooth) / (true_positive + false_negative + smooth)
    return recall

def calculate_specificity(pred, target):
    smooth = 1e-5
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    true_negative = ((1 - pred_flat) * (1 - target_flat)).sum()
    false_positive = (pred_flat * (1 - target_flat)).sum()
    specificity = (true_negative + smooth) / (true_negative + false_positive + smooth)
    return specificity

def calculate_accuracy(pred, target):
    smooth = 1e-5
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    correct = (pred_flat == target_flat).sum()
    total = pred_flat.numel()
    accuracy = (correct + smooth) / (total + smooth)
    return accuracy

def calculate_hd95(pred, target):
    try:
        from medpy.metric.binary import hd95
        pred_np = pred.cpu().numpy().astype(bool)
        target_np = target.cpu().numpy().astype(bool)
        if np.sum(pred_np) == 0 or np.sum(target_np) == 0:
            return 0.0
        return hd95(pred_np, target_np)
    except ImportError:
        return 0.0


# ----------------------------------------------------------------------
# Bootstrapped inference function (with progress bar)
# ----------------------------------------------------------------------
def bootstrap_inference(args, model, test_save_path=None):
    """
    Perform bootstrap inference: for each seed, create a bootstrap sample of the test set,
    run inference, collect metrics, then compute mean and std across runs.
    """
    if args.dataset == 'ISIC2016':
        from datasets.dataset_isic2016 import ISIC2016_dataset as ISICDataset, ValGenerator
    elif args.dataset == 'ISIC2017':
        from datasets.dataset_isic2017 import ISIC2017_dataset as ISICDataset, ValGenerator
    elif args.dataset == 'ISIC2018':
        from datasets.dataset_isic2018 import ISIC2018_dataset as ISICDataset, ValGenerator
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    # Ensure number of seeds matches bootstrap_iters
    if len(args.seeds) != args.bootstrap_iters:
        print(f"Warning: number of seeds ({len(args.seeds)}) does not match bootstrap_iters ({args.bootstrap_iters}). Using first {args.bootstrap_iters} seeds.")
        args.seeds = args.seeds[:args.bootstrap_iters]

    # Create base test dataset (without transformation) to get all items
    base_dataset = ISICDataset(base_dir=args.volume_path, split="test",
                               transform=ValGenerator(output_size=[args.img_size, args.img_size]))
    test_indices = list(range(len(base_dataset)))
    N = len(test_indices)

    # We will store metrics for each bootstrap run
    all_metrics = defaultdict(list)  # metric_name -> list of values across runs

    # For each bootstrap run
    for run_idx, seed in enumerate(args.seeds):
        print(f"\n--- Bootstrap run {run_idx+1}/{args.bootstrap_iters} (seed={seed}) ---")
        # Set seed for reproducibility of bootstrap sampling
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        # Create bootstrap sample indices (with replacement)
        bootstrap_indices = np.random.choice(test_indices, size=N, replace=True).tolist()

        # Create a subset of the dataset using these indices
        bootstrap_dataset = Subset(base_dataset, bootstrap_indices)

        # DataLoader for this bootstrap sample
        testloader = DataLoader(bootstrap_dataset, batch_size=8, shuffle=False, num_workers=4)

        model.eval()
        # Metrics for this run
        run_metrics = {
            'dice': [], 'iou': [], 'hd95': [], 'accuracy': [],
            'precision': [], 'recall': [], 'specificity': []
        }

        # Wrap the testloader with tqdm to show progress
        with torch.no_grad():
            for sampled_batch in tqdm(testloader, desc=f"Run {run_idx+1}", unit="img"):
                image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
                image, label = image.cuda(), label.cuda()

                outputs = model(image)
                preds = torch.argmax(torch.softmax(outputs, dim=1), dim=1)

                # Calculate all metrics
                dice_score = calculate_dice(preds, label)
                iou_score = calculate_iou(preds, label)
                hd95_score = calculate_hd95(preds, label)
                accuracy_score = calculate_accuracy(preds, label)
                precision_score = calculate_precision(preds, label)
                recall_score = calculate_recall(preds, label)
                specificity_score = calculate_specificity(preds, label)

                run_metrics['dice'].append(dice_score.item())
                run_metrics['iou'].append(iou_score.item())
                run_metrics['hd95'].append(hd95_score)
                run_metrics['accuracy'].append(accuracy_score.item())
                run_metrics['precision'].append(precision_score.item())
                run_metrics['recall'].append(recall_score.item())
                run_metrics['specificity'].append(specificity_score.item())

        # Compute averages for this run
        avg_run = {k: np.mean(v) for k, v in run_metrics.items()}
        print(f"Run {run_idx+1} averages: Dice={avg_run['dice']:.4f}, IoU={avg_run['iou']:.4f}, HD95={avg_run['hd95']:.4f}")

        # Store run averages
        for k, v in avg_run.items():
            all_metrics[k].append(v)

    # Now compute overall mean and std across bootstrap runs
    final_stats = {}
    for k, values in all_metrics.items():
        mean_val = np.mean(values)
        std_val = np.std(values, ddof=1)  # sample std
        final_stats[k] = {'mean': mean_val, 'std': std_val}

    # Log final results
    logging.info('\n=== FINAL BOOTSTRAP METRICS (Mean ± Std) across {} runs ==='.format(args.bootstrap_iters))
    for k, stats in final_stats.items():
        logging.info('{}: {:.4f} ± {:.4f}'.format(k.capitalize(), stats['mean'], stats['std']))
        print('{}: {:.4f} ± {:.4f}'.format(k.capitalize(), stats['mean'], stats['std']))

    # Save to file
    with open(args.output_metrics_file, 'w') as f:
        f.write("Metric\tMean\tStd\n")
        for k, stats in final_stats.items():
            f.write(f"{k}\t{stats['mean']:.6f}\t{stats['std']:.6f}\n")
    print(f"\nMean/Std metrics saved to {args.output_metrics_file}")

    return final_stats


# ----------------------------------------------------------------------
# Main execution
# ----------------------------------------------------------------------
if __name__ == "__main__":

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset_name = args.dataset
    args.num_classes = 2  # Binary segmentation for ISIC2018
    args.is_pretrain = True

    print(f"Using volume_path: {args.volume_path}")

    # name the same snapshot defined in train script!
    args.exp = 'TU_' + dataset_name + str(args.img_size)
    snapshot_path = "../model/{}/{}".format(args.exp, 'TU')
    snapshot_path = snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path
    snapshot_path += '_' + args.vit_name
    snapshot_path = snapshot_path + '_skip' + str(args.n_skip)
    snapshot_path = snapshot_path + '_vitpatch' + str(args.vit_patches_size) if args.vit_patches_size!=16 else snapshot_path
    snapshot_path = snapshot_path + '_epo' + str(args.max_epochs) if args.max_epochs != 30 else snapshot_path
    snapshot_path = snapshot_path+'_bs'+str(args.batch_size)
    snapshot_path = snapshot_path + '_lr' + str(args.base_lr) if args.base_lr != 0.01 else snapshot_path
    snapshot_path = snapshot_path + '_'+str(args.img_size)
    snapshot_path = snapshot_path + '_s'+str(args.seed) if args.seed!=1234 else snapshot_path

    config_vit = CONFIGS_ViT_seg[args.vit_name]
    config_vit.n_classes = args.num_classes
    config_vit.n_skip = args.n_skip
    config_vit.patches.size = (args.vit_patches_size, args.vit_patches_size)
    if args.vit_name.find('R50') !=-1:
        config_vit.patches.grid = (int(args.img_size/args.vit_patches_size), int(args.img_size/args.vit_patches_size))
    net = ViT_seg(config_vit, img_size=args.img_size, num_classes=config_vit.n_classes).cuda()

    snapshot = os.path.join(snapshot_path, 'best_model.pth')
    if not os.path.exists(snapshot): 
        snapshot = os.path.join(snapshot_path, 'epoch_' + str(args.max_epochs-1) + '.pth')
    
    if os.path.exists(snapshot):
        # Fix the weights_only warning
        net.load_state_dict(torch.load(snapshot, map_location='cuda', weights_only=False))
        print(f"Loaded model from: {snapshot}")
    else:
        print(f"Model not found at: {snapshot}")
        print("Available files in directory:")
        if os.path.exists(snapshot_path):
            for f in os.listdir(snapshot_path):
                print(f"  {f}")
        sys.exit(1)
        
    snapshot_name = snapshot_path.split('/')[-1]

    log_folder = './test_log/test_log_' + args.exp
    os.makedirs(log_folder, exist_ok=True)
    logging.basicConfig(filename=log_folder + '/'+snapshot_name+".txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info(snapshot_name)

    if args.is_savenii:
        args.test_save_dir = '../predictions'
        test_save_path = os.path.join(args.test_save_dir, args.exp, snapshot_name)
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None

    # ----------------------------------------------------------------
    # Run bootstrap inference
    # ----------------------------------------------------------------
    bootstrap_inference(args, net, test_save_path)