import os
import torch
import argparse
import numpy as np
import cv2
from torch.utils.data import Dataset

from configs.config_setting import setting_config
from models.SkinMamba import SkinMamba
from utils import set_seed, calculate_dice, calculate_iou, calculate_hd95, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description='Bootstrapped test-set evaluation for SkinMamba on an ISIC dataset')
    parser.add_argument('--dataset', type=str, required=True, choices=['isic16', 'isic17', 'isic18'],
                        help='which ISIC dataset the checkpoint was trained on')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='path to the trained model checkpoint (.pth)')
    parser.add_argument('--test-data', type=str, required=True,
                        help='root of the ISIC test data for this dataset')
    parser.add_argument('--output-dir', type=str, default='results/bootstrap_eval',
                        help='where mean_std_metrics.txt is written (default: results/bootstrap_eval)')
    return parser.parse_args()


# ==============================
# Dataset class (copied from train.py)
# ==============================
class SimpleTestDataset(Dataset):
    """Simple dataset for test images that handles 2D masks properly"""
    def __init__(self, images_dir, masks_dir, transform):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform

        self.image_files = []
        for ext in ['.png', '.jpg', '.jpeg', '.npy', '.bmp', '.tif', '.tiff']:
            self.image_files.extend([f for f in os.listdir(images_dir) if f.lower().endswith(ext)])
        self.image_files = sorted(self.image_files)
        print(f"Found {len(self.image_files)} images in test set")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_basename = os.path.splitext(img_name)[0]
        mask_name = None

        # Order matters: try official suffixes first
        mask_extensions = [
            '_Segmentation.png',   # ISIC 2016
            '_segmentation.png',   # ISIC 2017/2018
            '.png', '.jpg', '.jpeg', '.npy', '.bmp', '.tif', '.tiff',
            '_mask.png', '_mask.jpg', '_groundtruth.png'
        ]
        for ext in mask_extensions:
            potential_mask = img_basename + ext
            if os.path.exists(os.path.join(self.masks_dir, potential_mask)):
                mask_name = potential_mask
                break

        if mask_name is None:
            mask_files = []
            for ext in ['.png', '.jpg', '.jpeg', '.npy', '.bmp', '.tif', '.tiff']:
                mask_files.extend([f for f in os.listdir(self.masks_dir) if f.lower().endswith(ext)])
            mask_files = sorted(mask_files)
            if idx < len(mask_files):
                mask_name = mask_files[idx]
            else:
                raise FileNotFoundError(f"No mask found for image: {img_name}")

        img_path = os.path.join(self.images_dir, img_name)
        mask_path = os.path.join(self.masks_dir, mask_name)

        if img_name.lower().endswith('.npy'):
            image = np.load(img_path)
        else:
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Failed to read image: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if mask_name.lower().endswith('.npy'):
            mask = np.load(mask_path)
        else:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Failed to read mask: {mask_path}")

        if len(mask.shape) == 3:
            if mask.shape[2] == 3:
                mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            else:
                mask = mask[:, :, 0]

        mask = mask.astype(np.float32)
        if mask.max() > 1.0:
            mask = mask / 255.0
        mask = np.clip(mask, 0.0, 1.0)
        mask = np.expand_dims(mask, axis=2)

        if self.transform:
            image, mask = self.transform((image, mask))

        return image, mask, img_name  # filename not used in bootstrap


# ==============================
# Bootstrap evaluation function
# ==============================
def bootstrap_test_evaluation(model, test_dataset, config, logger, num_runs=5, seeds=None):
    """
    Evaluate model on bootstrapped samples of the test dataset.
    """
    if seeds is None:
        seeds = [42, 123, 456, 789, 2024]
    if len(seeds) < num_runs:
        seeds = seeds + [i for i in range(1000, 1000 + num_runs - len(seeds))]
    seeds = seeds[:num_runs]

    all_metrics = []

    for run_idx, seed in enumerate(seeds):
        set_seed(seed)
        n_samples = len(test_dataset)
        indices = np.random.choice(n_samples, size=n_samples, replace=True)

        dice_scores, iou_scores, hd95_scores = [], [], []
        TP_total, FP_total, FN_total, TN_total = 0, 0, 0, 0

        model.eval()
        with torch.no_grad():
            for idx in indices:
                img, msk, _ = test_dataset[idx]
                # add batch dimension
                img = img.unsqueeze(0).cuda(non_blocking=True).float()
                msk = msk.unsqueeze(0).cuda(non_blocking=True).float()

                out = model(img)
                if isinstance(out, tuple):
                    out = out[0]

                msk_np = msk.squeeze(1).cpu().numpy()
                out_np = out.squeeze(1).cpu().numpy()

                for j in range(out_np.shape[0]):
                    dice = calculate_dice(out_np[j], msk_np[j])
                    iou = calculate_iou(out_np[j], msk_np[j])
                    hd95 = calculate_hd95(out_np[j], msk_np[j])
                    dice_scores.append(dice)
                    iou_scores.append(iou)
                    hd95_scores.append(hd95)

                    pred_bin = (out_np[j] >= config.threshold).astype(np.uint8)
                    gt_bin = (msk_np[j] >= 0.5).astype(np.uint8)
                    pred_flat = pred_bin.ravel()
                    gt_flat = gt_bin.ravel()
                    TP = np.sum((pred_flat == 1) & (gt_flat == 1))
                    FP = np.sum((pred_flat == 1) & (gt_flat == 0))
                    FN = np.sum((pred_flat == 0) & (gt_flat == 1))
                    TN = np.sum((pred_flat == 0) & (gt_flat == 0))
                    TP_total += TP
                    FP_total += FP
                    FN_total += FN
                    TN_total += TN

        eps = 1e-8
        overall_dice = 2 * TP_total / (2 * TP_total + FP_total + FN_total + eps)
        overall_iou = TP_total / (TP_total + FP_total + FN_total + eps)
        overall_acc = (TN_total + TP_total) / (TP_total + FP_total + FN_total + TN_total + eps)
        overall_sens = TP_total / (TP_total + FN_total + eps)
        overall_spec = TN_total / (TN_total + FP_total + eps)
        overall_prec = TP_total / (TP_total + FP_total + eps)
        overall_rec = overall_sens

        mean_dice = np.mean(dice_scores)
        mean_iou = np.mean(iou_scores)
        mean_hd95 = np.mean(hd95_scores)

        run_metrics = {
            'dice': overall_dice,
            'iou': overall_iou,
            'accuracy': overall_acc,
            'sensitivity': overall_sens,
            'specificity': overall_spec,
            'precision': overall_prec,
            'recall': overall_rec,
            'mean_dice': mean_dice,
            'mean_iou': mean_iou,
            'mean_hd95': mean_hd95,
        }
        all_metrics.append(run_metrics)

        log_info = f'Bootstrap run {run_idx+1} (seed {seed}): '
        log_info += f'Dice: {overall_dice:.4f}, IoU: {overall_iou:.4f}, Acc: {overall_acc:.4f}, '
        log_info += f'Sens: {overall_sens:.4f}, Spec: {overall_spec:.4f}, Prec: {overall_prec:.4f}, '
        log_info += f'Rec: {overall_rec:.4f}, mDice: {mean_dice:.4f}, mIoU: {mean_iou:.4f}, mHD95: {mean_hd95:.4f}'
        print(log_info)
        logger.info(log_info)

    # Compute mean and sample standard deviation
    metric_names = ['dice', 'iou', 'accuracy', 'sensitivity', 'specificity',
                    'precision', 'recall', 'mean_dice', 'mean_iou', 'mean_hd95']
    means = {}
    stds = {}
    for name in metric_names:
        values = [m[name] for m in all_metrics]
        means[name] = np.mean(values)
        stds[name] = np.std(values, ddof=1)

    # Save results
    save_dir = config.work_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    filepath = os.path.join(save_dir, 'mean_std_metrics.txt')
    with open(filepath, 'w') as f:
        f.write("Bootstrap Evaluation Results (Mean ± Std over {} runs)\n".format(num_runs))
        f.write("="*60 + "\n")
        for name in metric_names:
            f.write(f"{name}: {means[name]:.4f} ± {stds[name]:.4f}\n")
        f.write("="*60 + "\n")
        f.write("\nPer-run metrics:\n")
        for i, run_metrics in enumerate(all_metrics):
            f.write(f"Run {i+1}: ")
            for name in metric_names:
                f.write(f"{name}: {run_metrics[name]:.4f} ")
            f.write("\n")
    print(f"✅ Mean and std metrics saved to {filepath}")
    logger.info(f"Mean and std metrics saved to {filepath}")

    return means, stds


# ==============================
# Main
# ==============================
def main():
    args = parse_args()

    config = setting_config
    config.set_dataset(args.dataset)
    config.test_data_path = args.test_data
    config.work_dir = args.output_dir

    # Setup logger
    log_dir = os.path.join(config.work_dir, 'log')
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    logger = get_logger('test_bootstrap', log_dir)

    # Device
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    print('#----------Loading model----------#')
    if config.network == 'SkinMamba':
        model = SkinMamba()
    else:
        raise Exception('network not supported!')
    model = model.to(device)

    # Load checkpoint with strict=False to ignore extra profiling keys
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    print(f'Loading checkpoint: {args.checkpoint}')
    state_dict = torch.load(args.checkpoint, map_location='cpu')
    
    # If it's a full checkpoint dict, extract model state; otherwise use as is
    if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
        model_state = state_dict['model_state_dict']
    else:
        model_state = state_dict

    # Load with strict=False to ignore extra keys (e.g., total_ops, total_params)
    missing_keys, unexpected_keys = model.load_state_dict(model_state, strict=False)
    if unexpected_keys:
        print(f"⚠️ Ignored unexpected keys: {unexpected_keys[:5]} ... (total {len(unexpected_keys)})")
    if missing_keys:
        print(f"⚠️ Missing keys: {missing_keys}")
    print('✅ Model loaded.')

    # Prepare test dataset – use official folder names based on dataset
    dataset_name = config.datasets
    if dataset_name == 'isic16':
        test_images_path = os.path.join(args.test_data, 'ISBI2016_ISIC_Part1_Test_Data')
        test_masks_path = os.path.join(args.test_data, 'ISBI2016_ISIC_Part1_Test_GroundTruth')
    elif dataset_name == 'isic17':
        test_images_path = os.path.join(args.test_data, 'ISIC-2017_Test_v2_Data')
        test_masks_path = os.path.join(args.test_data, 'ISIC-2017_Test_v2_Part1_GroundTruth')
    elif dataset_name == 'isic18':
        test_images_path = os.path.join(args.test_data, 'ISIC-2018_Test_v2_Data')
        test_masks_path = os.path.join(args.test_data, 'ISIC-2018_Test_v2_Part1_GroundTruth')
    else:
        test_images_path = os.path.join(args.test_data, 'images')
        test_masks_path = os.path.join(args.test_data, 'masks')

    if not (os.path.exists(test_images_path) and os.path.exists(test_masks_path)):
        raise FileNotFoundError(f"Test data not found at {args.test_data}. "
                                f"Expected folders: {test_images_path} and {test_masks_path}")

    test_dataset = SimpleTestDataset(test_images_path, test_masks_path, config.test_transformer)
    print(f"Test set size: {len(test_dataset)}")

    # Run bootstrap
    print('#----------Running bootstrap evaluation (5 runs)----------#')
    bootstrap_test_evaluation(
        model,
        test_dataset,
        config,
        logger,
        num_runs=5,
        seeds=[42, 123, 456, 789, 2024]
    )

    print('#----------Bootstrap evaluation complete----------#')


if __name__ == '__main__':
    main()
