import torch
from torch.utils.data import DataLoader, Dataset
from mydatasets.dataset import NPY_datasets
from tensorboardX import SummaryWriter
from engine import *
import os
import sys
import gc
import argparse
import traceback
import cv2
import numpy as np
from datetime import datetime
from tqdm import tqdm
from sklearn.metrics import confusion_matrix

from utils import *
from configs.config_setting import setting_config
from models.SkinMamba import SkinMamba
import warnings
warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description='Train SkinMamba on an ISIC dataset')
    parser.add_argument('--dataset', type=str, required=True, choices=['isic16', 'isic17', 'isic18'],
                        help='which ISIC dataset to train on')
    return parser.parse_args()


class EarlyStopping:
    def __init__(self, patience=10, delta=0):
        """
        Args:
            patience (int): number of epochs to wait for improvement before stopping.
            delta (float): minimum change in validation loss to count as an improvement.
        """
        self.patience = patience
        self.delta = delta
        self.best_loss = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.delta:
            self.counter += 1
            log_info = f'Early stopping counter {self.counter}'
            print(log_info)
            logger.info(log_info)
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


class SimpleTestDataset(Dataset):
    """Simple dataset for test images that handles 2D masks properly"""
    def __init__(self, images_dir, masks_dir, transform):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        
        # Get all image files
        self.image_files = []
        for ext in ['.png', '.jpg', '.jpeg', '.npy', '.bmp', '.tif', '.tiff']:
            self.image_files.extend([f for f in os.listdir(images_dir) if f.lower().endswith(ext)])
        
        self.image_files = sorted(self.image_files)
        print(f"Found {len(self.image_files)} images in test set")
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        
        # Try to find corresponding mask file (with different extensions)
        img_basename = os.path.splitext(img_name)[0]
        mask_name = None
        
        # Check for mask with same name but possibly different extension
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
            # Try to find any mask file (by index)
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
        
        # Read image
        if img_name.lower().endswith('.npy'):
            image = np.load(img_path)
        else:
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Failed to read image: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Read mask
        if mask_name.lower().endswith('.npy'):
            mask = np.load(mask_path)
        else:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Failed to read mask: {mask_path}")
        
        # Ensure mask is 2D and properly normalized to [0, 1]
        if len(mask.shape) == 3:
            # Convert to grayscale if it's color
            if mask.shape[2] == 3:
                mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            else:
                mask = mask[:, :, 0]
        
        # Convert to float32 and normalize to [0, 1]
        mask = mask.astype(np.float32)
        
        # Check if mask needs normalization (values > 1)
        if mask.max() > 1.0:
            mask = mask / 255.0
        
        # Ensure mask is exactly in [0, 1] range (clip any values outside)
        mask = np.clip(mask, 0.0, 1.0)
        
        # Add channel dimension for transform
        mask = np.expand_dims(mask, axis=2)  # (H, W) -> (H, W, 1)
        
        # Apply transform
        if self.transform:
            image, mask = self.transform((image, mask))
        
        # Get filename without extension
        filename = os.path.splitext(img_name)[0]
        
        return image, mask, filename


def test_without_loss(test_loader, model, logger, config, dataset_name='test'):
    """
    Test function without loss computation to avoid CUDA errors
    """
    model.eval()
    preds, gts = [], []
    dice_scores, iou_scores, hd95_scores = [], [], []

    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            img, msk, name = data
            img = img.cuda(non_blocking=True).float()
            msk = msk.cuda(non_blocking=True).float()

            out = model(img)

            if isinstance(out, tuple):
                out = out[0]

            msk_np = msk.squeeze(1).cpu().numpy()
            out_np = out.squeeze(1).cpu().numpy()

            preds.append(out_np)
            gts.append(msk_np)

            # Calculate per-sample metrics
            for j in range(out_np.shape[0]):
                dice_scores.append(calculate_dice(out_np[j], msk_np[j]))
                iou_scores.append(calculate_iou(out_np[j], msk_np[j]))
                hd95_scores.append(calculate_hd95(out_np[j], msk_np[j]))

            # Save images for visualization
            if i % config.save_interval == 0 or i == 0 or i == len(test_loader) - 1:
                save_imgs(
                    img,
                    msk_np,
                    out_np,
                    name[0] if isinstance(name, (list, tuple)) else name,
                    config.work_dir + 'outputs/',
                    config.datasets,
                    config.threshold,
                    test_data_name=dataset_name
                )

    # Flatten for global metrics
    preds_all = np.concatenate(preds).reshape(-1)
    gts_all = np.concatenate(gts).reshape(-1)

    y_pre = (preds_all >= config.threshold).astype(np.uint8)
    y_true = (gts_all >= 0.5).astype(np.uint8)

    confusion = confusion_matrix(y_true, y_pre)
    TN, FP, FN, TP = confusion.ravel()

    metrics = {
        'dice': 2 * TP / (2 * TP + FP + FN + 1e-8),
        'iou': TP / (TP + FP + FN + 1e-8),
        'accuracy': (TN + TP) / np.sum(confusion),
        'sensitivity': TP / (TP + FN + 1e-8),
        'specificity': TN / (TN + FP + 1e-8),
        'mean_dice': np.mean(dice_scores),
        'mean_iou': np.mean(iou_scores),
        'mean_hd95': np.mean(hd95_scores),
        'confusion_matrix': confusion
    }

    # Log metrics
    log_info = f'[{dataset_name.upper()}] RESULTS: '
    log_info += f'Dice: {metrics["dice"]:.4f}, '
    log_info += f'IoU: {metrics["iou"]:.4f}, '
    log_info += f'Accuracy: {metrics["accuracy"]:.4f}, '
    log_info += f'Sensitivity: {metrics["sensitivity"]:.4f}, '
    log_info += f'Specificity: {metrics["specificity"]:.4f}, '
    log_info += f'Mean Dice: {metrics["mean_dice"]:.4f}, '
    log_info += f'Mean IoU: {metrics["mean_iou"]:.4f}, '
    log_info += f'Mean HD95: {metrics["mean_hd95"]:.4f}'
    
    print(log_info)
    logger.info(log_info)

    return metrics


def bootstrap_test_evaluation(model, test_dataset, config, logger, num_runs=5, seeds=None):
    """
    Evaluate model on bootstrapped samples of the test dataset.
    Runs num_runs times with different seeds, each time sampling with replacement.
    Computes mean and standard deviation of metrics across runs.
    """
    if seeds is None:
        seeds = [42, 123, 456, 789, 2024]
    if len(seeds) < num_runs:
        # pad with extra seeds if needed
        seeds = seeds + [i for i in range(1000, 1000 + num_runs - len(seeds))]
    seeds = seeds[:num_runs]

    all_metrics = []  # list of dict per run

    for run_idx, seed in enumerate(seeds):
        # Set seed for reproducibility
        set_seed(seed)
        # Bootstrap indices: sample with replacement
        n_samples = len(test_dataset)
        indices = np.random.choice(n_samples, size=n_samples, replace=True)

        # Accumulators for metrics
        dice_scores, iou_scores, hd95_scores = [], [], []
        TP_total, FP_total, FN_total, TN_total = 0, 0, 0, 0

        model.eval()
        with torch.no_grad():
            for idx in indices:
                img, msk, _ = test_dataset[idx]
                # Add batch dimension because model expects 4D tensor
                img = img.unsqueeze(0).cuda(non_blocking=True).float()
                msk = msk.unsqueeze(0).cuda(non_blocking=True).float()

                out = model(img)
                if isinstance(out, tuple):
                    out = out[0]

                msk_np = msk.squeeze(1).cpu().numpy()
                out_np = out.squeeze(1).cpu().numpy()

                # Per-sample metrics (batch size is 1 in this setup)
                for j in range(out_np.shape[0]):
                    dice = calculate_dice(out_np[j], msk_np[j])
                    iou = calculate_iou(out_np[j], msk_np[j])
                    hd95 = calculate_hd95(out_np[j], msk_np[j])
                    dice_scores.append(dice)
                    iou_scores.append(iou)
                    hd95_scores.append(hd95)

                    # Global confusion matrix accumulators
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
        overall_rec = overall_sens  # same as sensitivity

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

    # Compute mean and sample standard deviation across runs
    metric_names = ['dice', 'iou', 'accuracy', 'sensitivity', 'specificity',
                    'precision', 'recall', 'mean_dice', 'mean_iou', 'mean_hd95']
    means = {}
    stds = {}
    for name in metric_names:
        values = [m[name] for m in all_metrics]
        means[name] = np.mean(values)
        stds[name] = np.std(values, ddof=1)  # sample standard deviation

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
    global writer
    writer = SummaryWriter(config.work_dir + 'summary')

    log_config_info(config, logger)

    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(config.seed)
    
    # Clear GPU memory at start
    torch.cuda.empty_cache()
    gc.collect()

    print('#----------Preparing dataset----------#')
    train_dataset = NPY_datasets(config.data_path, config, train=True)
    train_loader = DataLoader(train_dataset,
                                batch_size=config.batch_size,
                                shuffle=True,
                                pin_memory=True,
                                num_workers=config.num_workers)
    val_dataset = NPY_datasets(config.data_path, config, train=False)
    val_loader = DataLoader(val_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True,
                                num_workers=config.num_workers,
                                drop_last=True)

    # Test dataset loading
    print('#----------Preparing test dataset----------#')
    print(f"Test data path: {config.test_data_path}")
    
    test_available = False
    test_loader = None
    
    # Check if test data path exists and has the right structure
    if os.path.exists(config.test_data_path):
        # Determine test folder names based on dataset
        if config.datasets == 'isic16':
            test_images_path = os.path.join(config.test_data_path, 'ISBI2016_ISIC_Part1_Test_Data')
            test_masks_path = os.path.join(config.test_data_path, 'ISBI2016_ISIC_Part1_Test_GroundTruth')
        elif config.datasets == 'isic17':
            test_images_path = os.path.join(config.test_data_path, 'ISIC-2017_Test_v2_Data')
            test_masks_path = os.path.join(config.test_data_path, 'ISIC-2017_Test_v2_Part1_GroundTruth')
        elif config.datasets == 'isic18':
            test_images_path = os.path.join(config.test_data_path, 'ISIC-2018_Test_v2_Data')
            test_masks_path = os.path.join(config.test_data_path, 'ISIC-2018_Test_v2_Part1_GroundTruth')
        else:
            # fallback to 'images' and 'masks' subfolders
            test_images_path = os.path.join(config.test_data_path, 'images')
            test_masks_path = os.path.join(config.test_data_path, 'masks')
        
        if os.path.exists(test_images_path) and os.path.exists(test_masks_path):
            print(f"✅ Test images path exists: {test_images_path}")
            print(f"✅ Test masks path exists: {test_masks_path}")
            
            # Create simple test dataset
            try:
                print(f"Creating simple test dataset...")
                simple_test_dataset = SimpleTestDataset(
                    test_images_path, 
                    test_masks_path, 
                    config.test_transformer
                )
                test_loader = DataLoader(simple_test_dataset,
                                         batch_size=1,
                                         shuffle=False,
                                         pin_memory=False,
                                         num_workers=0,
                                         drop_last=False)
                test_available = True
                print(f"✅ Created simple test dataset with {len(simple_test_dataset)} samples")
                
            except Exception as e:
                print(f"❌ Failed to create simple test dataset: {e}")
                traceback.print_exc()
                test_available = False
        else:
            print(f"❌ Test data directory structure incorrect.")
            if config.datasets == 'isic17':
                print(f"   Expected: {config.test_data_path}/ISIC-2017_Test_v2_Data/ and ...Test_v2_Part1_GroundTruth/")
            elif config.datasets == 'isic16':
                print(f"   Expected: {config.test_data_path}/ISBI2016_ISIC_Part1_Test_Data/ and ...Test_GroundTruth/")
            elif config.datasets == 'isic18':
                print(f"   Expected: {config.test_data_path}/ISIC-2018_Test_v2_Data/ and ...Test_v2_Part1_GroundTruth/")
            else:
                print(f"   Expected: {config.test_data_path}/images/ and {config.test_data_path}/masks/")
    else:
        print(f"❌ Test data path does not exist: {config.test_data_path}")

    print('#----------Prepareing Model----------#')
    if config.network == 'SkinMamba':
        model = SkinMamba()
    else:
        raise Exception('network is not right!')
    
    model = model.cuda()
    
    # Add mixed precision training for memory efficiency
    scaler = torch.cuda.amp.GradScaler(enabled=config.amp)

    # Calculate model complexity
    cal_params_flops_macs(model, config.input_size_h, logger)

    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)

    print('#----------Set other params----------#')
    min_loss = 999
    start_epoch = 1
    min_epoch = 1

    early_stopping = EarlyStopping(patience=config.patience, delta=config.delta)

    # Add test-only mode
    if config.only_test_and_save_figs:
        print('\n' + '='*60)
        print('TEST ONLY MODE')
        print('='*60)
        print(f'Loading checkpoint from: {config.best_ckpt_path}')
        
        # Check if checkpoint exists
        if not os.path.exists(config.best_ckpt_path):
            print(f"❌ Checkpoint not found: {config.best_ckpt_path}")
            logger.error(f"Checkpoint not found: {config.best_ckpt_path}")
            
            # Try to find any checkpoint
            checkpoint_dir = os.path.dirname(config.best_ckpt_path)
            if os.path.exists(checkpoint_dir):
                print(f"Looking for checkpoints in: {checkpoint_dir}")
                checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
                if checkpoints:
                    print(f"Found checkpoints: {checkpoints}")
                    config.best_ckpt_path = os.path.join(checkpoint_dir, sorted(checkpoints)[-1])
                    print(f"Using checkpoint: {config.best_ckpt_path}")
                else:
                    print("No checkpoints found. Exiting.")
                    return
        
        try:
            checkpoint = torch.load(config.best_ckpt_path, map_location=torch.device('cpu'))
            
            # Handle both checkpoint formats
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print('✅ Loaded model state dict from checkpoint')
            else:
                # Try to load as state dict
                try:
                    model.load_state_dict(checkpoint)
                    print('✅ Loaded model state dict directly')
                except Exception as e:
                    print(f"❌ Failed to load checkpoint: {e}")
                    logger.error(f"Failed to load checkpoint: {e}")
                    return
        except Exception as e:
            print(f"❌ Error loading checkpoint: {e}")
            traceback.print_exc()
            return
        
        # Set output directory
        config.work_dir = config.img_save_path
        if not os.path.exists(config.work_dir):
            os.makedirs(config.work_dir)
        if not os.path.exists(config.work_dir + 'outputs/'):
            os.makedirs(config.work_dir + 'outputs/')
        
        print('\n' + '='*60)
        
        # Determine which loader to use
        if test_available and test_loader is not None:
            print('TESTING ON TEST SPLIT')
            print('='*60)
            print(f"Test split size: {len(test_loader.dataset)} samples")
            logger.info(f"Testing on TEST split with {len(test_loader.dataset)} samples")
            
            # Test one batch first to ensure everything works
            print("Testing one batch first...")
            try:
                test_iter = iter(test_loader)
                test_batch = next(test_iter)
                print(f"✅ Batch test successful. Batch contains {len(test_batch)} elements")
            except Exception as e:
                print(f"❌ Batch test failed: {e}")
                traceback.print_exc()
                return
            
            # Use test function without loss computation
            test_metrics = test_without_loss(
                test_loader,
                model,
                logger,
                config,
                dataset_name='test'
            )
            
            # Print test metrics
            print(f"\n{'='*60}")
            print("TEST SET RESULTS:")
            print(f"{'='*60}")
            print(f"Dice: {test_metrics['dice']:.4f}")
            print(f"IoU: {test_metrics['iou']:.4f}")
            print(f"Accuracy: {test_metrics['accuracy']:.4f}")
            print(f"Sensitivity: {test_metrics['sensitivity']:.4f}")
            print(f"Specificity: {test_metrics['specificity']:.4f}")
            print(f"Mean Dice: {test_metrics['mean_dice']:.4f}")
            print(f"Mean IoU: {test_metrics['mean_iou']:.4f}")
            print(f"Mean HD95: {test_metrics['mean_hd95']:.4f}")
            print(f"{'='*60}")
            
            # Save test results to file
            test_results_file = os.path.join(config.work_dir, 'test_results.txt')
            with open(test_results_file, 'w') as f:
                f.write(f"Test Results\n")
                f.write(f"{'='*60}\n")
                f.write(f"Model: {config.network}\n")
                f.write(f"Dataset: {config.datasets}\n")
                f.write(f"Checkpoint: {config.best_ckpt_path}\n")
                f.write(f"Test samples: {len(test_loader.dataset)}\n")
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"{'='*60}\n")
                f.write(f"Dice: {test_metrics['dice']:.4f}\n")
                f.write(f"IoU: {test_metrics['iou']:.4f}\n")
                f.write(f"Accuracy: {test_metrics['accuracy']:.4f}\n")
                f.write(f"Sensitivity: {test_metrics['sensitivity']:.4f}\n")
                f.write(f"Specificity: {test_metrics['specificity']:.4f}\n")
                f.write(f"Mean Dice: {test_metrics['mean_dice']:.4f}\n")
                f.write(f"Mean IoU: {test_metrics['mean_iou']:.4f}\n")
                f.write(f"Mean HD95: {test_metrics['mean_hd95']:.4f}\n")
                f.write(f"{'='*60}\n")
            
            print(f"\n✅ Test results saved to {test_results_file}")
            print(f"✅ Images saved to {config.work_dir}outputs/")
            
        else:
            print('TESTING ON VALIDATION SPLIT (TEST SPLIT NOT AVAILABLE)')
            print('='*60)
            print(f"Validation split size: {len(val_loader.dataset)} samples")
            logger.warning("Test dataset not available, using validation split for testing")
            
            # Use test function without loss computation
            val_metrics = test_without_loss(
                val_loader,
                model,
                logger,
                config,
                dataset_name='validation'
            )
            
            # Print validation metrics
            print(f"\n{'='*60}")
            print("VALIDATION SET RESULTS (USED AS TEST):")
            print(f"{'='*60}")
            print(f"Dice: {val_metrics['dice']:.4f}")
            print(f"IoU: {val_metrics['iou']:.4f}")
            print(f"Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"Sensitivity: {val_metrics['sensitivity']:.4f}")
            print(f"Specificity: {val_metrics['specificity']:.4f}")
            print(f"Mean Dice: {val_metrics['mean_dice']:.4f}")
            print(f"Mean IoU: {val_metrics['mean_iou']:.4f}")
            print(f"Mean HD95: {val_metrics['mean_hd95']:.4f}")
            print(f"{'='*60}")
            
            # Save validation results to file
            val_results_file = os.path.join(config.work_dir, 'validation_results.txt')
            with open(val_results_file, 'w') as f:
                f.write(f"Validation Results (used as test)\n")
                f.write(f"{'='*60}\n")
                f.write(f"Model: {config.network}\n")
                f.write(f"Dataset: {config.datasets}\n")
                f.write(f"Checkpoint: {config.best_ckpt_path}\n")
                f.write(f"Samples: {len(val_loader.dataset)}\n")
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Note: Test split not available, used validation split\n")
                f.write(f"{'='*60}\n")
                f.write(f"Dice: {val_metrics['dice']:.4f}\n")
                f.write(f"IoU: {val_metrics['iou']:.4f}\n")
                f.write(f"Accuracy: {val_metrics['accuracy']:.4f}\n")
                f.write(f"Sensitivity: {val_metrics['sensitivity']:.4f}\n")
                f.write(f"Specificity: {val_metrics['specificity']:.4f}\n")
                f.write(f"Mean Dice: {val_metrics['mean_dice']:.4f}\n")
                f.write(f"Mean IoU: {val_metrics['mean_iou']:.4f}\n")
                f.write(f"Mean HD95: {val_metrics['mean_hd95']:.4f}\n")
                f.write(f"{'='*60}\n")
            
            print(f"\n✅ Validation results saved to {val_results_file}")
        
        return

    # Check for existing checkpoint and resume
    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        try:
            checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
            
            # Load model state
            model.load_state_dict(checkpoint['model_state_dict'])
            
            # Load optimizer state
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # Load scheduler state
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            # Load training state
            saved_epoch = checkpoint['epoch']
            start_epoch = saved_epoch + 1
            min_loss, min_epoch, loss = checkpoint['min_loss'], checkpoint['min_epoch'], checkpoint['loss']

            log_info = f'Resumed from {resume_model}. Last epoch: {saved_epoch}, Best loss: {min_loss:.4f} (epoch {min_epoch}), Last loss: {loss:.4f}'
            print(log_info)
            logger.info(log_info)
            
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            print("Starting training from scratch...")
            start_epoch = 1
            min_loss = 999
            min_epoch = 1
    else:
        print('#----------Starting fresh training----------#')

    step = 0
    print('#----------Training----------#')
    
    # Training loop with memory safety
    for epoch in range(start_epoch, config.epochs + 1):
        print(f'\n{"="*60}')
        print(f'Starting Epoch {epoch}/{config.epochs}')
        print(f'{"="*60}')
        
        # Clear memory at start of each epoch
        torch.cuda.empty_cache()
        gc.collect()
        
        try:
            # Train one epoch with memory safety
            step = train_one_epoch_memory_safe(
                train_loader,
                model,
                criterion,
                optimizer,
                scheduler,
                epoch,
                step,
                logger,
                config,
                writer,
                scaler
            )

            loss = val_one_epoch(
                val_loader,
                model,
                criterion,
                epoch,
                logger,
                config
            )

            # Update best model
            if loss < min_loss:
                torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
                min_loss = loss
                min_epoch = epoch
                print(f'✅ New best model! Loss: {loss:.4f} at epoch {epoch}')

            # Save checkpoint after each epoch
            checkpoint = {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'latest.pth'))
            print(f'✅ Checkpoint saved for epoch {epoch}')
            
            # Check early stopping
            early_stopping(loss)
            if early_stopping.early_stop:
                log_info = f'Early stopping at epoch {epoch}'
                print(log_info)
                logger.info(log_info)
                break
                
        except RuntimeError as e:
            error_msg = str(e)
            if "CUDA out of memory" in error_msg or "CUDA error" in error_msg:
                print(f'\n⚠️ CUDA memory error detected at epoch {epoch}')
                print(f'Error: {error_msg}')
                
                # Clear memory
                torch.cuda.empty_cache()
                gc.collect()
                
                # Try to reduce batch size
                if config.batch_size > 1:
                    old_batch_size = config.batch_size
                    config.batch_size = max(1, config.batch_size // 2)
                    
                    print(f'Reducing batch size from {old_batch_size} to {config.batch_size}')
                    logger.warning(f'Reduced batch size from {old_batch_size} to {config.batch_size} due to CUDA error')
                    
                    # Recreate data loader with new batch size
                    train_loader = DataLoader(train_dataset,
                                            batch_size=config.batch_size,
                                            shuffle=True,
                                            pin_memory=True,
                                            num_workers=config.num_workers)
                    
                    # Save recovery info
                    recovery_file = os.path.join(config.work_dir, 'recovery_info.txt')
                    with open(recovery_file, 'a') as f:
                        f.write(f'Epoch {epoch}: Reduced batch size from {old_batch_size} to {config.batch_size}\n')
                    
                    # Skip this epoch and retry next epoch
                    continue
                else:
                    print('Batch size already at minimum (1). Cannot recover from CUDA error.')
                    logger.error(f'Fatal CUDA error at epoch {epoch}: {error_msg}')
                    raise e
            else:
                # Re-raise if not a CUDA memory error
                logger.error(f'Error at epoch {epoch}: {traceback.format_exc()}')
                raise e
                
        except Exception as e:
            print(f'\n⚠️ Unexpected error at epoch {epoch}: {e}')
            logger.error(f'Unexpected error at epoch {epoch}: {traceback.format_exc()}')
            
            # Try to save checkpoint before exiting
            try:
                emergency_checkpoint = {
                    'epoch': epoch,
                    'min_loss': min_loss,
                    'min_epoch': min_epoch,
                    'loss': loss if 'loss' in locals() else 999,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                }
                torch.save(emergency_checkpoint, os.path.join(checkpoint_dir, 'emergency.pth'))
                print('Emergency checkpoint saved.')
            except:
                pass
            
            # Ask user if they want to continue
            response = input(f'Error at epoch {epoch}. Do you want to try to continue? (y/n): ')
            if response.lower() == 'y':
                print('Continuing to next epoch...')
                continue
            else:
                raise e

    print('#----------Training Complete----------#')
    print(f'Best loss: {min_loss:.4f} at epoch {min_epoch}')
    
    # Final testing with best model
    if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
        print('#----------Testing with Best Model----------#')
        
        # Load best model
        best_weight = torch.load(os.path.join(checkpoint_dir, 'best.pth'), 
                                map_location=torch.device('cpu'))
        model.load_state_dict(best_weight)

        # Calculate model complexity metrics
        if config.calculate_macs:
            print('#----------Calculating model complexity----------#')
            complexity_stats = cal_params_flops_macs(
                model,
                config.input_size_h,
                logger,
                config.input_channels
            )

            # Save complexity metrics to file
            complexity_file = os.path.join(config.work_dir, 'model_complexity.txt')
            with open(complexity_file, 'w') as f:
                f.write(f"Model Complexity Analysis\n")
                f.write(f"{'=' * 40}\n")
                f.write(f"Params: {complexity_stats['params_m']:.2f}M\n")
                f.write(f"FLOPs: {complexity_stats['flops_g']:.2f}G\n")
                f.write(f"MACs: {complexity_stats['macs_g']:.2f}G\n")
                f.write(f"{'=' * 40}\n")

            logger.info(f"Model complexity saved to {complexity_file}")

        # Validation set evaluation (single pass)
        print('#----------Validation set evaluation----------#')
        val_metrics = test_without_loss(
            val_loader,
            model,
            logger,
            config,
            dataset_name='validation'
        )

        # Test set evaluation with bootstrap (if available)
        if test_available and test_loader:
            print('#----------Test set evaluation with bootstrap (5 runs)----------#')
            test_dataset = test_loader.dataset
            # The bootstrap function will save mean_std_metrics.txt
            bootstrap_test_evaluation(
                model,
                test_dataset,
                config,
                logger,
                num_runs=5,
                seeds=[42, 123, 456, 789, 2024]
            )
        else:
            print('#----------Test set not available, skipping bootstrap----------#')
            logger.warning("Test set not available; bootstrap evaluation skipped.")

        # Rename best model file with metrics
        new_best_name = f'best-epoch{min_epoch}-loss{min_loss:.4f}.pth'
        os.rename(
            os.path.join(checkpoint_dir, 'best.pth'),
            os.path.join(checkpoint_dir, new_best_name)
        )
        print(f'✅ Best model renamed to: {new_best_name}')
        
        # Save final summary
        summary_file = os.path.join(config.work_dir, 'training_summary.txt')
        with open(summary_file, 'w') as f:
            f.write(f"Training Summary\n")
            f.write(f"{'='*60}\n")
            f.write(f"Model: {config.network}\n")
            f.write(f"Dataset: {config.datasets}\n")
            f.write(f"Total epochs: {config.epochs}\n")
            f.write(f"Best epoch: {min_epoch}\n")
            f.write(f"Best validation loss: {min_loss:.4f}\n")
            if config.calculate_macs:
                f.write(f"Params: {complexity_stats.get('params_m', 'N/A'):.2f}M\n")
                f.write(f"FLOPs: {complexity_stats.get('flops_g', 'N/A'):.2f}G\n")
                f.write(f"MACs: {complexity_stats.get('macs_g', 'N/A'):.2f}G\n")
            f.write(f"{'='*60}\n")
        
        print(f'✅ Training summary saved to {summary_file}')


if __name__ == '__main__':
    args = parse_args()
    config = setting_config
    config.set_dataset(args.dataset)
    main(config)
