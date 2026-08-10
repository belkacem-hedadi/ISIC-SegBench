import argparse
import copy
import os
import os.path as osp
import time
import gc
import numpy as np
import torch
import mmcv
from mmcv.runner import get_dist_info, init_dist, load_checkpoint
from mmcv.utils import Config, DictAction, get_git_hash
from mmcv.parallel import MMDataParallel, collate as mmcv_collate
from functools import partial
from torch.utils.data import Subset, DataLoader

from mmseg import __version__
from mmseg.apis import set_random_seed, train_segmentor, single_gpu_test
from mmseg.datasets import build_dataset, build_dataloader
from mmseg.models import build_segmentor
from mmseg.utils import collect_env, get_root_logger
import pkg_resources
import DAMamba

from sklearn.metrics import confusion_matrix, precision_score, recall_score
from scipy.spatial.distance import directed_hausdorff
from medpy.metric.binary import hd95 as medpy_hd95
from tqdm import tqdm
import json

# ------------------------- Bootstrap evaluation helper (kept separate) -------------------------
def compute_metrics(pred_2d, gt_2d, num_classes=2, ignore_index=255):
    """
    Compute Dice, IoU, Accuracy, Precision, Recall, Specificity, and HD95.
    pred_2d and gt_2d are 2D numpy arrays (H, W).
    All metrics (except HD95) are computed on flattened pixels.
    HD95 is computed on the original 2D binary masks.
    """
    pred = pred_2d.flatten()
    gt = gt_2d.flatten()
    valid = gt != ignore_index
    pred = pred[valid]
    gt = gt[valid]
    if len(gt) == 0:
        return None

    cm = confusion_matrix(gt, pred, labels=range(num_classes))
    iou_per_class = []
    dice_per_class = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom_iou = tp + fp + fn
        iou = tp / denom_iou if denom_iou > 0 else 0.0
        denom_dice = 2 * tp + fp + fn
        dice = 2 * tp / denom_dice if denom_dice > 0 else 0.0
        iou_per_class.append(iou)
        dice_per_class.append(dice)
    mIoU = np.mean(iou_per_class)
    mDice = np.mean(dice_per_class)
    acc = np.sum(np.diag(cm)) / np.sum(cm)

    if num_classes == 2:
        tp = cm[1, 1]; fp = cm[0, 1]; fn = cm[1, 0]; tn = cm[0, 0]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        precision = precision_score(gt, pred, average='macro', labels=range(num_classes))
        recall = recall_score(gt, pred, average='macro', labels=range(num_classes))
        specificity = 0.0

    # HD95 on 2D masks
    if num_classes == 2:
        pred_bin = (pred_2d == 1).astype(np.uint8)
        gt_bin = (gt_2d == 1).astype(np.uint8)
        try:
            hd = medpy_hd95(pred_bin, gt_bin, voxelspacing=None, connectivity=1)
        except Exception:
            if np.any(pred_bin) and np.any(gt_bin):
                pred_points = np.argwhere(pred_bin)
                gt_points = np.argwhere(gt_bin)
                hd = max(directed_hausdorff(pred_points, gt_points)[0],
                         directed_hausdorff(gt_points, pred_points)[0])
            else:
                hd = np.nan
    else:
        hd = np.nan

    return {
        'mDice': mDice,
        'mIoU': mIoU,
        'Accuracy': acc,
        'Precision': precision,
        'Recall': recall,
        'Specificity': specificity,
        'HD95': hd
    }

def bootstrap_evaluation(cfg, checkpoint_path, work_dir, num_bootstraps=5,
                         seeds=[42, 123, 456, 789, 2024]):
    """Run bootstrap evaluation and save results."""
    logger = get_root_logger()
    logger.info('Starting bootstrap evaluation...')

    # Build test dataset
    test_dataset = build_dataset(cfg.data.test)
    total_samples = len(test_dataset)
    logger.info(f'Test dataset size: {total_samples}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = cfg.model.decode_head.num_classes

    # Build model and load checkpoint
    cfg.model.train_cfg = None
    model = build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, checkpoint_path, map_location='cpu')
    model.CLASSES = checkpoint['meta'].get('CLASSES', test_dataset.CLASSES)
    model.PALETTE = checkpoint['meta'].get('PALETTE', test_dataset.PALETTE)
    model = MMDataParallel(model, device_ids=[0])

    # Preload GT maps for speed
    logger.info('Preloading ground truth maps...')
    gt_seg_maps_list = list(test_dataset.get_gt_seg_maps())

    all_metrics = []

    for i in range(num_bootstraps):
        seed = seeds[i] if i < len(seeds) else np.random.randint(0, 10000)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        logger.info(f'--- Bootstrap {i+1}/{num_bootstraps} (seed={seed}) ---')

        indices = np.random.choice(total_samples, size=total_samples, replace=True)
        bootstrap_dataset = Subset(test_dataset, indices)
        data_loader = DataLoader(
            bootstrap_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=cfg.data.get('workers_per_gpu', 2),
            pin_memory=False,
            collate_fn=partial(mmcv_collate, samples_per_gpu=1)
        )

        outputs = single_gpu_test(model, data_loader, show=False, out_dir=None,
                                  efficient_test=False, opacity=0.5)

        bootstrap_gts = [gt_seg_maps_list[idx] for idx in indices]

        metric_list = []
        for pred_2d, gt_2d in tqdm(zip(outputs, bootstrap_gts), total=len(outputs),
                                   desc=f'Bootstrap {i+1}', leave=False):
            metrics = compute_metrics(pred_2d, gt_2d, num_classes=num_classes)
            if metrics is not None:
                metric_list.append(metrics)

        avg_metrics = {}
        if metric_list:
            for key in metric_list[0].keys():
                values = [m[key] for m in metric_list if not np.isnan(m[key])]
                avg_metrics[key] = np.mean(values) if values else np.nan

        all_metrics.append(avg_metrics)
        logger.info(f'Bootstrap {i+1} completed: mIoU={avg_metrics.get("mIoU", "N/A"):.4f}, '
                    f'mDice={avg_metrics.get("mDice", "N/A"):.4f}, '
                    f'HD95={avg_metrics.get("HD95", "N/A"):.2f}')

        # Cleanup to avoid memory blow
        del outputs, data_loader, bootstrap_dataset, bootstrap_gts, metric_list
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Compute final mean and std
    mean_metrics = {}
    std_metrics = {}
    if all_metrics:
        for key in all_metrics[0].keys():
            values = [m[key] for m in all_metrics if not np.isnan(m[key])]
            mean_metrics[key] = np.mean(values)
            std_metrics[key] = np.std(values, ddof=1) if len(values) > 1 else 0.0

    # Save results
    result_file = osp.join(work_dir, 'bootstrap_metrics.txt')
    with open(result_file, 'w') as f:
        f.write("Bootstrap Evaluation Results (Mean ± Std)\n")
        f.write("----------------------------------------\n")
        for key in mean_metrics:
            if key == 'HD95':
                f.write(f"{key}: {mean_metrics[key]:.4f} ± {std_metrics[key]:.4f}\n")
            else:
                f.write(f"{key}: {mean_metrics[key]*100:.4f} ± {std_metrics[key]*100:.4f}\n")
        f.write("\nIndividual bootstrap results:\n")
        for i, m in enumerate(all_metrics):
            f.write(f"Bootstrap {i+1}: {m}\n")
    logger.info(f'Results saved to {result_file}')

    json_file = osp.join(work_dir, 'bootstrap_metrics.json')
    with open(json_file, 'w') as f:
        json.dump({
            'mean': mean_metrics,
            'std': std_metrics,
            'bootstraps': all_metrics
        }, f, indent=2)
    logger.info(f'JSON results saved to {json_file}')

    # Also print a nice table
    print("\n+--------------------------+--------------------+--------------------+")
    print("| {:<24} | {:<18} | {:<18} |".format("Metric", "Mean", "Std"))
    print("+--------------------------+--------------------+--------------------+")
    for key in mean_metrics:
        if key == 'HD95':
            print("| {:<24} | {:<18.4f} | {:<18.4f} |".format(
                key, mean_metrics[key], std_metrics[key]))
        else:
            print("| {:<24} | {:<18.4f} | {:<18.4f} |".format(
                key, mean_metrics[key] * 100, std_metrics[key] * 100))
    print("+--------------------------+--------------------+--------------------+")

    return mean_metrics, std_metrics

# ------------------------- Original training code -------------------------
def is_installed(package_name):
    try:
        pkg_resources.get_distribution(package_name)
        return True
    except pkg_resources.DistributionNotFound:
        return False

def parse_args():
    parser = argparse.ArgumentParser(description='Train a segmentor')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--load-from', help='the checkpoint file to load weights from')
    parser.add_argument(
        '--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='number of gpus to use '
        '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='ids of gpus to use '
        '(only applicable to non-distributed training)')
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--options', nargs='+', action=DictAction, help='custom options')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args

def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])
    if args.load_from is not None:
        cfg.load_from = args.load_from
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)

    # init distributed env first, since logger depends on the dist info.
    cfg.device = 'cuda'
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # create work_dir
    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    # dump config
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))
    # init the logger before other steps
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)

    # init the meta dict to record some important information such as
    # environment info and seed, which will be logged
    meta = dict()
    # log env info
    env_info_dict = collect_env()
    env_info = '\n'.join([f'{k}: {v}' for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' +
                dash_line)
    meta['env_info'] = env_info

    # log some basic info
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    # set random seeds
    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, deterministic: '
                    f'{args.deterministic}')
        set_random_seed(args.seed, deterministic=args.deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed
    meta['exp_name'] = osp.basename(args.config)

    model = build_segmentor(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))

    logger.info(model)

    datasets = [build_dataset(cfg.data.train)]
    if len(cfg.workflow) == 2:
        val_dataset = copy.deepcopy(cfg.data.val)
        val_dataset.pipeline = cfg.data.train.pipeline
        datasets.append(build_dataset(val_dataset))
    if cfg.checkpoint_config is not None:
        cfg.checkpoint_config.meta = dict(
            mmseg_version=f'{__version__}+{get_git_hash()[:7]}',
            config=cfg.pretty_text,
            CLASSES=datasets[0].CLASSES,
            PALETTE=datasets[0].PALETTE)
    # add an attribute for visualization convenience
    model.CLASSES = datasets[0].CLASSES
    train_segmentor(
        model,
        datasets,
        cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)

    # -------------------- Bootstrap evaluation (only on rank 0) --------------------
    rank, _ = get_dist_info()
    if rank == 0:
        # Locate the final checkpoint
        max_iters = cfg.runner.max_iters
        checkpoint_path = osp.join(cfg.work_dir, f'iter_{max_iters}.pth')
        if not osp.exists(checkpoint_path):
            import glob
            ckpt_files = glob.glob(osp.join(cfg.work_dir, 'iter_*.pth'))
            if ckpt_files:
                checkpoint_path = max(ckpt_files, key=os.path.getmtime)
                logger.warning(f'Final checkpoint not found, using latest: {checkpoint_path}')
            else:
                logger.error('No checkpoint found for bootstrap evaluation.')
                checkpoint_path = None

        if checkpoint_path and osp.exists(checkpoint_path):
            # Run bootstrap with desired seeds
            bootstrap_seeds = [42, 123, 456, 789, 2024]
            bootstrap_evaluation(cfg, checkpoint_path, cfg.work_dir,
                                 num_bootstraps=5, seeds=bootstrap_seeds)
        else:
            logger.error('Skipping bootstrap evaluation – no checkpoint available.')

if __name__ == '__main__':
    main()