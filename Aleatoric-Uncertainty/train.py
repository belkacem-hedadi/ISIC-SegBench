# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import datetime
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torchvision.datasets as datasets
from models.model_configs import instantiate_model, MODEL_CONFIGS
from train_arg_parser import get_args_parser

from training import distributed_mode
from training.data_transform import get_train_transform, TransformDataset
from training.eval_loop import eval_model
from training.grad_scaler import NativeScalerWithGradNormCount as NativeScaler
from training.load_and_save import load_model, save_model
from training.train_loop import train_one_epoch

from datasets.simple_shape import SimpleShapeDataset
from datasets import (LIDCDataset, ISIC2018Dataset, ISIC2016Dataset, ISIC2017Dataset, MMISDataset)

# New imports for bootstrap
import random
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Subset, DataLoader

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Bootstrap evaluation functions
# ----------------------------------------------------------------------
def compute_metrics(pred_binary, target_binary):
    """
    Compute Dice, IoU, HD95, Accuracy, Precision, Recall, Specificity
    for binary segmentation masks.
    pred_binary, target_binary: numpy arrays of shape (H, W) with values 0/1.
    Returns dict with metric names as keys.
    """
    # Flatten for convenience
    pred_flat = pred_binary.flatten().astype(bool)
    target_flat = target_binary.flatten().astype(bool)

    TP = np.sum(pred_flat & target_flat)
    FP = np.sum(pred_flat & ~target_flat)
    FN = np.sum(~pred_flat & target_flat)
    TN = np.sum(~pred_flat & ~target_flat)

    eps = 1e-8
    dice = (2 * TP + eps) / (2 * TP + FP + FN + eps)
    iou = (TP + eps) / (TP + FP + FN + eps)
    acc = (TP + TN + eps) / (TP + FP + FN + TN + eps)
    prec = (TP + eps) / (TP + FP + eps)
    rec = (TP + eps) / (TP + FN + eps)
    spec = (TN + eps) / (TN + FP + eps)

    # Hausdorff distance (95th percentile)
    # Only compute if both sets are non‑empty, otherwise set to NaN
    if np.any(pred_binary) and np.any(target_binary):
        # Distance from each foreground pixel in pred to nearest in target
        dist_pred_to_target = distance_transform_edt(1 - target_binary)[pred_binary.astype(bool)]
        # Distance from each foreground pixel in target to nearest in pred
        dist_target_to_pred = distance_transform_edt(1 - pred_binary)[target_binary.astype(bool)]
        hd95 = max(np.percentile(dist_pred_to_target, 95),
                   np.percentile(dist_target_to_pred, 95))
    else:
        hd95 = np.nan

    return {
        'dice': dice,
        'iou': iou,
        'hd95': hd95,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'specificity': spec,
    }


def run_bootstrap_evaluation(model, dataset_test, args, device, seeds):
    """
    Perform bootstrap resampling of the test set using the given seeds.
    For each seed, sample with replacement len(dataset_test) indices,
    run inference on that subset, compute per‑image metrics, and average.
    Finally, compute mean and std across bootstrap samples and save to file.
    """
    # Model preparation
    model.eval()
    from training.eval_loop import CFGScaledModel
    from flow_matching.solver.ode_solver import ODESolver
    from flow_matching.path import MixtureDiscreteProbPath
    from flow_matching.path.scheduler import PolynomialConvexScheduler
    from flow_matching.solver import MixtureDiscreteEulerSolver
    from training.train_loop import MASK_TOKEN

    cfg_scaled_model = CFGScaledModel(model)
    if args.discrete_flow_matching:
        scheduler = PolynomialConvexScheduler(n=3.0)
        path = MixtureDiscreteProbPath(scheduler=scheduler)
        p = torch.zeros(size=[257], dtype=torch.float32, device=device)
        p[256] = 1.0
        solver = MixtureDiscreteEulerSolver(
            model=cfg_scaled_model,
            path=path,
            vocabulary_size=257,
            source_distribution_p=p,
        )
    else:
        solver = ODESolver(velocity_model=cfg_scaled_model)

    # ODE options
    ode_opts = args.ode_options
    if args.discrete_flow_matching:
        # discrete sampling function
        def sample_fn(x_init, label):
            return solver.sample(
                x_init=x_init,
                step_size=1.0 / args.discrete_fm_steps,
                verbose=False,
                div_free=args.sym if not args.sym_func else lambda t: 12.0 * torch.pow(t, 2.0) * torch.pow(1.0 - t, 0.25),
                dtype_categorical=torch.float32 if args.sampling_dtype == 'float32' else torch.float64,
                label=label,
                cfg_scale=args.cfg_scale,
            )
    else:
        # continuous sampling function
        def sample_fn(x_init, label):
            if args.edm_schedule:
                from training.edm_time_discretization import get_time_discretization
                time_grid = get_time_discretization(nfes=ode_opts.get("nfe", 100))
            else:
                time_grid = torch.tensor([0.0, 1.0], device=device)
            samples = solver.sample(
                time_grid=time_grid,
                x_init=x_init,
                method=args.ode_method,
                return_intermediates=False,
                atol=ode_opts.get("atol", 1e-5),
                rtol=ode_opts.get("rtol", 1e-5),
                step_size=ode_opts.get("step_size", None),
                label=label,
                cfg_scale=args.cfg_scale,
            )
            # Scale from [-1,1] to [0,1]
            samples = torch.clamp(samples * 0.5 + 0.5, 0.0, 1.0)
            return samples

    # We'll collect average metrics per bootstrap iteration
    bootstrap_avg_metrics = []

    for seed in seeds:
        logger.info(f"Bootstrap iteration with seed {seed}")
        # Set all random seeds for reproducibility of sampling + bootstrap indices
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # Resample indices with replacement
        n = len(dataset_test)
        indices = np.random.choice(n, size=n, replace=True)
        bootstrap_dataset = Subset(dataset_test, indices)

        # DataLoader for the bootstrap subset
        loader = DataLoader(
            bootstrap_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
        )

        # Collect per-image metrics for this bootstrap sample
        per_image_metrics = []

        with torch.no_grad():
            for batch_idx, (masks, images) in enumerate(loader):
                # Move to device
                images = images.to(device, non_blocking=True)
                # masks: list of tensors or single tensor; we take the first (or average if multiple)
                if isinstance(masks, list):
                    # For multi-annotator datasets, take first mask (or could ensemble)
                    target = masks[0].to(device, non_blocking=True)
                else:
                    target = masks.to(device, non_blocking=True)

                # Generate prediction
                if args.discrete_flow_matching:
                    x_0 = torch.zeros(target.shape[0], dtype=torch.long, device=device) + MASK_TOKEN
                    synthetic = sample_fn(x_0, images)
                else:
                    # Use target shape (1 channel) to match model's expectation after concat with 3‑channel image
                    x_0 = torch.randn_like(target).to(device)
                    synthetic = sample_fn(x_0, images)

                # Convert to binary numpy arrays (B, H, W)
                # synthetic is in [0,1] after scaling; threshold at 0.5
                pred_batch = (synthetic > 0.5).cpu().numpy().astype(np.uint8)  # (B, C, H, W)
                target_batch = (target > 0.5).cpu().numpy().astype(np.uint8)

                # Squeeze channel dimension (assume C=1)
                pred_batch = pred_batch.squeeze(1) if pred_batch.ndim == 4 else pred_batch
                target_batch = target_batch.squeeze(1) if target_batch.ndim == 4 else target_batch

                for b in range(pred_batch.shape[0]):
                    pred = pred_batch[b]      # (H, W)
                    target_img = target_batch[b]  # (H, W)
                    metrics = compute_metrics(pred, target_img)
                    per_image_metrics.append(metrics)

        # Average metrics over all images in this bootstrap sample
        avg_metrics = {}
        for key in per_image_metrics[0].keys():
            values = [m[key] for m in per_image_metrics if not np.isnan(m[key])]
            avg_metrics[key] = np.mean(values) if values else np.nan
        bootstrap_avg_metrics.append(avg_metrics)
        logger.info(f"Seed {seed} done. Avg metrics: {avg_metrics}")

    # Now compute mean and std across bootstrap iterations
    final_means = {}
    final_stds = {}
    for key in bootstrap_avg_metrics[0].keys():
        values = [m[key] for m in bootstrap_avg_metrics if not np.isnan(m[key])]
        final_means[key] = np.mean(values)
        final_stds[key] = np.std(values, ddof=1) if len(values) > 1 else 0.0

    # Save to file
    out_path = Path(args.output_dir) / "mean_std_metrics.txt"
    with open(out_path, "w") as f:
        f.write("Metric\tMean\tStd\n")
        for key in sorted(final_means.keys()):
            f.write(f"{key}\t{final_means[key]:.6f}\t{final_stds[key]:.6f}\n")
    logger.info(f"Bootstrap results saved to {out_path}")

    return final_means, final_stds


def main(args):
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    distributed_mode.init_distributed_mode(args)

    logger.info("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    logger.info("{}".format(args).replace(", ", ",\n"))
    if distributed_mode.is_main_process():
        args_filepath = Path(args.output_dir) / "args.json"
        logger.info(f"Saving args to {args_filepath}")
        with open(args_filepath, "w") as f:
            json.dump(vars(args), f)

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + distributed_mode.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    logger.info(f"Initializing Dataset: {args.dataset}")
    transform_train = get_train_transform()
    if args.dataset == "imagenet":
        dataset_train = datasets.ImageFolder(args.data_path, transform=transform_train)
    elif args.dataset == "cifar10":
        dataset_train = datasets.CIFAR10(
            root=args.data_path,
            train=True,
            download=True,
            transform=transform_train,
        )
    elif args.dataset == "simple_shape":
        dataset_train = SimpleShapeDataset(num_samples=args.num_samples, image_size=args.img_size)
    elif args.dataset == "mnist":
        dataset_train = datasets.MNIST(
            root=args.data_path,
            train=True,
            download=True,
            transform=transform_train,
        )
    else:
        if args.dataset == "lidc":
            dataset_train = LIDCDataset(data_dir=args.data_path,
                                        train_val_test_dir='Train',
                                        mask_type=args.mask_type)
            dataset_val = LIDCDataset(data_dir=args.data_path,
                                    train_val_test_dir='Val',
                                    mask_type=args.mask_type)
        elif args.dataset == "isic2016":
            dataset_train = ISIC2016Dataset(data_dir=args.data_path,
                                            train_val_test_dir='Train',
                                            mask_type=args.mask_type)
            dataset_val = ISIC2016Dataset(data_dir=args.data_path,
                                          train_val_test_dir='Val',
                                          mask_type=args.mask_type)
            # The model expects architecture name "isic" (or "isic_condition")
            args.dataset = "isic"   # <-- KEEP THIS; DO NOT CHANGE
        elif args.dataset == "isic2018":
            dataset_train = ISIC2018Dataset(data_dir=args.data_path,
                                        train_val_test_dir='Train',
                                        mask_type=args.mask_type)
            dataset_val = ISIC2018Dataset(data_dir=args.data_path,
                                        train_val_test_dir='Val',
                                        mask_type=args.mask_type)
            # The model expects architecture name "isic" (or "isic_condition")
            args.dataset = "isic"   # <-- KEEP THIS; DO NOT CHANGE
        elif args.dataset == "isic2017":
            dataset_train = ISIC2017Dataset(data_dir=args.data_path,
                                        train_val_test_dir='Train',
                                        mask_type=args.mask_type)
            dataset_val = ISIC2017Dataset(data_dir=args.data_path,
                                        train_val_test_dir='Val',
                                        mask_type=args.mask_type)
            # The model expects architecture name "isic" (or "isic_condition")
            args.dataset = "isic"   # <-- KEEP THIS; DO NOT CHANGE
        elif args.dataset == "msmri":
            dataset_train = MSMRIDataset(data_dir=args.data_path,
                                        train_val_test_dir='Train',
                                        mask_type=args.mask_type)
            dataset_val = MSMRIDataset(data_dir=args.data_path,
                                    train_val_test_dir='Val',
                                    mask_type=args.mask_type)
        elif args.dataset == "mmis":
            dataset_train = MMISDataset(data_dir=args.data_path,
                                        train_val_test_dir='Train',
                                        mask_type=args.mask_type)
            dataset_val = MMISDataset(data_dir=args.data_path,
                                    train_val_test_dir='Val',
                                    mask_type=args.mask_type)
        elif args.dataset == "qubiq_pan":
            dataset_train = QUBIQPanDataset(data_dir=args.data_path,
                                        train_val_test_dir='Train',
                                        mask_type=args.mask_type)
            dataset_val = QUBIQPanDataset(data_dir=args.data_path,
                                    train_val_test_dir='Val',
                                    mask_type=args.mask_type)
        elif args.dataset == "qubiq_pan_les":
            dataset_train = QUBIQPanLesDataset(data_dir=args.data_path,
                                        train_val_test_dir='Train',
                                        mask_type=args.mask_type)
            dataset_val = QUBIQPanLesDataset(data_dir=args.data_path,
                                    train_val_test_dir='Val',
                                    mask_type=args.mask_type)
        else:
            raise NotImplementedError(f"Unsupported dataset {args.dataset}")
        dataset_train = TransformDataset(dataset_train, height=args.img_size, width=args.img_size, mode="train")
        dataset_val = TransformDataset(dataset_val, height=args.img_size, width=args.img_size, mode="val")

    logger.info(dataset_train)
    logger.info(dataset_val)
    
    logger.info("Intializing DataLoader")
    num_tasks = distributed_mode.get_world_size()
    global_rank = distributed_mode.get_rank()
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    logger.info(str(sampler_train))

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    logger.info(f"Available MODEL_CONFIGS keys: {list(MODEL_CONFIGS.keys())}")
    arch_name = args.dataset + ("_condition" if args.condition else "")
    if arch_name not in MODEL_CONFIGS:
        logger.warning(f"Architecture '{arch_name}' not found in MODEL_CONFIGS. Searching for fallback...")
        found = None
        for key in MODEL_CONFIGS.keys():
            if args.dataset.lower() in key.lower():
                found = key
                break
        if found is None:
            found = list(MODEL_CONFIGS.keys())[0]
            logger.warning(f"No key containing '{args.dataset}' found. Using first key: '{found}'")
        else:
            logger.info(f"Using fallback architecture: '{found}'")
        if found.endswith("_condition"):
            args.dataset = found[:-10]
            args.condition = True
        else:
            args.dataset = found
        arch_name = args.dataset + ("_condition" if args.condition else "")
        logger.info(f"Final architecture name: '{arch_name}'")

    # define the model
    logger.info("Initializing Model")
    model = instantiate_model(
        architechture=arch_name,  # use the corrected name
        is_discrete=args.discrete_flow_matching,
        use_ema=args.use_ema,
    )

    model.to(device)

    model_without_ddp = model
    logger.info(str(model_without_ddp))

    eff_batch_size = (
        args.batch_size * args.accum_iter * distributed_mode.get_world_size()
    )

    logger.info(f"Learning rate: {args.lr:.2e}")

    logger.info(f"Accumulate grad iterations: {args.accum_iter}")
    logger.info(f"Effective batch size: {eff_batch_size}")

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True
        )
        model_without_ddp = model.module

    optimizer = torch.optim.AdamW(
        model_without_ddp.parameters(), lr=args.lr, betas=args.optimizer_betas
    )
    if args.decay_lr:
        lr_schedule = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            total_iters=args.epochs,
            start_factor=1.0,
            end_factor=1e-8 / args.lr,
        )
    else:
        lr_schedule = torch.optim.lr_scheduler.ConstantLR(
            optimizer, total_iters=args.epochs, factor=1.0
        )

    logger.info(f"Optimizer: {optimizer}")
    logger.info(f"Learning-Rate Schedule: {lr_schedule}")

    loss_scaler = NativeScaler()

    load_model(
        args=args,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        loss_scaler=loss_scaler,
        lr_schedule=lr_schedule,
    )

    if args.eval_only:
        args.epochs = args.start_epoch + 1
        logger.info(f"Eval‑only mode: running a single evaluation at epoch {args.start_epoch} then bootstrap.")

    logger.info(f"Start from {args.start_epoch} to {args.epochs} epochs")
    start_time = time.time()

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        if not args.eval_only:
            train_stats = train_one_epoch(
                model=model,
                data_loader=data_loader_train,
                optimizer=optimizer,
                lr_schedule=lr_schedule,
                device=device,
                epoch=epoch,
                loss_scaler=loss_scaler,
                args=args,
            )
            log_stats = {
                 **{f"train_{k}": v for k, v in train_stats.items()},
                "epoch": epoch,
            }
        else:
            log_stats = {
                "epoch": epoch,
            }

        if args.output_dir and (
            (args.eval_frequency > 0 and (epoch + 1) % args.eval_frequency == 0)
            or args.eval_only
            or args.test_run
        ):
            if not args.eval_only:
                save_model(
                    args=args,
                    model=model,
                    model_without_ddp=model_without_ddp,
                    optimizer=optimizer,
                    lr_schedule=lr_schedule,
                    loss_scaler=loss_scaler,
                    epoch=epoch,
                )
            if args.distributed:
                data_loader_train.sampler.set_epoch(0)
            if distributed_mode.is_main_process():
                fid_samples = args.fid_samples - (num_tasks - 1) * (
                    args.fid_samples // num_tasks
                )
            else:
                fid_samples = args.fid_samples // num_tasks
            eval_stats = eval_model(
                model,
                data_loader_val,
                device,
                epoch=epoch,
                fid_samples=fid_samples,
                args=args,
            )
            log_stats.update({f"eval_{k}": v for k, v in eval_stats.items()})

        if args.output_dir and distributed_mode.is_main_process():
            with open(
                os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(log_stats) + "\n")

        if args.test_run or args.eval_only:
            break

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    logger.info(f"Training time {total_time_str}")

    if args.bootstrap and distributed_mode.is_main_process():
        logger.info("Starting bootstrap evaluation on test set...")
        # args.dataset was already overwritten to "isic" above, so recover the
        # specific ISIC year from the data path instead.
        if "ISIC2016" in args.data_path or "isic2016" in args.data_path.lower():
            test_dataset_cls = ISIC2016Dataset
        elif "ISIC2018" in args.data_path or "isic2018" in args.data_path.lower():
            test_dataset_cls = ISIC2018Dataset
        elif "ISIC2017" in args.data_path or "isic2017" in args.data_path.lower():
            test_dataset_cls = ISIC2017Dataset
        else:
            test_dataset_cls = ISIC2018Dataset

        dataset_test = test_dataset_cls(
            data_dir=args.data_path,
            train_val_test_dir='Test',
            mask_type=args.mask_type
        )
        dataset_test = TransformDataset(
            dataset_test,
            height=args.img_size,
            width=args.img_size,
            mode="val"  # no augmentation
        )
        logger.info(f"Test set size: {len(dataset_test)}")
        final_means, final_stds = run_bootstrap_evaluation(
            model, dataset_test, args, device, args.bootstrap_seeds
        )
        logger.info("Bootstrap evaluation finished.")

if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)