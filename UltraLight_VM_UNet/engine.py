import os
import numpy as np
from tqdm import tqdm
import torch
from torch.cuda.amp import autocast

from utils import save_imgs, calculate_dice, calculate_iou, calculate_hd95


def confusion_matrix_torch(y_true, y_pred, threshold=0.5):
    """Pure Torch confusion matrix for binary segmentation."""
    y_true = (y_true > 0.5).float()
    y_pred = (y_pred > threshold).float()

    tp = torch.sum(y_true * y_pred)
    tn = torch.sum((1 - y_true) * (1 - y_pred))
    fp = torch.sum((1 - y_true) * y_pred)
    fn = torch.sum(y_true * (1 - y_pred))

    # Return [TN, FP, FN, TP]
    return torch.stack([tn, fp, fn, tp]).int().cpu().numpy()


def train_one_epoch(train_loader, model, criterion, optimizer, scheduler, epoch, logger, config, scaler=None):
    """Train model for one epoch."""
    model.train()
    loss_list = []

    for iter, data in enumerate(train_loader):
        optimizer.zero_grad()

        images, targets = data
        images = images.cuda(non_blocking=True).float()
        targets = targets.cuda(non_blocking=True).float()

        use_amp = bool(getattr(config, "amp", False)) and (scaler is not None)

        if use_amp:
            with autocast():
                out = model(images)
                loss = criterion(out, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(images)
            loss = criterion(out, targets)
            loss.backward()
            optimizer.step()

        loss_list.append(loss.item())
        scheduler.step()

        if iter % config.print_interval == 0:
            now_lr = optimizer.state_dict()['param_groups'][0]['lr']
            log_info = f'train epoch {epoch}, iter/{iter}, loss {np.mean(loss_list):.4f}, lr {now_lr}'
            print(log_info)
            logger.info(log_info)

    return float(np.mean(loss_list)) if len(loss_list) else 0.0


def val_one_epoch(val_loader, model, criterion, epoch, logger, config):
    """
    Validation epoch.
    Returns: (mean_loss, f1_dsc) where f1_dsc is computed from the global confusion matrix.
    """
    model.eval()
    preds, gts, loss_list = [], [], []

    with torch.no_grad():
        for data in tqdm(val_loader):
            img, msk = data
            img = img.cuda(non_blocking=True).float()
            msk = msk.cuda(non_blocking=True).float()

            out = model(img)
            if isinstance(out, (tuple, list)):
                out = out[0]

            loss = criterion(out, msk)
            loss_list.append(loss.item())

            gts.append(msk.squeeze(1).cpu().detach().numpy())
            out_np = out.squeeze(1).cpu().detach().numpy()
            preds.append(out_np)

    mean_loss = float(np.mean(loss_list)) if len(loss_list) else 0.0
    f1_dsc = 0.0  # default

    if epoch % config.val_interval == 0:
        preds_all = np.concatenate(preds, axis=0).reshape(-1) if len(preds) else np.array([])
        gts_all = np.concatenate(gts, axis=0).reshape(-1) if len(gts) else np.array([])

        y_pre = np.where(preds_all > config.threshold, 1, 0)
        y_true = np.where(gts_all > 0.5, 1, 0)

        confusion = confusion_matrix_torch(torch.tensor(y_true), torch.tensor(y_pre), config.threshold)
        TN, FP, FN, TP = confusion

        total = np.sum(confusion)
        accuracy = float(TN + TP) / float(total) if total != 0 else 0.0
        sensitivity = float(TP) / float(TP + FN) if (TP + FN) != 0 else 0.0
        specificity = float(TN) / float(TN + FP) if (TN + FP) != 0 else 0.0
        f1_dsc = float(2 * TP) / float(2 * TP + FP + FN) if (2 * TP + FP + FN) != 0 else 0.0
        miou = float(TP) / float(TP + FP + FN) if (TP + FP + FN) != 0 else 0.0

        log_info = (
            f'val epoch {epoch}, loss {mean_loss:.4f}, '
            f'miou {miou:.4f}, f1_dsc {f1_dsc:.4f}, '
            f'accuracy {accuracy:.4f}, specificity {specificity:.4f}, '
            f'sensitivity {sensitivity:.4f}, confusion_matrix {confusion}'
        )
        print(log_info)
        logger.info(log_info)
    else:
        log_info = f'val epoch {epoch}, loss {mean_loss:.4f}'
        print(log_info)
        logger.info(log_info)

    return mean_loss, f1_dsc


def test_one_epoch(test_loader, model, criterion, logger, config, dataset_name='test', test_data_name=None):
    """
    Test epoch with per-sample Dice/IoU/HD95, and also per-sample Accuracy, Precision, Recall, Specificity.
    Returns a metrics dict.
    """
    model.eval()
    preds, gts, loss_list = [], [], []

    dice_scores = []
    iou_scores = []
    hd95_scores = []
    acc_scores = []
    prec_scores = []
    rec_scores = []
    spec_scores = []

    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            img, msk = data
            img = img.cuda(non_blocking=True).float()
            msk = msk.cuda(non_blocking=True).float()

            out = model(img)
            if isinstance(out, (tuple, list)):
                out = out[0]

            loss = criterion(out, msk)
            loss_list.append(loss.item())

            msk_np = msk.squeeze(1).cpu().detach().numpy()      # (B,H,W)
            out_np = out.squeeze(1).cpu().detach().numpy()      # (B,H,W)

            gts.append(msk_np)
            preds.append(out_np)

            # Per-sample metrics
            for j in range(out_np.shape[0]):
                pred_sample = out_np[j]
                gt_sample = msk_np[j]

                # Dice, IoU, HD95
                dice_scores.append(calculate_dice(pred_sample, gt_sample, threshold=config.threshold))
                iou_scores.append(calculate_iou(pred_sample, gt_sample, threshold=config.threshold))
                hd95_scores.append(calculate_hd95(pred_sample, gt_sample, threshold=config.threshold))

                # Per-sample classification metrics
                pred_bin = (pred_sample >= config.threshold).astype(np.uint8)
                gt_bin = (gt_sample >= 0.5).astype(np.uint8)

                tp = np.sum((pred_bin == 1) & (gt_bin == 1))
                fp = np.sum((pred_bin == 1) & (gt_bin == 0))
                fn = np.sum((pred_bin == 0) & (gt_bin == 1))
                tn = np.sum((pred_bin == 0) & (gt_bin == 0))

                eps = 1e-7
                acc = (tp + tn) / (tp + tn + fp + fn + eps)
                prec = tp / (tp + fp + eps)
                rec = tp / (tp + fn + eps)
                spec = tn / (tn + fp + eps)

                acc_scores.append(acc)
                prec_scores.append(prec)
                rec_scores.append(rec)
                spec_scores.append(spec)

            # Optional: save images
            if hasattr(config, "save_interval") and (i % config.save_interval == 0):
                try:
                    save_imgs(
                        img, msk_np, out_np, i,
                        os.path.join(config.work_dir, 'outputs/') if not str(config.work_dir).endswith('/') else config.work_dir + 'outputs/',
                        getattr(config, 'datasets', getattr(config, 'dataset', 'isic18')),
                        config.threshold,
                        test_data_name=test_data_name
                    )
                except Exception:
                    # Do not crash evaluation if saving fails
                    pass

    preds_all = np.concatenate(preds, axis=0).reshape(-1) if len(preds) else np.array([])
    gts_all = np.concatenate(gts, axis=0).reshape(-1) if len(gts) else np.array([])

    y_pre = np.where(preds_all > config.threshold, 1, 0)
    y_true = np.where(gts_all > 0.5, 1, 0)

    confusion = confusion_matrix_torch(torch.tensor(y_true), torch.tensor(y_pre), config.threshold)
    TN, FP, FN, TP = confusion

    total = np.sum(confusion)
    accuracy = float(TN + TP) / float(total) if total != 0 else 0.0
    sensitivity = float(TP) / float(TP + FN) if (TP + FN) != 0 else 0.0
    specificity = float(TN) / float(TN + FP) if (TN + FP) != 0 else 0.0
    f1_dsc = float(2 * TP) / float(2 * TP + FP + FN) if (2 * TP + FP + FN) != 0 else 0.0
    miou = float(TP) / float(TP + FP + FN) if (TP + FP + FN) != 0 else 0.0

    mean_loss = float(np.mean(loss_list)) if len(loss_list) else 0.0
    mean_dice = float(np.mean(dice_scores)) if len(dice_scores) else 0.0
    mean_iou = float(np.mean(iou_scores)) if len(iou_scores) else 0.0
    mean_hd95 = float(np.mean(hd95_scores)) if len(hd95_scores) else 0.0
    mean_accuracy = float(np.mean(acc_scores)) if len(acc_scores) else 0.0
    mean_precision = float(np.mean(prec_scores)) if len(prec_scores) else 0.0
    mean_recall = float(np.mean(rec_scores)) if len(rec_scores) else 0.0
    mean_specificity = float(np.mean(spec_scores)) if len(spec_scores) else 0.0

    if test_data_name is not None:
        logger.info(f'{dataset_name}_{test_data_name}')
        print(f'{dataset_name}_{test_data_name}')

    metrics_summary = f"""
{'=' * 60}
{dataset_name.upper()} SET EVALUATION
{'=' * 60}
Loss: {mean_loss:.4f}
{'=' * 60}
Segmentation Metrics (from confusion matrix):
- Dice Coefficient (F1): {f1_dsc:.4f}
- IoU (Jaccard): {miou:.4f}
- Accuracy: {accuracy:.4f}
- Sensitivity (Recall): {sensitivity:.4f}
- Specificity: {specificity:.4f}
{'=' * 60}
Per-sample Average Metrics:
- Mean Dice: {mean_dice:.4f}
- Mean IoU: {mean_iou:.4f}
- Mean HD95: {mean_hd95:.4f}
- Mean Accuracy: {mean_accuracy:.4f}
- Mean Precision: {mean_precision:.4f}
- Mean Recall: {mean_recall:.4f}
- Mean Specificity: {mean_specificity:.4f}
{'=' * 60}
Confusion Matrix [TN FP FN TP]:
{confusion}
{'=' * 60}
"""
    print(metrics_summary)
    logger.info(metrics_summary)

    metrics_dict = {
        'loss': mean_loss,
        'dice': f1_dsc,
        'iou': miou,
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'mean_dice': mean_dice,
        'mean_iou': mean_iou,
        'mean_hd95': mean_hd95,
        'mean_accuracy': mean_accuracy,
        'mean_precision': mean_precision,
        'mean_recall': mean_recall,
        'mean_specificity': mean_specificity,
        'confusion_matrix': confusion
    }
    return metrics_dict


def bootstrap_test_epoch(test_loader, model, criterion, logger, config, dataset_name='test',
                         num_bootstrap=5, seeds=[42, 123, 456, 789, 2024]):
    """
    Perform bootstrap resampling on the test dataset for inference variance estimation.
    Returns a dict with mean and std for each metric.
    """
    import numpy as np
    import torch
    import random
    from torch.utils.data import Subset, DataLoader

    # Get the original dataset
    dataset = test_loader.dataset
    n_samples = len(dataset)

    # Store metrics from each bootstrap run
    all_metrics = []

    # Temporarily disable image saving by setting save_interval to a large number
    original_save_interval = getattr(config, 'save_interval', None)
    config.save_interval = 1000000  # effectively disable

    try:
        for run_idx, seed in enumerate(seeds[:num_bootstrap]):
            # Set seed for reproducibility of this bootstrap sample
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

            # Generate bootstrap indices (with replacement)
            indices = np.random.choice(n_samples, size=n_samples, replace=True).tolist()

            # Create subset and loader
            subset = Subset(dataset, indices)
            loader = DataLoader(
                subset,
                batch_size=test_loader.batch_size,  # usually 1
                shuffle=False,
                num_workers=test_loader.num_workers,
                pin_memory=test_loader.pin_memory,
                drop_last=False,
                sampler=None
            )

            # Run test one epoch on this bootstrap sample
            metrics = test_one_epoch(
                loader,
                model,
                criterion,
                logger,
                config,
                dataset_name=f'{dataset_name}_bootstrap{run_idx+1}',
                test_data_name=None
            )
            all_metrics.append(metrics)
    finally:
        # Restore original save_interval
        if original_save_interval is not None:
            config.save_interval = original_save_interval
        else:
            if hasattr(config, 'save_interval'):
                delattr(config, 'save_interval')

    # Compute precision for each run from confusion matrix
    precisions = []
    for m in all_metrics:
        conf = m['confusion_matrix']  # [TN, FP, FN, TP]
        TN, FP, FN, TP = conf
        prec = float(TP) / float(TP + FP) if (TP + FP) != 0 else 0.0
        precisions.append(prec)

    # Metric keys we want to aggregate
    # Global confusion-based metrics
    global_keys = ['dice', 'iou', 'accuracy', 'sensitivity', 'specificity']
    # Per-sample average metrics
    per_sample_keys = ['mean_dice', 'mean_iou', 'mean_hd95',
                       'mean_accuracy', 'mean_precision', 'mean_recall', 'mean_specificity']
    metric_keys = global_keys + per_sample_keys

    metrics_lists = {k: [] for k in metric_keys}
    for m in all_metrics:
        for k in metric_keys:
            metrics_lists[k].append(m[k])
    metrics_lists['precision'] = precisions

    # Compute mean and std (sample standard deviation)
    results = {}
    for k, v in metrics_lists.items():
        results[f'{k}_mean'] = float(np.mean(v))
        results[f'{k}_std'] = float(np.std(v, ddof=1))

    results['all_metrics'] = all_metrics

    # Log summary
    summary = f"""
{'='*60}
BOOTSTRAP EVALUATION ({num_bootstrap} runs)
{'='*60}
Metrics (Mean ± Std):
"""
    # Order: first global, then per-sample
    for k in global_keys + ['precision'] + per_sample_keys:
        mean_val = results[f'{k}_mean']
        std_val = results[f'{k}_std']
        summary += f"{k.capitalize()}: {mean_val:.4f} ± {std_val:.4f}\n"
    summary += f"{'='*60}\n"
    print(summary)
    logger.info(summary)

    return results