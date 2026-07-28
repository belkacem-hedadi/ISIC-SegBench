import numpy as np
from tqdm import tqdm
import torch
from torch.cuda.amp import autocast
import os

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
    """Run one validation epoch, logging IoU/F1 from the confusion matrix."""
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
        precision = float(TP) / float(TP + FP) if (TP + FP) != 0 else 0.0
        f1_dsc = float(2 * TP) / float(2 * TP + FP + FN) if (2 * TP + FP + FN) != 0 else 0.0
        miou = float(TP) / float(TP + FP + FN) if (TP + FP + FN) != 0 else 0.0

        log_info = (
            f'val epoch {epoch}, loss {mean_loss:.4f}, '
            f'miou {miou:.4f}, f1_dsc {f1_dsc:.4f}, '
            f'accuracy {accuracy:.4f}, specificity {specificity:.4f}, '
            f'sensitivity {sensitivity:.4f}, precision {precision:.4f}, '
            f'confusion_matrix {confusion}'
        )
        print(log_info)
        logger.info(log_info)
    else:
        log_info = f'val epoch {epoch}, loss {mean_loss:.4f}'
        print(log_info)
        logger.info(log_info)

    return mean_loss


def test_one_epoch(test_loader, model, criterion, logger, config, dataset_name='test', test_data_name=None):
    """
    Test epoch with per-sample Dice/IoU/HD95.
    Returns a metrics dict including mean ± std for per-sample metrics and global metrics.
    """
    model.eval()
    preds, gts, loss_list = [], [], []

    dice_scores = []
    iou_scores = []
    hd95_scores = []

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

                dice_scores.append(calculate_dice(pred_sample, gt_sample, threshold=config.threshold))
                iou_scores.append(calculate_iou(pred_sample, gt_sample, threshold=config.threshold))
                hd95_scores.append(calculate_hd95(pred_sample, gt_sample, threshold=config.threshold))

            # Optional: save images (avoid saving during bootstrapping by setting save_interval large)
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
    precision = float(TP) / float(TP + FP) if (TP + FP) != 0 else 0.0
    f1_dsc = float(2 * TP) / float(2 * TP + FP + FN) if (2 * TP + FP + FN) != 0 else 0.0
    miou = float(TP) / float(TP + FP + FN) if (TP + FP + FN) != 0 else 0.0

    mean_loss = float(np.mean(loss_list)) if len(loss_list) else 0.0
    mean_dice = float(np.mean(dice_scores)) if len(dice_scores) else 0.0
    std_dice = float(np.std(dice_scores)) if len(dice_scores) else 0.0
    mean_iou = float(np.mean(iou_scores)) if len(iou_scores) else 0.0
    std_iou = float(np.std(iou_scores)) if len(iou_scores) else 0.0
    mean_hd95 = float(np.mean(hd95_scores)) if len(hd95_scores) else 0.0
    std_hd95 = float(np.std(hd95_scores)) if len(hd95_scores) else 0.0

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
- Precision: {precision:.4f}
{'=' * 60}
Per-sample Average Metrics:
- Mean Dice: {mean_dice:.4f} ± {std_dice:.4f}
- Mean IoU: {mean_iou:.4f} ± {std_iou:.4f}
- Mean HD95: {mean_hd95:.4f} ± {std_hd95:.4f}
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
        'precision': precision,
        'mean_dice': mean_dice,
        'std_dice': std_dice,
        'mean_iou': mean_iou,
        'std_iou': std_iou,
        'mean_hd95': mean_hd95,
        'std_hd95': std_hd95,
        'confusion_matrix': confusion
    }
    return metrics_dict
