import numpy as np
from tqdm import tqdm
import torch
from sklearn.metrics import confusion_matrix
from utils import save_imgs, calculate_dice, calculate_iou, calculate_hd95


# ============================
# TRAIN (MEMORY SAFE)
# ============================
def train_one_epoch_memory_safe(train_loader,
                               model,
                               criterion,
                               optimizer,
                               scheduler,
                               epoch,
                               step,
                               logger,
                               config,
                               writer,
                               scaler=None):
    model.train()
    loss_list = []
    accumulation_steps = getattr(config, 'accumulation_steps', 1)

    optimizer.zero_grad()

    for iter, data in enumerate(train_loader):
        step += 1

        images, targets, _ = data
        images = images.cuda(non_blocking=True).float()
        targets = targets.cuda(non_blocking=True).float()

        if scaler is not None and config.amp:
            with torch.cuda.amp.autocast():
                out = model(images)
                loss = criterion(out, targets) / accumulation_steps
            scaler.scale(loss).backward()
        else:
            out = model(images)
            loss = criterion(out, targets) / accumulation_steps
            loss.backward()

        loss_list.append(loss.item() * accumulation_steps)

        if (iter + 1) % accumulation_steps == 0:
            if scaler is not None and config.amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        if iter % config.print_interval == 0:
            now_lr = optimizer.param_groups[0]['lr']
            avg_loss = np.mean(loss_list)
            log_info = f'train: epoch {epoch}, iter:{iter}, loss: {avg_loss:.4f}, lr: {now_lr:.6f}'
            print(log_info)
            logger.info(log_info)

    scheduler.step()
    return step


# ============================
# VALIDATION
# ============================
def val_one_epoch(test_loader,
                  model,
                  criterion,
                  epoch,
                  logger,
                  config):
    model.eval()
    preds = []
    gts = []
    loss_list = []

    with torch.no_grad():
        for data in tqdm(test_loader):
            img, msk, _ = data
            img = img.cuda(non_blocking=True).float()
            msk = msk.cuda(non_blocking=True).float()

            out = model(img)
            loss = criterion(out, msk)

            loss_list.append(loss.item())
            gts.append(msk.squeeze(1).cpu().numpy())

            if isinstance(out, tuple):
                out = out[0]

            preds.append(out.squeeze(1).cpu().numpy())

    if epoch % config.val_interval == 0:
        preds = np.array(preds).reshape(-1)
        gts = np.array(gts).reshape(-1)

        y_pre = (preds >= config.threshold).astype(np.uint8)
        y_true = (gts >= 0.5).astype(np.uint8)

        confusion = confusion_matrix(y_true, y_pre)
        TN, FP, FN, TP = confusion.ravel()

        accuracy = (TN + TP) / np.sum(confusion)
        sensitivity = TP / (TP + FN + 1e-8)
        specificity = TN / (TN + FP + 1e-8)
        f1 = 2 * TP / (2 * TP + FP + FN + 1e-8)
        miou = TP / (TP + FP + FN + 1e-8)

        log_info = (
            f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}, '
            f'mIoU: {miou:.4f}, Dice: {f1:.4f}, Acc: {accuracy:.4f}, '
            f'Spec: {specificity:.4f}, Sens: {sensitivity:.4f}'
        )
        print(log_info)
        logger.info(log_info)
    else:
        log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}'
        print(log_info)
        logger.info(log_info)

    return np.mean(loss_list)


# ============================
# TEST
# ============================
def test_one_epoch(test_loader,
                   model,
                   criterion,
                   logger,
                   config,
                   dataset_name='test',
                   test_data_name=None):

    model.eval()
    preds, gts, loss_list = [], [], []
    dice_scores, iou_scores, hd95_scores = [], [], []

    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            img, msk, name = data
            img = img.cuda(non_blocking=True).float()
            msk = msk.cuda(non_blocking=True).float()

            out = model(img)
            loss = criterion(out, msk)
            loss_list.append(loss.item())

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
                    test_data_name=dataset_name  # Use dataset_name for naming
                )

    # Flatten for global metrics
    preds_all = np.concatenate(preds).reshape(-1)
    gts_all = np.concatenate(gts).reshape(-1)

    y_pre = (preds_all >= config.threshold).astype(np.uint8)
    y_true = (gts_all >= 0.5).astype(np.uint8)

    confusion = confusion_matrix(y_true, y_pre)
    TN, FP, FN, TP = confusion.ravel()

    metrics = {
        'loss': np.mean(loss_list),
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
    log_info += f'Loss: {metrics["loss"]:.4f}, '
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
