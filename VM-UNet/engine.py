import numpy as np
from tqdm import tqdm
import torch
from sklearn.metrics import confusion_matrix
from utils import save_imgs, calculate_dice, calculate_iou, calculate_hd95
import os


def train_one_epoch(train_loader,
                    model,
                    criterion,
                    optimizer,
                    scheduler,
                    epoch,
                    step,
                    logger,
                    config,
                    writer):
    model.train()

    loss_list = []

    for iter, data in enumerate(train_loader):
        step += iter
        optimizer.zero_grad()
        images, targets = data
        images, targets = images.cuda(non_blocking=True).float(), targets.cuda(non_blocking=True).float()

        out = model(images)
        loss = criterion(out, targets)

        loss.backward()
        optimizer.step()

        loss_list.append(loss.item())

        now_lr = optimizer.state_dict()['param_groups'][0]['lr']

        writer.add_scalar('loss', loss, global_step=step)

        if iter % config.print_interval == 0:
            log_info = f'train: epoch {epoch}, iter:{iter}, loss: {np.mean(loss_list):.4f}, lr: {now_lr}'
            print(log_info)
            logger.info(log_info)
    scheduler.step()
    return step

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
    """
    Memory-safe training with mixed precision and gradient accumulation
    """
    model.train()
    loss_list = []
    
    # Gradient accumulation steps (adjust based on memory)
    accumulation_steps = getattr(config, 'accumulation_steps', 1)
    
    optimizer.zero_grad()
    
    for iter, data in enumerate(train_loader):
        step += 1
        
        images, targets = data
        images = images.cuda(non_blocking=True).float()
        targets = targets.cuda(non_blocking=True).float()
        
        # Mixed precision training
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
        
        # Perform optimizer step after accumulation steps
        if (iter + 1) % accumulation_steps == 0:
            if scaler is not None and config.amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
            
            # Clear cache periodically
            if iter % 50 == 0:
                torch.cuda.empty_cache()
        
        # Logging
        now_lr = optimizer.param_groups[0]['lr']
        
        if iter % config.print_interval == 0:
            avg_loss = np.mean(loss_list[-min(config.print_interval, len(loss_list)):])
            log_info = f'train: epoch {epoch}, iter:{iter}, loss: {avg_loss:.4f}, lr: {now_lr:.6f}'
            print(log_info)
            logger.info(log_info)
            if writer:
                writer.add_scalar('train_loss', avg_loss, global_step=step)
    
    scheduler.step()
    return step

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
            img, msk = data
            img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()

            out = model(img)
            loss = criterion(out, msk)

            loss_list.append(loss.item())
            gts.append(msk.squeeze(1).cpu().detach().numpy())
            if type(out) is tuple:
                out = out[0]
            out = out.squeeze(1).cpu().detach().numpy()
            preds.append(out)

    if epoch % config.val_interval == 0:
        preds = np.array(preds).reshape(-1)
        gts = np.array(gts).reshape(-1)

        y_pre = np.where(preds >= config.threshold, 1, 0)
        y_true = np.where(gts >= 0.5, 1, 0)

        confusion = confusion_matrix(y_true, y_pre)
        TN, FP, FN, TP = confusion[0, 0], confusion[0, 1], confusion[1, 0], confusion[1, 1]

        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

        log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}, miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
                specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

    else:
        log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}'
        print(log_info)
        logger.info(log_info)

    return np.mean(loss_list)


def test_one_epoch(test_loader,
                   model,
                   criterion,
                   logger,
                   config,
                   dataset_name='test',
                   test_data_name=None):
    model.eval()
    preds = []
    gts = []
    loss_list = []

    # Per-sample metrics
    dice_scores = []
    iou_scores = []
    hd95_scores = []

    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            img, msk = data
            img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()

            out = model(img)
            loss = criterion(out, msk)
            loss_list.append(loss.item())

            msk_np = msk.squeeze(1).cpu().detach().numpy()
            if type(out) is tuple:
                out = out[0]
            out_np = out.squeeze(1).cpu().detach().numpy()

            gts.append(msk_np)
            preds.append(out_np)

            # Calculate per-sample metrics
            for j in range(out_np.shape[0]):
                pred_sample = out_np[j]
                gt_sample = msk_np[j]

                # Calculate Dice
                dice = calculate_dice(pred_sample, gt_sample)
                dice_scores.append(dice)

                # Calculate IoU
                iou = calculate_iou(pred_sample, gt_sample)
                iou_scores.append(iou)

                # Calculate HD95
                hd95 = calculate_hd95(pred_sample, gt_sample)
                hd95_scores.append(hd95)

            if i % config.save_interval == 0:
                save_imgs(img, msk_np, out_np, i,
                          config.work_dir + 'outputs/',
                          config.datasets,
                          config.threshold,
                          test_data_name=test_data_name)

    # Calculate overall metrics
    preds_all = np.concatenate(preds, axis=0).reshape(-1)
    gts_all = np.concatenate(gts, axis=0).reshape(-1)

    y_pre = np.where(preds_all >= config.threshold, 1, 0)
    y_true = np.where(gts_all >= 0.5, 1, 0)

    confusion = confusion_matrix(y_true, y_pre)
    TN, FP, FN, TP = confusion[0, 0], confusion[0, 1], confusion[1, 0], confusion[1, 1]

    accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
    sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
    specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
    f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
    miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

    # Calculate average per-sample metrics
    mean_dice = np.mean(dice_scores)
    mean_iou = np.mean(iou_scores)
    mean_hd95 = np.mean(hd95_scores)

    # Create metrics summary
    metrics_summary = f"""
{'=' * 60}
{dataset_name.upper()} SET EVALUATION
{'=' * 60}
Loss: {np.mean(loss_list):.4f}
{'=' * 60}
Segmentation Metrics:
- Dice Coefficient (F1): {f1_or_dsc:.4f}
- IoU (Jaccard): {miou:.4f}
- Accuracy: {accuracy:.4f}
- Sensitivity (Recall): {sensitivity:.4f}
- Specificity: {specificity:.4f}
{'=' * 60}
Per-sample Average Metrics:
- Mean Dice: {mean_dice:.4f}
- Mean IoU: {mean_iou:.4f}
- Mean HD95: {mean_hd95:.4f}
{'=' * 60}
Confusion Matrix:
{confusion}
{'=' * 60}
    """

    print(metrics_summary)
    logger.info(metrics_summary)

    # Save metrics to file
    metrics_file = os.path.join(config.work_dir, f'{dataset_name}_metrics.txt')
    with open(metrics_file, 'w') as f:
        f.write(metrics_summary)

    logger.info(f"Metrics saved to {metrics_file}")

    # Return metrics dictionary
    metrics_dict = {
        'loss': np.mean(loss_list),
        'dice': f1_or_dsc,
        'iou': miou,
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'mean_dice': mean_dice,
        'mean_iou': mean_iou,
        'mean_hd95': mean_hd95,
        'confusion_matrix': confusion
    }

    return metrics_dict