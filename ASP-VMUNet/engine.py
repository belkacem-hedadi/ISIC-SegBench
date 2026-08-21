import numpy as np
from tqdm import tqdm
import torch
from sklearn.metrics import confusion_matrix
from utils import save_imgs
import os
import json
from medpy import metric

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def train_one_epoch(train_loader,
                    model,
                    criterion, 
                    optimizer, 
                    scheduler,
                    epoch, 
                    step,
                    logger, 
                    config,
                    writer,
                    if_deep=None):
    '''
    train model for one epoch
    '''
    # switch to train mode
    model.train() 
 
    loss_list = []

    for iter, data in enumerate(train_loader):
        step += iter
        optimizer.zero_grad()
        images, targets = data

        if device == 'cuda':
            images, targets = images.cuda(non_blocking=True).float(), targets.cuda(non_blocking=True).float()
        else:
            images, targets = images.to(device).float(), targets.to(device).float()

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


def val_one_epoch(test_loader,
                    model,
                    criterion, 
                    epoch, 
                    logger,
                    config,
                    val_data_name=None):
    # switch to evaluate mode
    model.eval()
    preds = []
    gts = []
    loss_list = []
    with torch.no_grad():
        for data in tqdm(test_loader):
            img, msk = data
            if device == 'cuda':
                img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()
            else:
                img, msk = img.to(device).float(), msk.to(device).float()
            out = model(img)
                   
            loss = criterion(out, msk)

            loss_list.append(loss.item())
            gts.append(msk.squeeze(1).cpu().detach().numpy())
            if type(out) is tuple:
                out = out[1]
            out = out.squeeze(1).cpu().detach().numpy()
            preds.append(out) 

    preds = np.array(preds).reshape(-1)
    gts = np.array(gts).reshape(-1)

    y_pre = np.where(preds>=config.threshold, 1, 0)
    y_true = np.where(gts>=0.5, 1, 0)

    confusion = confusion_matrix(y_true, y_pre)
    TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1] 

    accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
    sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
    specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
    f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
    miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

    if epoch % config.val_interval == 0:
        if val_data_name is not None:
            log_info = f'val_datasets_name: {val_data_name}'
            print(log_info)
            logger.info(log_info)
        log_info = f' val epoch: {epoch}, loss: {np.mean(loss_list):.4f}, miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
                specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

    else:
        log_info = f' val epoch: {epoch}, loss: {np.mean(loss_list):.4f}'
        print(log_info)
        logger.info(log_info)
    
    return np.mean(loss_list), f1_or_dsc


def test_one_epoch(test_loader,
                    model,
                    criterion,
                    logger,
                    config,
                    test_data_name=None):
    # switch to evaluate mode
    model.eval()
    preds = []
    gts = []
    loss_list = []
    log_info = ""  # initialize
    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            img, msk = data

            if device == 'cuda':
                img, msk = img.cuda(non_blocking=True).float(), msk.cuda(non_blocking=True).float()
            else:
                img, msk = img.to(device).float(), msk.to(device).float()

            out = model(img)
            loss = criterion(out, msk)

            loss_list.append(loss.item())
            msk = msk.squeeze(1).cpu().detach().numpy()
            gts.append(msk)
            if type(out) is tuple:
                out = out[1]
            out = out.squeeze(1).cpu().detach().numpy()
            preds.append(out) 
            if i % config.save_interval == 0:
                # Fix save path using os.path.join
                save_dir = os.path.join(config.work_dir, 'outputs')
                os.makedirs(save_dir, exist_ok=True)
                save_path = save_dir + '/'
                save_imgs(img, msk, out, i, save_path, config.datasets, config.threshold, test_data_name=test_data_name)

        preds = np.array(preds).reshape(-1)
        gts = np.array(gts).reshape(-1)

        y_pre = np.where(preds>=config.threshold, 1, 0)
        y_true = np.where(gts>=0.5, 1, 0)

        confusion = confusion_matrix(y_true, y_pre)
        TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1] 

        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

        if test_data_name is not None:
            log_info = f'test_datasets_name: {test_data_name}'
            print(log_info)
            logger.info(log_info)
        log_info = f'test of best model, loss: {np.mean(loss_list):.4f},miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
                specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

    return np.mean(loss_list), log_info


def bootstrap_evaluate(test_dataset, model, config, logger, seeds=[42, 123, 456, 789, 2024],
                       output_dir=None, threshold=0.5):
    """
    Perform bootstrap resampling on the test dataset and compute mean ± std for multiple metrics.
    Assumes test_dataset is a PyTorch Dataset (not DataLoader) that returns (image, mask).
    """
    model.eval()
    device = next(model.parameters()).device
    num_samples = len(test_dataset)
    if output_dir is None:
        output_dir = config.work_dir
    os.makedirs(output_dir, exist_ok=True)

    # We'll store results per seed
    all_results = {}

    for seed in seeds:
        logger.info(f"Bootstrap seed {seed}")
        rng = np.random.default_rng(seed)
        indices = rng.choice(num_samples, size=num_samples, replace=True)
        # Collect per-image metrics
        dice_list = []
        iou_list = []
        hd95_list = []
        acc_list = []
        prec_list = []
        rec_list = []
        spec_list = []

        with torch.no_grad():
            for idx in indices:
                img, msk = test_dataset[idx]
                # Add batch dimension
                img = img.unsqueeze(0).to(device)
                msk = msk.squeeze(0).cpu().numpy()  # shape (H, W)
                # Predict
                out = model(img)
                if isinstance(out, tuple):
                    out = out[1]  # if deep supervision returns tuple, take main output
                pred = out.squeeze(0).squeeze(0).cpu().numpy()  # (H, W)
                pred_bin = (pred >= threshold).astype(np.uint8)
                gt_bin = (msk >= 0.5).astype(np.uint8)

                # Compute metrics per image
                # Dice and HD95 using medpy
                if pred_bin.sum() > 0 or gt_bin.sum() > 0:
                    dice = metric.binary.dc(pred_bin, gt_bin)
                    hd95 = metric.binary.hd95(pred_bin, gt_bin)
                else:
                    dice = 0.0
                    hd95 = 0.0
                # IoU
                intersection = np.logical_and(pred_bin, gt_bin).sum()
                union = np.logical_or(pred_bin, gt_bin).sum()
                iou = intersection / union if union > 0 else 0.0
                # Accuracy, Precision, Recall, Specificity
                TP = np.logical_and(pred_bin, gt_bin).sum()
                FP = np.logical_and(pred_bin, np.logical_not(gt_bin)).sum()
                FN = np.logical_and(np.logical_not(pred_bin), gt_bin).sum()
                TN = np.logical_and(np.logical_not(pred_bin), np.logical_not(gt_bin)).sum()
                total = TP + FP + FN + TN
                acc = (TP + TN) / total if total > 0 else 0.0
                prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
                rec = TP / (TP + FN) if (TP + FN) > 0 else 0.0
                spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0

                dice_list.append(dice)
                iou_list.append(iou)
                hd95_list.append(hd95)
                acc_list.append(acc)
                prec_list.append(prec)
                rec_list.append(rec)
                spec_list.append(spec)

        # Average over bootstrap sample
        avg_metrics = {
            'Dice': np.mean(dice_list),
            'mIoU': np.mean(iou_list),
            'HD95': np.mean(hd95_list),
            'Accuracy': np.mean(acc_list),
            'Precision': np.mean(prec_list),
            'Recall': np.mean(rec_list),
            'Specificity': np.mean(spec_list)
        }
        all_results[seed] = avg_metrics
        logger.info(f"Seed {seed}: Dice={avg_metrics['Dice']:.4f}, mIoU={avg_metrics['mIoU']:.4f}, HD95={avg_metrics['HD95']:.4f}")

    # Aggregate across seeds: compute mean and std (sample std, ddof=1)
    metric_names = ['Dice', 'mIoU', 'HD95', 'Accuracy', 'Precision', 'Recall', 'Specificity']
    final_stats = {}
    for m in metric_names:
        values = [all_results[s][m] for s in seeds]
        final_stats[m] = {
            'mean': np.mean(values),
            'std': np.std(values, ddof=1)
        }

    # Save individual results
    results_path = os.path.join(output_dir, 'bootstrap_individual.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Save mean_std_metrics.txt
    txt_path = os.path.join(output_dir, 'mean_std_metrics.txt')
    with open(txt_path, 'w') as f:
        f.write("Bootstrap Inference Results\n")
        f.write("===========================\n\n")
        f.write(f"Number of bootstrap runs: {len(seeds)}\n")
        f.write(f"Seeds: {seeds}\n")
        f.write(f"Bootstrap sample size: {num_samples}\n\n")
        f.write("Individual Bootstrap Results\n")
        f.write("============================\n\n")
        for seed in seeds:
            f.write(f"Seed {seed}:\n")
            for m in metric_names:
                f.write(f"  {m}: {all_results[seed][m]:.6f}\n")
            f.write("\n")
        f.write("\nFinal Mean ± Sample Standard Deviation\n")
        f.write("======================================\n\n")
        for m in metric_names:
            mean_val = final_stats[m]['mean']
            std_val = final_stats[m]['std']
            f.write(f"{m:12s}: {mean_val:.6f} ± {std_val:.6f}\n")

    # Also print to console
    print("\n" + "="*50)
    print("FINAL BOOTSTRAP TEST RESULTS")
    print("="*50)
    for m in metric_names:
        mean_val = final_stats[m]['mean']
        std_val = final_stats[m]['std']
        print(f"{m:12s}: {mean_val:.6f} ± {std_val:.6f}")
    print(f"\nSeeds: {seeds}")
    print(f"Bootstrap runs: {len(seeds)}")
    print(f"Bootstrap sample size: {num_samples}")
    print("="*50 + "\n")

    logger.info(f"Bootstrap results saved to {txt_path}")
    return final_stats, all_results