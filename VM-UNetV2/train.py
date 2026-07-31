import torch
from torch.utils.data import DataLoader
import timm
from mydatasets.isic_datasets import NPY_datasets, Polyp_datasets, Isic_datasets
from tensorboardX import SummaryWriter
from models.vmunet.vmunet_v2 import VMUNetV2

from engine import *
import os
import sys

from utils import *
from configs.config_setting_v2 import setting_config

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import random
from tqdm import tqdm

print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch.cuda.is_available() =", torch.cuda.is_available())


DATASET_DISPLAY_NAMES = {
    'isic2016': 'ISIC 2016',
    'isic2017': 'ISIC 2017',
    'isic2018': 'ISIC 2018',
}


def get_predictions(test_loader, model, threshold):
    """
    Run inference on the entire test set and return binary predictions and ground truths.
    """
    model.eval()
    preds = []
    gts = []
    with torch.no_grad():
        for data in tqdm(test_loader, desc="Running inference"):
            img, msk = data
            img = img.cuda(non_blocking=True).float()
            out = model(img)
            if type(out) is tuple:
                out = out[0]
            out = out.squeeze(1).cpu().detach().numpy()
            msk = msk.squeeze(1).cpu().detach().numpy()
            pred_binary = (out >= threshold).astype(np.uint8)
            gt_binary = (msk >= 0.5).astype(np.uint8)
            preds.append(pred_binary)
            gts.append(gt_binary)
    return preds, gts


def bootstrap_evaluate(preds, gts, seeds, threshold):
    """
    Perform bootstrap resampling on the stored predictions/ground truths.
    Returns a dict of metric -> (mean, std) over the bootstrap samples.
    """
    N = len(preds)
    # Precompute per-image metrics for all images
    dice_all = []
    iou_all = []
    hd95_all = []
    for i in range(N):
        dice_all.append(calculate_dice(preds[i], gts[i]))
        iou_all.append(calculate_iou(preds[i], gts[i]))
        hd95_all.append(calculate_hd95(preds[i], gts[i]))

    metric_arrays = {
        'Dice': [],
        'IoU': [],
        'HD95': [],
        'Accuracy': [],
        'Precision': [],
        'Recall': [],
        'Specificity': []
    }

    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        # Bootstrap indices (with replacement)
        indices = np.random.choice(N, size=N, replace=True)

        TP_total = 0
        FP_total = 0
        FN_total = 0
        TN_total = 0
        dice_sum = 0.0
        iou_sum = 0.0
        hd95_sum = 0.0

        for idx in indices:
            pred = preds[idx]
            gt = gts[idx]
            TP = np.sum((pred == 1) & (gt == 1))
            FP = np.sum((pred == 1) & (gt == 0))
            FN = np.sum((pred == 0) & (gt == 1))
            TN = np.sum((pred == 0) & (gt == 0))
            TP_total += TP
            FP_total += FP
            FN_total += FN
            TN_total += TN
            dice_sum += dice_all[idx]
            iou_sum += iou_all[idx]
            hd95_sum += hd95_all[idx]

        total = TP_total + FP_total + FN_total + TN_total
        accuracy = (TP_total + TN_total) / total if total > 0 else 0.0
        precision = TP_total / (TP_total + FP_total) if (TP_total + FP_total) > 0 else 0.0
        recall = TP_total / (TP_total + FN_total) if (TP_total + FN_total) > 0 else 0.0
        specificity = TN_total / (TN_total + FP_total) if (TN_total + FP_total) > 0 else 0.0

        metric_arrays['Dice'].append(dice_sum / N)
        metric_arrays['IoU'].append(iou_sum / N)
        metric_arrays['HD95'].append(hd95_sum / N)
        metric_arrays['Accuracy'].append(accuracy)
        metric_arrays['Precision'].append(precision)
        metric_arrays['Recall'].append(recall)
        metric_arrays['Specificity'].append(specificity)

    results = {}
    for metric, values in metric_arrays.items():
        results[metric] = (np.mean(values), np.std(values, ddof=1))  # sample std
    return results


def main(config):

    print('#----------Creating logger----------#')
    print(f"Active dataset: config.datasets = '{config.datasets}'  (data_path = {config.data_path})")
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
    torch.cuda.empty_cache()

    print('#----------Preparing dataset----------#')
    # Training set
    train_dataset = Isic_datasets(config.data_path, config, split='train')
    train_loader = DataLoader(train_dataset,
                              batch_size=config.batch_size, 
                              shuffle=True,
                              pin_memory=True,
                              num_workers=config.num_workers)
    
    # Validation set (used for model selection during training)
    val_dataset = Isic_datasets(config.data_path, config, split='val')
    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            pin_memory=True, 
                            num_workers=config.num_workers,
                            drop_last=True)
    
    # Test set (used only for final bootstrapped evaluation)
    test_dataset = Isic_datasets(config.data_path, config, split='test')
    test_loader = DataLoader(test_dataset,
                             batch_size=1,
                             shuffle=False,
                             pin_memory=True, 
                             num_workers=config.num_workers,
                             drop_last=True)

    print('#----------Preparing Model----------#')
    model_cfg = config.model_config
    if config.network == 'vmunet-v2':
        model = VMUNetV2(
            num_classes=model_cfg['num_classes'],
            input_channels=model_cfg['input_channels'],
            depths=model_cfg['depths'],
            depths_decoder=model_cfg['depths_decoder'],
            drop_path_rate=model_cfg['drop_path_rate'],
            load_ckpt_path=model_cfg['load_ckpt_path'],
            deep_supervision = model_cfg['deep_supervision'],
        )
        model.load_from()
        
    else: raise Exception('network in not right!')
    model = model.cuda()

    print('#----------Preparing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)

    print('#----------Set other params----------#')
    min_loss = 999
    start_epoch = 1
    min_epoch = 1

    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        min_loss, min_epoch, loss = checkpoint['min_loss'], checkpoint['min_epoch'], checkpoint['loss']

        log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}'
        logger.info(log_info)

    step = 0
    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):

        torch.cuda.empty_cache()

        step = train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            step,
            logger,
            config,
            writer
        )

        # Validate on the validation set after each epoch
        loss = val_one_epoch(
            val_loader,
            model,
            criterion,
            epoch,
            logger,
            config,
            val_data_name='val'
        )

        # Save best model based on validation loss
        if loss < min_loss:
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
            min_loss = loss
            min_epoch = epoch

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth')) 

    # =================== BOOTSTRAPPED EVALUATION ON TEST SET ===================
    if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
        print('#----------Bootstrapped Evaluation on Test Set----------#')
        best_weight = torch.load(config.work_dir + 'checkpoints/best.pth', map_location=torch.device('cpu'))
        model.load_state_dict(best_weight)
        model.eval()

        # Use the seeds from config
        bootstrap_seeds = config.bootstrap_seeds

        # Get all predictions and ground truths from the test set (inference once)
        preds_all, gts_all = get_predictions(test_loader, model, config.threshold)
        
        # Bootstrap to get mean ± std
        metrics_mean_std = bootstrap_evaluate(preds_all, gts_all, bootstrap_seeds, config.threshold)

        # Log results
        dataset_display = DATASET_DISPLAY_NAMES.get(config.datasets, config.datasets)
        log_info = f"Bootstrapped results on {dataset_display} test set:"
        print(log_info)
        logger.info(log_info)
        for metric, (mean, std) in metrics_mean_std.items():
            log_info = f"{metric}: {mean:.4f} ± {std:.4f}"
            print(log_info)
            logger.info(log_info)

        # Save to file
        with open(os.path.join(config.work_dir, 'mean_std_metrics.txt'), 'w') as f:
            f.write(f"{dataset_display} Test Set (bootstrap mean ± std over 5 seeds)\n")
            for metric, (mean, std) in metrics_mean_std.items():
                f.write(f"{metric}: {mean:.4f} ± {std:.4f}\n")

        # Rename the best checkpoint
        os.rename(
            os.path.join(checkpoint_dir, 'best.pth'),
            os.path.join(checkpoint_dir, f'best-epoch{min_epoch}-loss{min_loss:.4f}.pth')
        )


if __name__ == '__main__':
    config = setting_config
    main(config)