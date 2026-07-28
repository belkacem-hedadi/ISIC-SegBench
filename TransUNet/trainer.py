import logging
import os
import random
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import DiceLoss
from torchvision import transforms

def trainer_segmentation(args, model, snapshot_path):
    if args.dataset == 'ISIC2016':
        from datasets.dataset_isic2016 import ISIC2016_dataset as ISICDataset, RandomGenerator, ValGenerator
    elif args.dataset == 'ISIC2017':
        from datasets.dataset_isic2017 import ISIC2017_dataset as ISICDataset, RandomGenerator, ValGenerator
    elif args.dataset == 'ISIC2018':
        from datasets.dataset_isic2018 import ISIC2018_dataset as ISICDataset, RandomGenerator, ValGenerator
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    
    # Training dataset
    db_train = ISICDataset(base_dir=args.root_path, split="train",
                            transform=transforms.Compose(
                                [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    print("The length of train set is: {}".format(len(db_train)))
    
    # Validation dataset
    db_val = ISICDataset(base_dir=args.root_path, split="val",
                          transform=transforms.Compose(
                              [ValGenerator(output_size=[args.img_size, args.img_size])]))
    print("The length of validation set is: {}".format(len(db_val)))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    # Use num_workers from args, default to 8 if not specified
    num_workers_train = getattr(args, 'num_workers', 8)
    num_workers_val = max(1, num_workers_train // 2)  # Use half for validation
    print(f"Using {num_workers_train} workers for training and {num_workers_val} workers for validation")
    
    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, 
                             num_workers=num_workers_train, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    valloader = DataLoader(db_val, batch_size=1, shuffle=False, 
                           num_workers=num_workers_val, pin_memory=True)

    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    writer = SummaryWriter(snapshot_path + '/log')
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    logging.info(f"Using {num_workers_train} workers for training data loading")
    
    best_dice = 0.0
    iterator = tqdm(range(max_epoch), ncols=100)
    
    # Metric calculation functions
    def calculate_dice(pred, target):
        smooth = 1e-5
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)
        intersection = (pred_flat * target_flat).sum()
        dice = (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
        return dice

    def calculate_iou(pred, target):
        smooth = 1e-5
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum() - intersection
        iou = (intersection + smooth) / (union + smooth)
        return iou

    def calculate_precision(pred, target):
        smooth = 1e-5
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)
        true_positive = (pred_flat * target_flat).sum()
        false_positive = (pred_flat * (1 - target_flat)).sum()
        precision = (true_positive + smooth) / (true_positive + false_positive + smooth)
        return precision

    def calculate_recall(pred, target):
        smooth = 1e-5
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)
        true_positive = (pred_flat * target_flat).sum()
        false_negative = ((1 - pred_flat) * target_flat).sum()
        recall = (true_positive + smooth) / (true_positive + false_negative + smooth)
        return recall

    def calculate_specificity(pred, target):
        smooth = 1e-5
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)
        true_negative = ((1 - pred_flat) * (1 - target_flat)).sum()
        false_positive = (pred_flat * (1 - target_flat)).sum()
        specificity = (true_negative + smooth) / (true_negative + false_positive + smooth)
        return specificity

    def calculate_accuracy(pred, target):
        smooth = 1e-5
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)
        correct = (pred_flat == target_flat).sum()
        total = pred_flat.numel()
        accuracy = (correct + smooth) / (total + smooth)
        return accuracy

    def calculate_hd95(pred, target):
        try:
            from medpy.metric.binary import hd95
            pred_np = pred.cpu().numpy().astype(bool)
            target_np = target.cpu().numpy().astype(bool)
            if np.sum(pred_np) == 0 or np.sum(target_np) == 0:
                return 0.0
            return hd95(pred_np, target_np)
        except ImportError:
            return 0.0

    for epoch_num in iterator:
        # Training phase
        model.train()
        epoch_loss = 0.0
        epoch_ce_loss = 0.0
        epoch_dice_loss = 0.0
        
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
            outputs = model(image_batch)
            loss_ce = ce_loss(outputs, label_batch[:].long())
            loss_dice = dice_loss(outputs, label_batch, softmax=True)
            loss = 0.5 * loss_ce + 0.5 * loss_dice
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_ce_loss += loss_ce.item()
            epoch_dice_loss += loss_dice.item()
            
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)
            writer.add_scalar('info/loss_dice', loss_dice, iter_num)

            if iter_num % 20 == 0:
                image = image_batch[1, 0:1, :, :]
                image = (image - image.min()) / (image.max() - image.min())
                writer.add_image('train/Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(outputs, dim=1), dim=1, keepdim=True)
                writer.add_image('train/Prediction', outputs[1, ...] * 50, iter_num)
                labs = label_batch[1, ...].unsqueeze(0) * 50
                writer.add_image('train/GroundTruth', labs, iter_num)

        # Log training loss for the epoch
        avg_train_loss = epoch_loss / len(trainloader)
        avg_ce_loss = epoch_ce_loss / len(trainloader)
        avg_dice_loss = epoch_dice_loss / len(trainloader)
        
        logging.info('Epoch %d Training - Loss: %.4f, CE: %.4f, Dice: %.4f' % 
                    (epoch_num, avg_train_loss, avg_ce_loss, avg_dice_loss))

        # Validation phase
        model.eval()
        val_metrics = {
            'dice': [], 'iou': [], 'hd95': [], 'accuracy': [],
            'precision': [], 'recall': [], 'specificity': []
        }
        
        with torch.no_grad():
            for i_batch, sampled_batch in enumerate(valloader):
                image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
                image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
                outputs = model(image_batch)
                
                # Convert to binary predictions
                preds = torch.argmax(torch.softmax(outputs, dim=1), dim=1)
                
                # Calculate all metrics for this batch
                dice_score = calculate_dice(preds, label_batch)
                iou_score = calculate_iou(preds, label_batch)
                hd95_score = calculate_hd95(preds, label_batch)
                accuracy_score = calculate_accuracy(preds, label_batch)
                precision_score = calculate_precision(preds, label_batch)
                recall_score = calculate_recall(preds, label_batch)
                specificity_score = calculate_specificity(preds, label_batch)
                
                val_metrics['dice'].append(dice_score.item())
                val_metrics['iou'].append(iou_score.item())
                val_metrics['hd95'].append(hd95_score)
                val_metrics['accuracy'].append(accuracy_score.item())
                val_metrics['precision'].append(precision_score.item())
                val_metrics['recall'].append(recall_score.item())
                val_metrics['specificity'].append(specificity_score.item())

        # Calculate average validation metrics
        avg_dice = np.mean(val_metrics['dice'])
        avg_iou = np.mean(val_metrics['iou'])
        avg_hd95 = np.mean(val_metrics['hd95'])
        avg_accuracy = np.mean(val_metrics['accuracy'])
        avg_precision = np.mean(val_metrics['precision'])
        avg_recall = np.mean(val_metrics['recall'])
        avg_specificity = np.mean(val_metrics['specificity'])
        
        # Log validation metrics
        logging.info('Epoch %d Validation Metrics:' % epoch_num)
        logging.info('  Dice: %.4f, IoU: %.4f, HD95: %.4f' % (avg_dice, avg_iou, avg_hd95))
        logging.info('  Accuracy: %.4f, Precision: %.4f, Recall: %.4f, Specificity: %.4f' % 
                    (avg_accuracy, avg_precision, avg_recall, avg_specificity))
        
        # Update progress bar with validation metrics
        iterator.set_postfix({
            'Train_Loss': f'{avg_train_loss:.4f}',
            'Val_Dice': f'{avg_dice:.4f}',
            'Val_IoU': f'{avg_iou:.4f}',
            'Val_HD95': f'{avg_hd95:.4f}'
        })
        
        # Tensorboard logging
        writer.add_scalar('info/val_dice', avg_dice, epoch_num)
        writer.add_scalar('info/val_iou', avg_iou, epoch_num)
        writer.add_scalar('info/val_hd95', avg_hd95, epoch_num)
        writer.add_scalar('info/val_accuracy', avg_accuracy, epoch_num)
        writer.add_scalar('info/val_precision', avg_precision, epoch_num)
        writer.add_scalar('info/val_recall', avg_recall, epoch_num)
        writer.add_scalar('info/val_specificity', avg_specificity, epoch_num)
        
        # Save best model based on Dice score
        if avg_dice > best_dice:
            best_dice = avg_dice
            save_mode_path = os.path.join(snapshot_path, 'best_model.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info(">>> Save best model to {} with Dice: {:.4f}".format(save_mode_path, best_dice))

        # Save checkpoint every 50 epochs
        save_interval = 50
        if (epoch_num + 1) % save_interval == 0:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("Save model to {}".format(save_mode_path))

        # Save final model
        if epoch_num >= max_epoch - 1:
            save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("Save final model to {}".format(save_mode_path))
            iterator.close()
            break

    writer.close()
    logging.info(">>> Training Completed! Best Validation Dice: {:.4f}".format(best_dice))
    return "Training Finished!"