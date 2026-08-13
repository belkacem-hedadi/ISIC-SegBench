"""Single-pass evaluation on one dataset folder. For resampled mean+-std metrics
(matching the Spatial-Mamba / MambaVision bootstrap scripts), use
bootstrap_test_tcsaformer.py instead - this one is for a quick check.
"""
import logging
import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import platform
import pathlib

plt = platform.system()
if plt != 'Windows':
    pathlib.WindowsPath = pathlib.PosixPath
import numpy as np
import torch
from torch.autograd import Variable
import torch.nn as nn
from loader import binary_class
import albumentations as A
from albumentations.pytorch import ToTensorV2
import argparse
import time
import cv2
from TCSAFormer.TCSAFormer import TCSAFormer
from log import logging_save


class IoU(nn.Module):
    def forward(self, inputs, targets, smooth=1):
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        total = (inputs + targets).sum()
        union = total - intersection
        return (intersection + smooth) / (union + smooth)


class Dice(nn.Module):
    def forward(self, inputs, targets, smooth=1):
        intersection = (inputs * targets).sum()
        return (2. * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)


class Accuracy(nn.Module):
    """Binary pixel accuracy. Replaces pytorch_lightning.metrics.Accuracy, which was
    removed from pytorch_lightning years ago (moved to the separate torchmetrics
    package, with a different constructor API) - the original import here would fail
    on any current install.
    """
    def forward(self, inputs, targets):
        return (inputs == targets).float().mean()


class Precision(nn.Module):
    """Binary precision, replacing pytorch_lightning.metrics.Precision (see Accuracy above)."""
    def forward(self, inputs, targets, smooth=1e-7):
        tp = (inputs * targets).sum()
        fp = (inputs * (1 - targets)).sum()
        return (tp + smooth) / (tp + fp + smooth)


class Recall(nn.Module):
    """Binary recall, replacing pytorch_lightning.metrics.Recall (see Accuracy above)."""
    def forward(self, inputs, targets, smooth=1e-7):
        tp = (inputs * targets).sum()
        fn = ((1 - inputs) * targets).sum()
        return (tp + smooth) / (tp + fn + smooth)


class F1(nn.Module):
    """Binary F1, replacing pytorch_lightning.metrics.F1 (see Accuracy above)."""
    def __init__(self):
        super(F1, self).__init__()
        self._precision = Precision()
        self._recall = Recall()

    def forward(self, inputs, targets, smooth=1e-7):
        p = self._precision(inputs, targets, smooth)
        r = self._recall(inputs, targets, smooth)
        return 2 * p * r / (p + r + smooth)


def get_transform():
    return A.Compose(
        [
            A.Resize(256, 256),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, help='.../test, from prepare_isic.py')
    parser.add_argument('--model', type=str, required=True, help='the path of model')
    parser.add_argument('--save_path', type=str, required=True, help='save test result')
    parser.add_argument('--debug', default=False, type=bool, help='save resized inputs and predicted/ground-truth masks to debug/')
    args = parser.parse_args()
    os.makedirs(args.save_path, exist_ok=True)
    logging_save(args.save_path, 'test')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_files = sorted(os.listdir(os.path.join(args.dataset, 'images')))
    print(len(test_files))
    test_dataset = binary_class(args.dataset, test_files, get_transform())
    model_ft = TCSAFormer()
    model_w = torch.load(args.model, map_location=device)
    model_ft.load_state_dict(model_w)
    model = model_ft.to(device)
    acc_eval = Accuracy()
    pre_eval = Precision()
    dice_eval = Dice()
    recall_eval = Recall()
    f1_eval = F1()
    iou_eval = IoU()
    iou_score, acc_score, pre_score, recall_score, f1_score, dice_score = [], [], [], [], [], []
    time_cost = []
    since = time.time()

    if args.debug:
        os.makedirs('debug/', exist_ok=True)
        for image_id in test_files:
            img = cv2.imread(os.path.join(args.dataset, 'images', image_id))
            img = cv2.resize(img, (256, 256))
            img_id = list(image_id.split('.'))[0]
            cv2.imwrite(f'debug/{img_id}.png', img)

    model.eval()
    with torch.no_grad():
        for img, mask, img_id in test_dataset:
            img = Variable(torch.unsqueeze(img, dim=0).float(), requires_grad=False).to(device)
            mask = Variable(torch.unsqueeze(mask, dim=0).float(), requires_grad=False).to(device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.time()
            pred = model(img)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.time()
            time_cost.append(end - start)
            pred = torch.sigmoid(pred)
            pred[pred >= 0.5] = 1
            pred[pred < 0.5] = 0
            pred_draw = pred.clone().detach()
            mask_draw = mask.clone().detach()
            if args.debug:
                img_id = list(img_id.split('.'))[0]
                img_numpy = pred_draw.cpu().detach().numpy()[0][0]
                img_numpy[img_numpy == 1] = 255
                cv2.imwrite(f'debug/{img_id}_pred.png', img_numpy)
                mask_numpy = mask_draw.cpu().detach().numpy()[0][0]
                mask_numpy[mask_numpy == 1] = 255
                cv2.imwrite(f'debug/{img_id}_gt.png', mask_numpy)
            iouscore = iou_eval(pred, mask)
            dicescore = dice_eval(pred, mask)
            pred = pred.view(-1)
            mask = mask.view(-1)
            accscore = acc_eval(pred.cpu(), mask.cpu())
            prescore = pre_eval(pred.cpu(), mask.cpu())
            recallscore = recall_eval(pred.cpu(), mask.cpu())
            f1score = f1_eval(pred.cpu(), mask.cpu())
            iou_score.append(iouscore.cpu().detach().numpy())
            dice_score.append(dicescore.cpu().detach().numpy())
            acc_score.append(accscore.cpu().detach().numpy())
            pre_score.append(prescore.cpu().detach().numpy())
            recall_score.append(recallscore.cpu().detach().numpy())
            f1_score.append(f1score.cpu().detach().numpy())
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    time_elapsed = time.time() - since
    logging.info('Evaluation complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    logging.info('FPS: {:.2f}'.format(1.0 / (sum(time_cost) / len(time_cost))))
    logging.info('mean IoU: %.4f, %.4f', np.mean(iou_score), np.std(iou_score))
    logging.info('mean dice: %.4f, %.4f', np.mean(dice_score), np.std(dice_score))
    logging.info('mean accuracy: %.4f, %.4f', np.mean(acc_score), np.std(acc_score))
    logging.info('mean precision: %.4f, %.4f', np.mean(pre_score), np.std(pre_score))
    logging.info('mean recall: %.4f, %.4f', np.mean(recall_score), np.std(recall_score))
    logging.info('mean F1-score: %.4f, %.4f', np.mean(f1_score), np.std(f1_score))
