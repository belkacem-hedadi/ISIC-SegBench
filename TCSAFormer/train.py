import torch

from log import logging_save
import os
import logging
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import platform
import pathlib
plt = platform.system()
if plt != 'Windows':
    pathlib.WindowsPath = pathlib.PosixPath
from torch.autograd import Variable
from torch import optim
import random
import time
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.optim import lr_scheduler
import argparse
import os
from loader import binary_class
from loss import *

from TCSAFormer.TCSAFormer import TCSAFormer


def get_train_transform():
    return A.Compose(
        [
            A.Resize(256, 256),
            A.HorizontalFlip(p=0.25),
            A.VerticalFlip(p=0.25),
            A.ShiftScaleRotate(shift_limit=0, p=0.25),
            A.CoarseDropout(),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])


def get_valid_transform():
    return A.Compose(
        [
            A.Resize(256, 256),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])


def train_model(model, criterion, save_path, optimizer, scheduler, num_epochs=5):
    since = time.time()

    Loss_list = {'train': [], 'valid': []}
    Accuracy_list = {'train': [], 'valid': []}

    best_model_wts = model.state_dict()
    best_loss = float('inf')
    counter = 0

    for epoch in range(num_epochs):
        logging.info('Epoch {}/{}'.format(epoch, num_epochs - 1))
        logging.info('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train(True)
            else:
                model.train(False)

            running_loss = []
            running_corrects = []

            # Iterate over data
            for inputs, labels, image_id in dataloaders[phase]:
                # wrap them in Variable
                if torch.cuda.is_available():
                    inputs = Variable(inputs.cuda())
                    labels = Variable(labels.cuda())
                else:
                    inputs, labels = Variable(inputs), Variable(labels)

                # zero the parameter gradients
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                score = accuracy_metric(outputs, labels)

                if phase == 'train':
                    loss.backward()
                    optimizer.step()

                # calculate loss and IoU
                running_loss.append(loss.item())
                running_corrects.append(score.item())

            epoch_loss = np.mean(running_loss)
            epoch_acc = np.mean(running_corrects)

            logging.info('{} Loss: {:.4f} IoU: {:.4f}'.format(
                phase, epoch_loss, epoch_acc))

            Loss_list[phase].append(epoch_loss)
            Accuracy_list[phase].append(epoch_acc)

            # save parameters
            if phase == 'valid' and epoch_loss <= best_loss:
                best_loss = epoch_loss
                best_model_wts = model.state_dict()
                counter = 0
                if epoch > 0:
                    for file_name in os.listdir(save_path):
                        if file_name.endswith('.pth'):
                            os.remove(os.path.join(save_path, file_name))

                    torch.save(model.state_dict(), os.path.join(save_path, f'epoch_{epoch}_{epoch_acc}.pth'))
            elif phase == 'valid' and epoch_loss > best_loss:
                counter += 1
            if phase == 'train':
                logging.info('Current learning rate: %s', optimizer.param_groups[0]['lr'])
                scheduler.step()
        print()

    time_elapsed = time.time() - since
    logging.info('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    logging.info('Best val loss: {:.4f}'.format(best_loss))

    model.load_state_dict(best_model_wts)
    return model, Loss_list, Accuracy_list


if __name__ == '__main__':

    seed = 1234
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

    parser = argparse.ArgumentParser()

    parser.add_argument('--train_dataset', type=str, required=True, help='.../train, from prepare_isic.py')
    parser.add_argument('--val_dataset', type=str, required=True, help='.../val, from prepare_isic.py')
    parser.add_argument('--loss', default='dice', help='loss type')
    parser.add_argument('--batch', type=int, default=8, help='batch size')
    parser.add_argument('--lr', type=float, default=0.0005, help='learning rate')
    parser.add_argument('--epoch', type=int, default=200, help='epoches')
    parser.add_argument('--pretrained', type=str, default=None,
                         help='path to an ImageNet-pretrained TCSAFormer checkpoint; trains from scratch if omitted '
                              '(no public checkpoint is currently distributed for this architecture)')
    parser.add_argument('--save_path', type=str, default='save_models/TCSAFormer/isic', help='save model')
    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)
    logging_save(args.save_path, 'train')

    train_files = sorted(os.listdir(os.path.join(args.train_dataset, 'images')))
    val_files = sorted(os.listdir(os.path.join(args.val_dataset, 'images')))
    print(len(train_files))
    print(len(val_files))

    train_dataset = binary_class(args.train_dataset, train_files, get_train_transform())
    val_dataset = binary_class(args.val_dataset, val_files, get_valid_transform())

    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=args.batch, shuffle=True,
                                                drop_last=True, num_workers=8)
    val_loader = torch.utils.data.DataLoader(dataset=val_dataset, batch_size=max(1, args.batch // 4), drop_last=True, num_workers=8)

    dataloaders = {'train': train_loader, 'valid': val_loader}

    model_ft = TCSAFormer()
    model_ft.load_from(args.pretrained)

    if torch.cuda.is_available():
        model_ft = model_ft.cuda()

    # Loss, IoU and Optimizer
    if args.loss == 'ce':
        criterion = nn.BCELoss()
    if args.loss == 'dice':
        criterion = DiceLoss_binary()
    accuracy_metric = IoU_binary()
    optimizer_ft = optim.Adam(model_ft.parameters(), lr=args.lr)
    exp_lr_scheduler = lr_scheduler.CosineAnnealingLR(optimizer_ft, args.epoch, eta_min=0, last_epoch=-1, verbose=False)
    model_ft, Loss_list, Accuracy_list = train_model(model_ft, criterion, args.save_path, optimizer_ft, exp_lr_scheduler,
                                                       num_epochs=args.epoch)

    for filename in os.listdir(args.save_path):
        if filename.endswith('.pth'):
            os.remove(os.path.join(args.save_path, filename))
    torch.save(model_ft.state_dict(), os.path.join(args.save_path, 'epoch_best.pth'))
