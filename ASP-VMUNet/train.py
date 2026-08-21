"""
Train and evaluate ASP-VMUNet on ISIC 2016, 2017, or 2018.

Usage:
    python train.py --dataset isic16
    python train.py --dataset isic17
    python train.py --dataset isic18
    python train.py --dataset isic18 --config setting_config_atrousv2_ULPSR_step2_CNN_SE_SK
"""

import argparse
import copy
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np
import torch
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter

from utils import *  # get_logger, set_seed, get_optimizer, get_scheduler, log_config_info, cal_params_flops

from engine import train_one_epoch, val_one_epoch, test_one_epoch, bootstrap_evaluate
from dataset import Isic_datasets

import config as configs
from model import (
    atrous_ULPSR_basev3_CNN,
    atrous_ULP_basev3_CNN,
    atrous_ULPSR_basev3_CNN_stru2,
    atrous_ULPSR_basev3_CNN_stru18,
)

import warnings
warnings.filterwarnings("ignore")

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# default config class per dataset, matching what the original
# train_isic16.py / train_isic17.py / train_isic18.py selected at the
# bottom of the file
DEFAULT_CONFIG_BY_DATASET = {
    'isic16': 'setting_config_atrousv2_ULPSR_step222224_CNN_SE_SK_small',
    'isic17': 'setting_config_atrousv2_ULPSR_step222224_CNN_SE_SK_small',
    'isic18': 'setting_config_atrousv2_ULPSR_step222221_CNN_SE_SK_small',
}


def build_model(config):
    model_cfg = config.model_config
    if config.network == 'atrous_UL_CNN':
        print('this is for atrous UL CNN')
        model = atrous_ULPSR_basev3_CNN(
            num_classes=model_cfg['num_classes'], input_channels=model_cfg['input_channels'],
            c_list=model_cfg['c_list'], d_conv=model_cfg['d_conv'],
            split_att=model_cfg['split_att'], bridge=model_cfg['bridge'],
            if_shifted_round=model_cfg['if_shifted_round'], if_ss2d=model_cfg['if_ss2d'],
            forward_type=model_cfg['forward_type'],
            encoder_atrous_step=model_cfg['encoder_atrous_step'], decoder_atrous_step=model_cfg['decoder_atrous_step'],
            if_CNN=model_cfg['if_CNN'], if_SE=model_cfg['if_SE'], if_SK=model_cfg['if_SK'],
        )
    elif config.network == 'atrous_UL_CNN_noshift':
        print('this is for atrous UL CNN no shift')
        model = atrous_ULP_basev3_CNN(
            num_classes=model_cfg['num_classes'], input_channels=model_cfg['input_channels'],
            c_list=model_cfg['c_list'], d_conv=model_cfg['d_conv'],
            split_att=model_cfg['split_att'], bridge=model_cfg['bridge'],
            if_ss2d=model_cfg['if_ss2d'],
            forward_type=model_cfg['forward_type'],
            encoder_atrous_step=model_cfg['encoder_atrous_step'], decoder_atrous_step=model_cfg['decoder_atrous_step'],
            if_CNN=model_cfg['if_CNN'], if_SE=model_cfg['if_SE'], if_SK=model_cfg['if_SK'],
        )
    elif config.network == 'atrous_UL_CNN_stru2':
        print('this is for atrous UL CNN structure [2,2,2,2,2,2]')
        model = atrous_ULPSR_basev3_CNN_stru2(
            num_classes=model_cfg['num_classes'], input_channels=model_cfg['input_channels'],
            c_list=model_cfg['c_list'], d_conv=model_cfg['d_conv'],
            split_att=model_cfg['split_att'], bridge=model_cfg['bridge'],
            if_shifted_round=model_cfg['if_shifted_round'], if_ss2d=model_cfg['if_ss2d'],
            forward_type=model_cfg['forward_type'],
            encoder_atrous_step=model_cfg['encoder_atrous_step'], decoder_atrous_step=model_cfg['decoder_atrous_step'],
            if_CNN=model_cfg['if_CNN'], if_SE=model_cfg['if_SE'], if_SK=model_cfg['if_SK'],
        )
    elif config.network == 'atrous_UL_CNN_stru18':
        print('this is for atrous UL CNN structure [2,2,2,2,16,2]')
        model = atrous_ULPSR_basev3_CNN_stru18(
            num_classes=model_cfg['num_classes'], input_channels=model_cfg['input_channels'],
            c_list=model_cfg['c_list'], d_conv=model_cfg['d_conv'],
            split_att=model_cfg['split_att'], bridge=model_cfg['bridge'],
            if_shifted_round=model_cfg['if_shifted_round'], if_ss2d=model_cfg['if_ss2d'],
            forward_type=model_cfg['forward_type'],
            encoder_atrous_step=model_cfg['encoder_atrous_step'], decoder_atrous_step=model_cfg['decoder_atrous_step'],
            if_CNN=model_cfg['if_CNN'], if_SE=model_cfg['if_SE'], if_SK=model_cfg['if_SK'],
        )
    else:
        raise Exception('network in not right!')
    return model


def main(config, dataset_key):
    print('#----------Creating logger----------#')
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
    print(config.work_dir)

    print('#----------GPU init----------#')
    set_seed(config.seed)
    torch.cuda.empty_cache()

    print('#----------Preparing dataset----------#')
    train_dataset = Isic_datasets(config.data_path, config, split='train')
    train_loader = DataLoader(train_dataset,
                              batch_size=config.batch_size,
                              shuffle=True,
                              pin_memory=True,
                              num_workers=config.num_workers)

    val_dataset = Isic_datasets(config.data_path, config, split='val')
    val_loader = DataLoader(val_dataset,
                            batch_size=config.val_batch_size,
                            shuffle=False,
                            pin_memory=True,
                            num_workers=config.num_workers,
                            drop_last=True)

    test_dataset = Isic_datasets(config.data_path, config, split='test')
    test_loader = DataLoader(test_dataset,
                             batch_size=config.test_batch_size,
                             shuffle=False,
                             pin_memory=True,
                             num_workers=config.num_workers,
                             drop_last=False)

    print('#----------Prepareing Model----------#')
    model = build_model(config)
    model = model.to(device=device)
    cal_params_flops(copy.deepcopy(model), 256, logger)

    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)

    print('#----------Set other params----------#')
    min_loss = 999
    max_dsc = -100
    start_epoch = 1
    min_epoch = 1

    if os.path.exists(resume_model):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(resume_model, map_location=torch.device('cuda'))
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        min_loss, min_epoch, loss, max_dsc = checkpoint['min_loss'], checkpoint['min_epoch'], checkpoint['loss'], checkpoint['max_dsc']

        log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}'
        logger.info(log_info)

    step = 0
    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):
        t = time.time()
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
        print(f'training time: {time.time()-t}s')
        loss_all = []

        loss_t = val_one_epoch(
            val_loader,
            model,
            criterion,
            epoch,
            logger,
            config,
            val_data_name=f'{dataset_key}_val'
        )
        loss_all.append(loss_t)
        print(f'total time: {time.time()-t}s')
        loss = np.mean(loss_all)

        if loss < min_loss:
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
            min_loss = loss
            min_epoch = epoch
        print(f'the best.pth {min_epoch} with loss {min_loss:.4f}')

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'max_dsc': max_dsc,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, os.path.join(checkpoint_dir, 'latest.pth'))

    if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
        print('#----------Bootstrapping Test----------#')
        best_weight = torch.load(config.work_dir + 'checkpoints/best.pth', map_location=torch.device('cuda'))
        model.load_state_dict(best_weight)
        model.to(device)
        model.eval()

        bootstrap_evaluate(
            test_dataset=test_dataset,
            model=model,
            config=config,
            logger=logger,
            seeds=[42, 123, 456, 789, 2024],
            output_dir=config.work_dir,
            threshold=config.threshold
        )

        loss, log_info = test_one_epoch(
            test_loader,
            model,
            criterion,
            logger,
            config,
            test_data_name=dataset_key
        )
        os.rename(
            os.path.join(checkpoint_dir, 'best.pth'),
            os.path.join(checkpoint_dir, f'best-epoch{min_epoch}-loss{min_loss:.4f}.pth')
        )

    return log_info + " " + config.work_dir


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True, choices=['isic16', 'isic17', 'isic18'],
                        help='which ISIC year to train/evaluate on')
    parser.add_argument('--config', default=None,
                        help='config class name from config.py (default: the variant that was '
                             'selected at the bottom of the original train_isicXX.py for this dataset)')
    args = parser.parse_args()

    config_name = args.config or DEFAULT_CONFIG_BY_DATASET[args.dataset]
    config_cls = getattr(configs, config_name)
    config = config_cls(args.dataset)

    log_info1 = main(config, args.dataset)
    print(log_info1)
