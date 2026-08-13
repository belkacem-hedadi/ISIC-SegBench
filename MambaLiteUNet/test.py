import torch
from torch.utils.data import DataLoader
from loader import *

from models.MambaLiteUNet import MambaLiteUNet
from engine import *
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # "0, 1, 2, 3"

from utils import *
from configs.config_setting import setting_config

import warnings
warnings.filterwarnings("ignore")

def main(config):

    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')

    # Checkpoint to evaluate (update alongside config.datasets above):
    #   ISIC2016 -> ./pre_trained_models/ISIC2016/best-epochXX-lossXXXX.pth
    #   ISIC2017 -> ./pre_trained_models/ISIC2017/best-epoch51-loss0.1905.pth
    #   ISIC2018 -> ./pre_trained_models/ISIC2018/best-epoch53-loss0.2218.pth
    resume_model = os.path.join('./pre_trained_models/ISIC2018/best-epoch53-loss0.2218.pth')
    
    outputs = os.path.join(config.work_dir, 'outputs')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('test', log_dir)

    log_config_info(config, logger)

    print('#----------GPU init----------#')
    set_seed(config.seed)
    gpu_ids = [0]  # [0, 1, 2, 3]
    torch.cuda.empty_cache()

    print('#----------Preparing Models----------#')
    model_cfg = config.model_config
    model = MambaLiteUNet(num_classes=model_cfg['num_classes'], 
                               input_channels=model_cfg['input_channels'], 
                               c_list=model_cfg['c_list'])

    model = torch.nn.DataParallel(model.cuda(), device_ids=gpu_ids, output_device=gpu_ids[0])

    print('#----------Preparing dataset----------#')
    test_dataset = ISICDataset(path_Data=config.data_path, train=False, Test=True, dataset_name=config.datasets)
    test_loader = DataLoader(test_dataset,
                             batch_size=1,
                             shuffle=False,
                             pin_memory=True, 
                             num_workers=config.num_workers,
                             drop_last=True)

    print('#----------Preparing loss function----------#')
    criterion = config.criterion

    print('#----------Testing with Bootstrap Evaluation----------#')
    checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))

    # Check if checkpoint has a "model_state_dict" key
    if 'model_state_dict' in checkpoint:
        model_state_dict = checkpoint['model_state_dict']
    else:
        model_state_dict = checkpoint

    # Load model weights (strict=True: all keys must match exactly)
    model.module.load_state_dict(model_state_dict, strict=True)

    # Standard test evaluation
    print('\n#----------Standard Test Evaluation----------#')
    test_result = test_one_epoch(
            test_loader,
            model,
            criterion,
            logger,
            config,
            test_data_name=config.datasets
        )
    
    # Bootstrap evaluation (inference only, 5 seeds)
    print('\n#----------Bootstrap Stability Evaluation----------#')
    all_results, aggregated = evaluate_bootstrap(
        test_loader,
        model,
        criterion,
        logger,
        config,
        test_data_name=config.datasets
    )

if __name__ == '__main__':
    config = setting_config
    # Set the dataset before running
    # config.datasets = 'ISIC2016'  # or 'ISIC2017' or 'ISIC2018'
    main(config)