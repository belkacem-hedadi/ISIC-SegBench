import os
import torch

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_ROOT = '/mnt/c/Users/Utilisateur/Desktop/ISIC_2018'
IMAGE_SIZE = 384
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 1e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE_PATH = './swin_net_isic2018/'
PRETRAINED_PATH = '/mnt/c/Users/Utilisateur/Desktop/work/SwinNet/pretrained/swin_base_patch4_window12_384_22k.pth'

# Output paths (derived; original script repeated these as os.path.join calls throughout)
MODELS_DIR = os.path.join(SAVE_PATH, 'models')
RESULTS_DIR = os.path.join(SAVE_PATH, 'results')
