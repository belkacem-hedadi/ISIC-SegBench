"""Central configuration: dataset roots, training hyperparameters, and output paths."""
import torch

# Dataset roots – change these to your actual paths
ISIC2016_ROOT = '/mnt/c/Users/Utilisateur/Desktop/ISIC2016'
ISIC2017_ROOT = '/mnt/c/Users/Utilisateur/Desktop/ISIC2017'
ISIC2018_ROOT = '/mnt/c/Users/Utilisateur/Desktop/ISIC_2018'

# Training hyperparameters
BATCH_SIZE = 8
NUM_EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4  # For AdamW

# Edge Loss hyperparameter (paper Eq. 4)
LAMBDA_EDGE = 0.5

# Pretrained weights (VMamba Tiny) - CHANGE THIS PATH
PRETRAINED_WEIGHTS_PATH = './pretrained/vmamba_tiny_e292.pth' 

# Bootstrap seeds (inference only)
BOOTSTRAP_SEEDS = [42, 123, 456, 789, 2024]

# Output directory base
OUTPUT_BASE = './work_dirs'

# Device
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Choose which SwinUMamba variant to use
SWIN_VARIANT = 'SwinUMamba'  