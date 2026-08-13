import torch

# Configuration - BASELINE VERSION for ISIC 2016
DATA_ROOT = "/mnt/c/Users/Utilisateur/Desktop/ISIC2016"
IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 0.0001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_PRETRAINED = False  # Baseline: train from scratch

# Output paths (derived; original script repeated these as literals throughout)
OUTPUT_DIR = "swin_isic2016_baseline"
VIS_DIR = f"{OUTPUT_DIR}/visualizations"
MODELS_DIR = f"{OUTPUT_DIR}/models"
RESULTS_DIR = f"{OUTPUT_DIR}/results"
