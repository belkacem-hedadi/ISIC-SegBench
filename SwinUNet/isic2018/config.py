import torch

# Configuration - BASELINE VERSION with ORIGINAL ISIC2018 SPLITS
DATA_ROOT = "/mnt/c/Users/Utilisateur/Desktop/ISIC_2018"
IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 0.0001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_PRETRAINED = False  # Baseline: train from scratch

# Output paths (derived; original script repeated these as literals throughout)
OUTPUT_DIR = "swin_isic2018_baseline_original_splits"
VIS_DIR = f"{OUTPUT_DIR}/visualizations"
MODELS_DIR = f"{OUTPUT_DIR}/models"
RESULTS_DIR = f"{OUTPUT_DIR}/results"
