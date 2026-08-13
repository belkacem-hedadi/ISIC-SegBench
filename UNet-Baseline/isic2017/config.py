import torch

# Configuration
DATA_ROOT = "/mnt/c/Users/Utilisateur/Desktop/ISIC2017"
IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 0.001
NUM_WORKERS = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Output paths (derived; original script repeated these as literals throughout)
OUTPUT_DIR = "isic2017_unet"
VIS_DIR = f"{OUTPUT_DIR}/visualizations"
MODELS_DIR = f"{OUTPUT_DIR}/models"
