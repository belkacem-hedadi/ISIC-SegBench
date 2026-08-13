import torch

# Configuration
DATA_ROOT = "/mnt/c/Users/Utilisateur/Desktop/ISIC_2018"
IMAGE_SIZE = 224
PATCH_SIZE = 16
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Output paths (original script uses flat, independent directories - no shared parent)
VIS_DIR = "training_visualizations"
MODELS_DIR = "saved_models"
TEST_PRED_DIR = "test_predictions"
