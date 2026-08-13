import torch

# Configuration
DATA_ROOT = "/mnt/c/Users/Utilisateur/Desktop/ISIC2016"
IMAGE_SIZE = 224
PATCH_SIZE = 16
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Output paths (suffixed to avoid mixing with ISIC 2018 results)
VIS_DIR = "training_visualizations_isic2016"
MODELS_DIR = "saved_models_isic2016"
TEST_PRED_DIR = "test_predictions_isic2016"
