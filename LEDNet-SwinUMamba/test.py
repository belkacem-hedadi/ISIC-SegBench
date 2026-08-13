"""Run bootstrap evaluation of a trained SwinUMamba checkpoint on the ISIC test set."""
import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from config import *
from datasets import ISIC2016Dataset, ISIC2017Dataset, ISIC2018Dataset
from models.SwinUMamba import SwinUMamba
from utils.bootstrap import bootstrap_evaluation

# ----------------------------------------------------------------------
# Choose dataset (Change this to whichever one you trained on)
# ----------------------------------------------------------------------
DATASET_CHOICE = '2018'   # '2016', '2017', or '2018'

if DATASET_CHOICE == '2016':
    DATA_ROOT = ISIC2016_ROOT
    DatasetClass = ISIC2016Dataset
    output_subdir = 'model_isic2016'
elif DATASET_CHOICE == '2017':
    DATA_ROOT = ISIC2017_ROOT
    DatasetClass = ISIC2017Dataset
    output_subdir = 'model_isic2017'
elif DATASET_CHOICE == '2018':
    DATA_ROOT = ISIC2018_ROOT
    DatasetClass = ISIC2018Dataset
    output_subdir = 'model_isic2018'
else:
    raise ValueError("DATASET_CHOICE must be '2016', '2017', or '2018'")

OUTPUT_DIR = os.path.join(OUTPUT_BASE, output_subdir)
MODEL_PATH = os.path.join(OUTPUT_DIR, 'best_checkpoint.pth')

# ----------------------------------------------------------------------
# Transforms (Standard resize + normalize, no flips/rotations for testing)
# ----------------------------------------------------------------------
test_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
test_mask_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# ----------------------------------------------------------------------
# Load Test Dataset
# ----------------------------------------------------------------------
test_dataset = DatasetClass(DATA_ROOT, split='test',
                            transform=test_transform,
                            target_transform=test_mask_transform)

test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)

# ----------------------------------------------------------------------
# Load Model
# ----------------------------------------------------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Could not find saved model at: {MODEL_PATH}")

print(f"Loading model from: {MODEL_PATH}")
model = SwinUMamba(in_chans=4, out_chans=1).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ----------------------------------------------------------------------
# Run Bootstrap Evaluation
# ----------------------------------------------------------------------
print("\nRunning Bootstrap inference on the test set...")
print(f"Number of Bootstrap seeds: {len(BOOTSTRAP_SEEDS)}")
print(f"Seeds: {BOOTSTRAP_SEEDS}")

results = bootstrap_evaluation(
    model, test_loader, BOOTSTRAP_SEEDS, DEVICE, OUTPUT_DIR
)

# ----------------------------------------------------------------------
# Final Output (Mean ± Std)
# ----------------------------------------------------------------------
print("\n" + "="*50)
print("FINAL BOOTSTRAP TEST RESULTS (MEAN ± STD)")
print("="*50)
for metric in ['Dice', 'mIoU', 'HD95', 'Accuracy', 'Precision', 'Recall', 'Specificity']:
    mean, std = results[metric]
    print(f"{metric:12s}: {mean:.6f} ± {std:.6f}")
print("="*50)
print(f"\nDetailed results saved to: {os.path.join(OUTPUT_DIR, 'mean_std_metrics.txt')}")