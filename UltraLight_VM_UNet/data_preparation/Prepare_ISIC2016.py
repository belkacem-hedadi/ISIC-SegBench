# -*- coding: utf-8 -*-
"""
Prepare ISIC 2016 dataset for the training pipeline.
- Training: 900 images (80%) from ISBI2016_ISIC_Part1_Training_Data
- Validation: 225 images (20%) from the same training set (random split, seed=42)
- Test: all images from ISBI2016_ISIC_Part1_Test_Data (with ground truth)

Masks for training: ISBI2016_ISIC_Part1_Training_GroundTruth/*_Segmentation.png
Masks for test:     ISBI2016_ISIC_Part1_Test_GroundTruth/*_Segmentation.png

Output: data_train.npy, mask_train.npy, data_val.npy, mask_val.npy,
        data_test.npy, mask_test.npy (all as float32, 256x256)
"""

import numpy as np
import imageio.v2 as imageio
import glob
import os
from sklearn.model_selection import train_test_split

def resize_np(img, h=256, w=256):
    """Nearest-neighbour resize for numpy array (H,W[,C]) -> (h,w[,C])."""
    resized = np.zeros((h, w, img.shape[2] if len(img.shape) == 3 else 1), dtype=np.float64)
    oh, ow = img.shape[:2]
    for i in range(h):
        si = min(int(i * oh / h), oh - 1)
        for j in range(w):
            sj = min(int(j * ow / w), ow - 1)
            resized[i, j] = img[si, sj]
    return resized

# ------------------- SET YOUR ROOT PATH -------------------
BASE_PATH = '/mnt/c/Users/Utilisateur/Desktop/ISIC2016'   # change this to your actual ISIC2016 root
# ---------------------------------------------------------

height, width = 256, 256

print("Processing ISIC 2016 dataset...")

# ---------- 1. TRAINING images & masks ----------
train_img_dir = os.path.join(BASE_PATH, 'ISBI2016_ISIC_Part1_Training_Data')
train_mask_dir = os.path.join(BASE_PATH, 'ISBI2016_ISIC_Part1_Training_GroundTruth')

img_paths = sorted(glob.glob(os.path.join(train_img_dir, '*.jpg')))
print(f"Found {len(img_paths)} training images.")

# Collect all image-mask pairs
data_temp = []
mask_temp = []
for img_p in img_paths:
    fname = os.path.basename(img_p).replace('.jpg', '')       # e.g. "ISIC_0000000"
    mask_p = os.path.join(train_mask_dir, fname + '_Segmentation.png')
    if not os.path.exists(mask_p):
        print(f"Warning: missing mask for {fname}, skipping.")
        continue
    img = imageio.imread(img_p)
    mask = imageio.imread(mask_p)
    # Ensure grayscale mask
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]
    data_temp.append(resize_np(img, height, width))
    mask_temp.append(resize_np(mask, height, width)[:, :, 0])   # shape (H,W)

data_temp = np.array(data_temp, dtype=np.float32)
mask_temp = np.array(mask_temp, dtype=np.float32)
print(f"Loaded {len(data_temp)} valid training samples.")

# Split into train (80%) and validation (20%) with fixed seed
X_train, X_val, y_train, y_val = train_test_split(
    data_temp, mask_temp, test_size=0.2, random_state=42, stratify=None
)
print(f"Train split: {len(X_train)}, Validation split: {len(X_val)}")

# ---------- 2. TEST images & masks ----------
test_img_dir = os.path.join(BASE_PATH, 'ISBI2016_ISIC_Part1_Test_Data')
test_mask_dir = os.path.join(BASE_PATH, 'ISBI2016_ISIC_Part1_Test_GroundTruth')

test_img_paths = sorted(glob.glob(os.path.join(test_img_dir, '*.jpg')))
print(f"Found {len(test_img_paths)} test images.")
data_test = []
mask_test = []
for img_p in test_img_paths:
    fname = os.path.basename(img_p).replace('.jpg', '')
    mask_p = os.path.join(test_mask_dir, fname + '_Segmentation.png')
    if not os.path.exists(mask_p):
        print(f"Warning: missing test mask for {fname}, skipping.")
        continue
    img = imageio.imread(img_p)
    mask = imageio.imread(mask_p)
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]
    data_test.append(resize_np(img, height, width))
    mask_test.append(resize_np(mask, height, width)[:, :, 0])

data_test = np.array(data_test, dtype=np.float32)
mask_test = np.array(mask_test, dtype=np.float32)
print(f"Loaded {len(data_test)} test samples.")

# ---------- 3. SAVE all splits ----------
np.save('data_train.npy', X_train)
np.save('mask_train.npy', y_train)
np.save('data_val.npy', X_val)
np.save('mask_val.npy', y_val)
np.save('data_test.npy', data_test)
np.save('mask_test.npy', mask_test)

print("All .npy files saved successfully.")
print(f"   data_train.npy  : {X_train.shape}")
print(f"   mask_train.npy  : {y_train.shape}")
print(f"   data_val.npy    : {X_val.shape}")
print(f"   mask_val.npy    : {y_val.shape}")
print(f"   data_test.npy   : {data_test.shape}")
print(f"   mask_test.npy   : {mask_test.shape}")
print("\nNow run: python train.py")
