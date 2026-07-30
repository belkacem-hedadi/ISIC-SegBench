# -*- coding: utf-8 -*-
"""
Prepare ISIC 2017 dataset for the training pipeline.
Uses official splits:
- Training: images from ISIC-2017_Training_Data, masks from ISIC-2017_Training_Part1_GroundTruth
- Validation: images from ISIC-2017_Validation_Data, masks from ISIC-2017_Validation_Part1_GroundTruth
- Test: images from ISIC-2017_Test_v2_Data, masks from ISIC-2017_Test_v2_Part1_GroundTruth

Output: data_train.npy, mask_train.npy, data_val.npy, mask_val.npy,
        data_test.npy, mask_test.npy (all as float32, 256x256)
"""

import numpy as np
import imageio.v2 as imageio
import glob
import os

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
BASE_PATH = '/mnt/c/Users/Utilisateur/Desktop/ISIC2017'   
# ---------------------------------------------------------

height, width = 256, 256

print("Processing ISIC 2017 dataset with official splits...")

def load_split(img_dir, mask_dir, split_name):
    """Load images and masks from given directories."""
    img_paths = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
    print(f"Found {len(img_paths)} images for {split_name}.")
    data = []
    masks = []
    for img_p in img_paths:
        fname = os.path.basename(img_p).replace('.jpg', '')
        mask_p = os.path.join(mask_dir, fname + '_segmentation.png')
        if not os.path.exists(mask_p):
            print(f"Warning: missing mask for {fname} in {split_name}, skipping.")
            continue
        img = imageio.imread(img_p)
        mask = imageio.imread(mask_p)
        # Ensure grayscale mask
        if len(mask.shape) == 3:
            mask = mask[:, :, 0]
        data.append(resize_np(img, height, width))
        masks.append(resize_np(mask, height, width)[:, :, 0])   # shape (H,W)
    data = np.array(data, dtype=np.float32)
    masks = np.array(masks, dtype=np.float32)
    print(f"Loaded {len(data)} valid samples for {split_name}.")
    return data, masks

# Training
train_img_dir = os.path.join(BASE_PATH, 'ISIC-2017_Training_Data')
train_mask_dir = os.path.join(BASE_PATH, 'ISIC-2017_Training_Part1_GroundTruth')
data_train, mask_train = load_split(train_img_dir, train_mask_dir, 'Training')

# Validation
val_img_dir = os.path.join(BASE_PATH, 'ISIC-2017_Validation_Data')
val_mask_dir = os.path.join(BASE_PATH, 'ISIC-2017_Validation_Part1_GroundTruth')
data_val, mask_val = load_split(val_img_dir, val_mask_dir, 'Validation')

# Test
test_img_dir = os.path.join(BASE_PATH, 'ISIC-2017_Test_v2_Data')
test_mask_dir = os.path.join(BASE_PATH, 'ISIC-2017_Test_v2_Part1_GroundTruth')
data_test, mask_test = load_split(test_img_dir, test_mask_dir, 'Test')

# Save all splits
np.save('data_train.npy', data_train)
np.save('mask_train.npy', mask_train)
np.save('data_val.npy', data_val)
np.save('mask_val.npy', mask_val)
np.save('data_test.npy', data_test)
np.save('mask_test.npy', mask_test)

print("All .npy files saved successfully.")
print(f"   data_train.npy  : {data_train.shape}")
print(f"   mask_train.npy  : {mask_train.shape}")
print(f"   data_val.npy    : {data_val.shape}")
print(f"   mask_val.npy    : {mask_val.shape}")
print(f"   data_test.npy   : {data_test.shape}")
print(f"   mask_test.npy   : {mask_test.shape}")
print("\nNow run: python train.py")
