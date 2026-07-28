"""
Prepare ISIC 2018 (Task 1-2) dataset for the training pipeline.
Processes all splits: Training (~2594 images + masks), Validation (~1000 images + masks),
and Test (~1000 images, matched against the local Test GroundTruth masks).
Saves .npy files for loader.py.
"""

import numpy as np
import imageio.v2 as imageio
import glob
import os

def resize_np(img, h=256, w=256):
    resized = np.zeros((h, w, img.shape[2] if len(img.shape)==3 else 1), dtype=np.float64)
    oh, ow = img.shape[:2]
    for i in range(h):
        si = min(int(i * oh / h), oh-1)
        for j in range(w):
            sj = min(int(j * ow / w), ow-1)
            resized[i,j] = img[si,sj]
    return resized

base_path = './data/ISIC2018/'
height, width = 256, 256

print("Processing ISIC2018 Task1-2 splits...")

# TRAINING: 2594 images + masks
tr_img_paths = sorted(glob.glob(base_path + 'ISIC2018_Task1-2_Training_Input/*.jpg'))
data_train = np.zeros([len(tr_img_paths), height, width, 3])
mask_train = np.zeros([len(tr_img_paths), height, width])
print(f"Train: {len(tr_img_paths)} images + masks")
for i, img_p in enumerate(tr_img_paths):
    data_train[i] = resize_np(imageio.imread(img_p))
    fname = os.path.basename(img_p)[:-4]
    mask_p = f"{base_path}ISIC2018_Task1_Training_GroundTruth/{fname}_segmentation.png"
    mask_train[i] = resize_np(imageio.imread(mask_p))[:,:,0]

# VALIDATION: ~1000 images + masks
val_img_paths = sorted(glob.glob(base_path + 'ISIC2018_Task1-2_Validation_Input/*.jpg'))
data_val = np.zeros([len(val_img_paths), height, width, 3])
mask_val = np.zeros([len(val_img_paths), height, width])
print(f"Val: {len(val_img_paths)} images + masks")
for i, img_p in enumerate(val_img_paths):
    data_val[i] = resize_np(imageio.imread(img_p))
    fname = os.path.basename(img_p)[:-4]
    mask_p = f"{base_path}ISIC2018_Task1_Validation_GroundTruth/{fname}_segmentation.png"
    mask_val[i] = resize_np(imageio.imread(mask_p))[:,:,0]

# TEST: ~1000 images + masks
test_img_paths = sorted(glob.glob(base_path + 'ISIC2018_Task1-2_Test_Input/*.jpg'))
data_test = np.zeros([len(test_img_paths), height, width, 3])
mask_test = np.zeros([len(test_img_paths), height, width])
print(f"Test: {len(test_img_paths)} images + masks")
missing_masks = 0
for i, img_p in enumerate(test_img_paths):
    data_test[i] = resize_np(imageio.imread(img_p))
    fname = os.path.basename(img_p)[:-4]
    mask_p = f"{base_path}ISIC2018_Task1_Test_GroundTruth/{fname}_segmentation.png"
    if os.path.exists(mask_p):
        mask_test[i] = resize_np(imageio.imread(mask_p))[:,:,0]
    else:
        missing_masks += 1
        print(f"Warning: missing test mask: {mask_p}")

print(f"Missing {missing_masks}/{len(test_img_paths)} test masks")

# SAVE all for loader.py
np.save('data_train.npy', data_train.astype(np.float32))
np.save('mask_train.npy', mask_train.astype(np.float32))
np.save('data_val.npy', data_val.astype(np.float32))
np.save('mask_val.npy', mask_val.astype(np.float32))
np.save('data_test.npy', data_test.astype(np.float32))
np.save('mask_test.npy', mask_test.astype(np.float32))

total_imgs = len(tr_img_paths) + len(val_img_paths) + len(test_img_paths)
print(f"Done. Total {total_imgs} images processed -> data_*.npy + mask_*.npy ready.")
print("Now: python test.py --ckpt checkpoints/latest_model.pth")
