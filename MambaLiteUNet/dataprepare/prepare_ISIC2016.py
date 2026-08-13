"""
ISIC 2016 dataset preparation script.

ISIC 2016 does NOT provide an official validation split.
We create one by randomly splitting the training set:
    80% → training
    20% → validation

The split is deterministic with seed=42.
The official test set is used as-is.

Expected directory structure:
    ISIC2016/
    ├── ISBI2016_ISIC_Part1_Training_Data/          # training images (900)
    ├── ISBI2016_ISIC_Part1_Training_GroundTruth/   # training masks
    ├── ISBI2016_ISIC_Part1_Test_Data/              # test images (379)
    └── ISBI2016_ISIC_Part1_Test_GroundTruth/       # test masks

Mask filenames: ISIC_0000000_Segmentation.png (capital 'S')
"""

import os
import glob
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

# ======================== CONFIGURATION ========================
DATASET_ROOT = '/mnt/c/Users/Utilisateur/Desktop/ISIC2016'   
HEIGHT, WIDTH, CHANNELS = 256, 256, 3
RANDOM_SEED = 42
# ===============================================================


def load_images_and_masks(image_dir, mask_dir, mask_suffix='_Segmentation.png'):
    """
    Load images and masks from a given subdirectory using PIL.

    Args:
        image_dir (str): subfolder containing .jpg images
        mask_dir (str): subfolder containing corresponding masks
        mask_suffix (str): suffix of mask filenames (default: '_Segmentation.png')

    Returns:
        images (np.ndarray): shape (N, H, W, C), dtype float64, values in [0, 255]
        masks (np.ndarray):  shape (N, H, W), dtype float64, values in [0, 255]
    """
    image_paths = sorted(glob.glob(os.path.join(DATASET_ROOT, image_dir, '*.jpg')))
    if not image_paths:
        print(f"Warning: No .jpg files found in {os.path.join(DATASET_ROOT, image_dir)}")
        return np.array([]), np.array([])

    num = len(image_paths)
    images = np.zeros((num, HEIGHT, WIDTH, CHANNELS), dtype=np.float64)
    masks = np.zeros((num, HEIGHT, WIDTH), dtype=np.float64)

    print(f"Loading {image_dir} ({num} images)...")
    for idx, img_path in enumerate(image_paths):
        if (idx + 1) % 50 == 0:
            print(f"  Progress: {idx + 1}/{num}")

        # Read and resize image
        img = Image.open(img_path).convert('RGB')
        img = img.resize((WIDTH, HEIGHT), Image.BILINEAR)
        images[idx] = np.array(img, dtype=np.float64)

        # Build mask path
        base = os.path.basename(img_path).replace('.jpg', '')
        mask_path = os.path.join(DATASET_ROOT, mask_dir, base + mask_suffix)

        # Fallback: try lowercase '_segmentation.png' if capital not found
        if not os.path.exists(mask_path):
            alt_mask_path = os.path.join(DATASET_ROOT, mask_dir, base + '_segmentation.png')
            if os.path.exists(alt_mask_path):
                mask_path = alt_mask_path
            else:
                print(f"  Warning: Mask not found for {base}")
                continue

        # Read and resize mask (grayscale, NEAREST to keep binary edges)
        mask = Image.open(mask_path).convert('L')
        mask = mask.resize((WIDTH, HEIGHT), Image.NEAREST)
        masks[idx] = np.array(mask, dtype=np.float64)

    return images, masks


def main():
    # Load full training set
    train_images_full, train_masks_full = load_images_and_masks(
        'ISBI2016_ISIC_Part1_Training_Data',
        'ISBI2016_ISIC_Part1_Training_GroundTruth'
    )

    # Load test set
    test_images, test_masks = load_images_and_masks(
        'ISBI2016_ISIC_Part1_Test_Data',
        'ISBI2016_ISIC_Part1_Test_GroundTruth'
    )

    # Create 80/20 train-validation split from training set
    print(f"\nCreating 80/20 train-validation split (seed={RANDOM_SEED})...")
    train_indices, val_indices = train_test_split(
        np.arange(len(train_images_full)),
        test_size=0.2,
        random_state=RANDOM_SEED,
        shuffle=True
    )

    train_images = train_images_full[train_indices]
    train_masks = train_masks_full[train_indices]
    val_images = train_images_full[val_indices]
    val_masks = train_masks_full[val_indices]

    # Summary
    print(f"Training set:   {len(train_images)} images")
    print(f"Validation set: {len(val_images)} images")
    print(f"Test set:       {len(test_images)} images")

    # Save .npy files
    np.save(os.path.join(DATASET_ROOT, 'data_train.npy'), train_images)
    np.save(os.path.join(DATASET_ROOT, 'data_val.npy'), val_images)
    np.save(os.path.join(DATASET_ROOT, 'data_test.npy'), test_images)
    np.save(os.path.join(DATASET_ROOT, 'mask_train.npy'), train_masks)
    np.save(os.path.join(DATASET_ROOT, 'mask_val.npy'), val_masks)
    np.save(os.path.join(DATASET_ROOT, 'mask_test.npy'), test_masks)

    print("\n✅ All .npy files saved to", DATASET_ROOT)


if __name__ == '__main__':
    main()