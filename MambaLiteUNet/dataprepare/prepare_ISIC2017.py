"""
ISIC 2017 dataset preparation script.

ISIC 2017 provides official train/validation/test splits.
We use them as-is.

Expected directory structure:
    ISIC2017/
    ├── ISIC-2017_Training_Data/                    # training images (2000)
    ├── ISIC-2017_Training_Part1_GroundTruth/       # training masks
    ├── ISIC-2017_Validation_Data/                  # validation images (150)
    ├── ISIC-2017_Validation_Part1_GroundTruth/     # validation masks
    ├── ISIC-2017_Test_v2_Data/                     # test images (600)
    └── ISIC-2017_Test_v2_Part1_GroundTruth/        # test masks

Mask filenames: ISIC_0000000_segmentation.png (lowercase 's')
"""

import os
import glob
import numpy as np
from PIL import Image

# ======================== CONFIGURATION ========================
DATASET_ROOT = '/mnt/c/Users/Utilisateur/Desktop/ISIC2017'   
HEIGHT, WIDTH, CHANNELS = 256, 256, 3
# ===============================================================


def load_images_and_masks(image_dir, mask_dir, mask_suffix='_segmentation.png'):
    """
    Load images and masks from a given subdirectory using PIL.

    Args:
        image_dir (str): subfolder containing .jpg images
        mask_dir (str): subfolder containing corresponding masks
        mask_suffix (str): suffix of mask filenames (default: '_segmentation.png')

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

        # Fallback: try capital '_Segmentation.png' if lowercase not found
        if not os.path.exists(mask_path):
            alt_mask_path = os.path.join(DATASET_ROOT, mask_dir, base + '_Segmentation.png')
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
    # Load official splits
    train_images, train_masks = load_images_and_masks(
        'ISIC-2017_Training_Data',
        'ISIC-2017_Training_Part1_GroundTruth'
    )

    val_images, val_masks = load_images_and_masks(
        'ISIC-2017_Validation_Data',
        'ISIC-2017_Validation_Part1_GroundTruth'
    )

    test_images, test_masks = load_images_and_masks(
        'ISIC-2017_Test_v2_Data',
        'ISIC-2017_Test_v2_Part1_GroundTruth'
    )

    # Summary
    print(f"\nTraining set:   {len(train_images)} images")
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