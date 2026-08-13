"""
ISIC 2018 dataset preparation script.

Expected directory structure:
    ISIC2018/
    ├── ISIC2018_Task1-2_Training_Input/          # training images
    ├── ISIC2018_Task1_Training_GroundTruth/      # training masks
    ├── ISIC2018_Task1-2_Validation_Input/        # validation images
    ├── ISIC2018_Task1_Validation_GroundTruth/    # validation masks
    ├── ISIC2018_Task1-2_Test_Input/              # test images
    └── ISIC2018_Task1_Test_GroundTruth/          # test masks

Update the `DATASET_ROOT` variable to point to your actual dataset location.
"""

import os
import glob
import numpy as np
from PIL import Image

# ======================== CONFIGURATION ========================
# Change this to the actual path of your ISIC 2018 dataset
DATASET_ROOT = '/mnt/c/Users/Utilisateur/Desktop/ISIC_2018'  

# Image resizing parameters
HEIGHT, WIDTH, CHANNELS = 256, 256, 3
# ===============================================================


def load_images_and_masks(image_dir, mask_dir, mask_suffix='_segmentation.png'):
    """
    Load all images and masks from the given subdirectories using PIL.

    Args:
        image_dir (str): subfolder containing .jpg images
        mask_dir (str): subfolder containing corresponding masks
        mask_suffix (str): suffix of mask filenames (default: '_segmentation.png')

    Returns:
        images (np.ndarray): shape (N, H, W, C), dtype float64, pixel values in [0, 255]
        masks (np.ndarray):  shape (N, H, W), dtype float64, pixel values in [0, 255]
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

        # Read and resize image using PIL
        img = Image.open(img_path).convert('RGB')
        img = img.resize((WIDTH, HEIGHT), Image.BILINEAR)  # width, height order
        images[idx] = np.array(img, dtype=np.float64)

        # Build mask path
        base = os.path.basename(img_path).replace('.jpg', '')  # filename without extension
        mask_path = os.path.join(DATASET_ROOT, mask_dir, base + mask_suffix)

        # Fallback: try without the suffix (some masks may be named exactly as the image)
        if not os.path.exists(mask_path):
            alt_mask_path = os.path.join(DATASET_ROOT, mask_dir, base + '.png')
            if os.path.exists(alt_mask_path):
                mask_path = alt_mask_path
            else:
                print(f"  Warning: Mask not found for {base}")
                continue

        # Read and resize mask (grayscale, use NEAREST to preserve binary edges)
        mask = Image.open(mask_path).convert('L')
        mask = mask.resize((WIDTH, HEIGHT), Image.NEAREST)
        masks[idx] = np.array(mask, dtype=np.float64)

    return images, masks


def main():
    # Load each split
    train_images, train_masks = load_images_and_masks(
        'ISIC2018_Task1-2_Training_Input',
        'ISIC2018_Task1_Training_GroundTruth'
    )

    val_images, val_masks = load_images_and_masks(
        'ISIC2018_Task1-2_Validation_Input',
        'ISIC2018_Task1_Validation_GroundTruth'
    )

    test_images, test_masks = load_images_and_masks(
        'ISIC2018_Task1-2_Test_Input',
        'ISIC2018_Task1_Test_GroundTruth'
    )

    # Print summary
    print(f"\nTraining set:   {len(train_images)} images")
    print(f"Validation set: {len(val_images)} images")
    print(f"Test set:       {len(test_images)} images")

    # Save .npy files in the dataset root
    np.save(os.path.join(DATASET_ROOT, 'data_train.npy'), train_images)
    np.save(os.path.join(DATASET_ROOT, 'data_val.npy'), val_images)
    np.save(os.path.join(DATASET_ROOT, 'data_test.npy'), test_images)
    np.save(os.path.join(DATASET_ROOT, 'mask_train.npy'), train_masks)
    np.save(os.path.join(DATASET_ROOT, 'mask_val.npy'), val_masks)
    np.save(os.path.join(DATASET_ROOT, 'mask_test.npy'), test_masks)

    print("\n✅ All .npy files saved to", DATASET_ROOT)


if __name__ == '__main__':
    main()