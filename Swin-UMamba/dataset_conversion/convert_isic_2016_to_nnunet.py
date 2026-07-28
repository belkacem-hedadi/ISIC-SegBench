import os
from pathlib import Path
import cv2
import numpy as np
from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json

# --- Configuration ---
# CHANGE THIS TO YOUR ISIC 2016 ROOT FOLDER
DATA_ROOT = Path("/mnt/c/Users/Utilisateur/Desktop/ISIC2016")          # <-- user must update

DATASET_ID = 402
DATASET_NAME = "ISIC2016_Task1"

TARGET_SIZE = (256, 256)

nnUNET_RAW_DATA_BASE = Path(os.environ.get("NNUNET_RAW_DATA_BASE", "/home/belkacem/Swin-UMamba/data/nnUNet_raw"))
nnUNET_DATASET_DIR = nnUNET_RAW_DATA_BASE / f"Dataset{DATASET_ID}_{DATASET_NAME}"

# ISIC 2016 official folder names
TRAIN_IMG_DIR = DATA_ROOT / "ISBI2016_ISIC_Part1_Training_Data"
TRAIN_MASK_DIR = DATA_ROOT / "ISBI2016_ISIC_Part1_Training_GroundTruth"
TEST_IMG_DIR = DATA_ROOT / "ISBI2016_ISIC_Part1_Test_Data"
TEST_MASK_DIR = DATA_ROOT / "ISBI2016_ISIC_Part1_Test_GroundTruth"

# List of possible mask suffixes (prioritise ISIC 2016's capital S)
MASK_SUFFIXES = [
    "_Segmentation.png",
    "_segmentation.png",
    ".png",
    "_mask.png",
    "_groundtruth.png"
]

def convert_image_to_grayscale(img_path, output_path):
    img = cv2.imread(str(img_path))
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_resized = cv2.resize(img_gray, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(output_path), img_resized)

def convert_mask_values(mask_path, output_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    # Binarise: any positive value -> foreground (works for both 0/255 and 0/1 masks)
    mask_converted = np.where(mask > 0, 1, 0).astype(np.uint8)
    mask_resized = cv2.resize(mask_converted, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)

    # Safety net: if the resized mask is empty, set a single centre pixel to 1
    if np.sum(mask_resized) == 0:
        h, w = mask_resized.shape
        mask_resized[h//2, w//2] = 1
        print(f"Warning: Empty mask after resizing, set centre pixel to 1 for {mask_path.stem}")

    cv2.imwrite(str(output_path), mask_resized)

def find_mask_file(mask_dir, stem):
    """Try all possible suffixes to locate the ground truth mask."""
    for suffix in MASK_SUFFIXES:
        candidate = mask_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None

def convert_isic_to_nnunet():
    print(f"Starting conversion to nnU-Net format for ISIC 2016: {nnUNET_DATASET_DIR}")

    nnUNET_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    (nnUNET_DATASET_DIR / "imagesTr").mkdir(exist_ok=True)
    (nnUNET_DATASET_DIR / "labelsTr").mkdir(exist_ok=True)
    (nnUNET_DATASET_DIR / "imagesTs").mkdir(exist_ok=True)
    (nnUNET_DATASET_DIR / "labelsTs").mkdir(exist_ok=True)

    # ---- Training data ----
    print("Processing training data...")
    train_count = 0
    for img_file in TRAIN_IMG_DIR.glob("*.jpg"):
        convert_image_to_grayscale(
            img_file,
            nnUNET_DATASET_DIR / "imagesTr" / f"{img_file.stem}_0000.png"
        )

        mask_file = find_mask_file(TRAIN_MASK_DIR, img_file.stem)
        if mask_file is not None:
            convert_mask_values(
                mask_file,
                nnUNET_DATASET_DIR / "labelsTr" / f"{img_file.stem}.png"
            )
            train_count += 1
        else:
            print(f"Warning: No mask found for {img_file.stem}")

    # ---- Test data ----
    print("Processing test data...")
    test_count = 0
    for img_file in TEST_IMG_DIR.glob("*.jpg"):
        convert_image_to_grayscale(
            img_file,
            nnUNET_DATASET_DIR / "imagesTs" / f"{img_file.stem}_0000.png"
        )

        mask_file = find_mask_file(TEST_MASK_DIR, img_file.stem)
        if mask_file is not None:
            convert_mask_values(
                mask_file,
                nnUNET_DATASET_DIR / "labelsTs" / f"{img_file.stem}.png"
            )
            test_count += 1
        else:
            print(f"Warning: No mask found for {img_file.stem}")

    print(f"Processed {train_count} training cases and {test_count} test cases")

    generate_dataset_json(
        str(nnUNET_DATASET_DIR),
        {0: "grayscale"},
        {"background": 0, "lesion": 1},
        train_count,
        '.png',
        imagesTr_dir=str(nnUNET_DATASET_DIR / "imagesTr"),
        imagesTs_dir=str(nnUNET_DATASET_DIR / "imagesTs"),
        dataset_name=DATASET_NAME
    )

    print("Conversion complete.")

if __name__ == "__main__":
    convert_isic_to_nnunet()