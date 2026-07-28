import os
from pathlib import Path
import cv2
import numpy as np
from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json

# --- Configuration ---
BASE_DIR = Path("/mnt/c/Users/Utilisateur/Desktop/ISIC2017/")
DATASET_ID = 417
DATASET_NAME = "ISIC2017_Task1"

TARGET_SIZE = (256, 256)

nnUNET_RAW_DATA_BASE = Path(os.environ.get("NNUNET_RAW_DATA_BASE", "/home/belkacem/Swin-UMamba/data/nnUNet_raw"))
nnUNET_DATASET_DIR = nnUNET_RAW_DATA_BASE / f"Dataset{DATASET_ID}_{DATASET_NAME}"

# ISIC 2017 official directory names
# Training set
TRAIN_IMG_DIR = BASE_DIR / "ISIC-2017_Training_Data"
TRAIN_MASK_DIR = BASE_DIR / "ISIC-2017_Training_Part1_GroundTruth"

# Test set (used as imagesTs, consistent with ISIC 2018 script)
VAL_IMG_DIR = BASE_DIR / "ISIC-2017_Test_v2_Data"
VAL_MASK_DIR = BASE_DIR / "ISIC-2017_Test_v2_Part1_GroundTruth"

# Note: Official validation set (ISIC-2017_Validation_Data & ISIC-2017_Validation_Part1_GroundTruth)
# is not used because the original script only processes training and test.


def convert_image_to_grayscale(img_path, output_path):
    img = cv2.imread(str(img_path))
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_resized = cv2.resize(img_gray, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(output_path), img_resized)


def convert_mask_values(mask_path, output_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    mask_converted = np.where(mask == 255, 1, 0).astype(np.uint8)
    mask_resized = cv2.resize(mask_converted, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(output_path), mask_resized)


def convert_isic_to_nnunet():
    print(f"Starting conversion to nnU-Net format: {nnUNET_DATASET_DIR}")

    nnUNET_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    (nnUNET_DATASET_DIR / "imagesTr").mkdir(exist_ok=True)
    (nnUNET_DATASET_DIR / "labelsTr").mkdir(exist_ok=True)
    (nnUNET_DATASET_DIR / "imagesTs").mkdir(exist_ok=True)
    (nnUNET_DATASET_DIR / "labelsTs").mkdir(exist_ok=True)

    print("Processing training data...")
    train_count = 0

    for img_file in TRAIN_IMG_DIR.glob("*.jpg"):
        convert_image_to_grayscale(
            img_file,
            nnUNET_DATASET_DIR / "imagesTr" / f"{img_file.stem}_0000.png"
        )

        mask_file = TRAIN_MASK_DIR / f"{img_file.stem}_segmentation.png"
        if mask_file.exists():
            convert_mask_values(
                mask_file,
                nnUNET_DATASET_DIR / "labelsTr" / f"{img_file.stem}.png"
            )
            train_count += 1

    print("Processing test data (used as validation set in nnU-Net)...")
    val_count = 0

    for img_file in VAL_IMG_DIR.glob("*.jpg"):
        convert_image_to_grayscale(
            img_file,
            nnUNET_DATASET_DIR / "imagesTs" / f"{img_file.stem}_0000.png"
        )

        mask_file = VAL_MASK_DIR / f"{img_file.stem}_segmentation.png"
        if mask_file.exists():
            convert_mask_values(
                mask_file,
                nnUNET_DATASET_DIR / "labelsTs" / f"{img_file.stem}.png"
            )
            val_count += 1

    print(f"Processed {train_count} training cases and {val_count} test cases (as imagesTs)")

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