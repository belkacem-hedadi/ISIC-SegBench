# Swin-UMamba for Medical Image Segmentation

This folder contains the implementation of **[Swin-UMamba](https://github.com/JiarunLiu/Swin-UMamba)** for skin lesion segmentation using **nnU-Net v2** on:

- ISIC 2016 (Dataset402_ISIC2016_Task1)
- ISIC 2017 (Dataset417_ISIC2017_Task1)
- ISIC 2018 (Dataset500_ISIC2018_Task1)

Supports:
- nnUNetTrainerSwinUMamba

## Dataset Conversion

### ISIC 2016
```bash
python dataset_conversion/convert_isic_2016_to_nnunet.py
```

### ISIC 2017
```bash
python dataset_conversion/convert_isic_2017_to_nnunet.py
```

### ISIC 2018
```bash
python dataset_conversion/convert_isic_2018_to_nnunet.py
```

## Preprocessing

```bash
nnUNetv2_plan_and_preprocess -d 402 --verify_dataset_integrity
nnUNetv2_plan_and_preprocess -d 417 --verify_dataset_integrity
nnUNetv2_plan_and_preprocess -d 500 --verify_dataset_integrity
```

## Training

### SwinUMamba
```bash
nnUNetv2_train 402 2d all -tr nnUNetTrainerSwinUMamba
nnUNetv2_train 417 2d all -tr nnUNetTrainerSwinUMamba
nnUNetv2_train 500 2d all -tr nnUNetTrainerSwinUMamba
```

## Prediction

Replace the dataset ID as needed.

### SwinUMamba
```bash
nnUNetv2_predict -i ./data/nnUNet_raw/Dataset417_ISIC2017_Task1/imagesTs -o ./data/nnUNet_results/Dataset417_ISIC2017_Task1/nnUNetTrainerSwinUMamba__nnUNetPlans__2d/fold_all/prediction -d 417 -c 2d -f all -tr nnUNetTrainerSwinUMamba --disable_tta
```

Use Dataset402_ISIC2016_Task1, Dataset417_ISIC2017_Task1, or Dataset500_ISIC2018_Task1 with the corresponding dataset IDs (402, 417, 500).

## Evaluation

`evaluation/eval_isic.py` is configured via constants at the top of the file rather than command-line flags. Edit `GT_DIR`, `PRED_DIR`, `OUTPUT_CSV`, and `OUTPUT_SUMMARY` for the dataset and trainer you want to evaluate, then run:

```bash
python evaluation/eval_isic.py
```
