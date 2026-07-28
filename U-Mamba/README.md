# U-Mamba for Medical Image Segmentation

This folder contains the implementation of **U-Mamba** for skin lesion segmentation using **nnU-Net v2** on:

- ISIC 2016 (Dataset601_ISIC2016_Task1)
- ISIC 2017 (Dataset417_ISIC2017_Task1)
- ISIC 2018 (Dataset600_ISIC2018_Task1)

Supports:
- nnUNetTrainerUMambaBot
- nnUNetTrainerUMambaEnc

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
nnUNetv2_plan_and_preprocess -d 601 --verify_dataset_integrity
nnUNetv2_plan_and_preprocess -d 417 --verify_dataset_integrity
nnUNetv2_plan_and_preprocess -d 600 --verify_dataset_integrity
```

## Training

### UMambaBot
```bash
nnUNetv2_train 601 2d all -tr nnUNetTrainerUMambaBot
nnUNetv2_train 417 2d all -tr nnUNetTrainerUMambaBot
nnUNetv2_train 600 2d all -tr nnUNetTrainerUMambaBot
```

### UMambaEnc
```bash
nnUNetv2_train 601 2d all -tr nnUNetTrainerUMambaEnc
nnUNetv2_train 417 2d all -tr nnUNetTrainerUMambaEnc
nnUNetv2_train 600 2d all -tr nnUNetTrainerUMambaEnc
```

## Prediction

Replace dataset IDs and trainer as needed.

### UMambaBot
```bash
nnUNetv2_predict -i ./data/nnUNet_raw/Dataset417_ISIC2017_Task1/imagesTs -o ./data/nnUNet_results/Dataset417_ISIC2017_Task1/nnUNetTrainerUMambaBot__nnUNetPlans__2d/fold_all/prediction -d 417 -c 2d -f all -tr nnUNetTrainerUMambaBot --disable_tta
```

### UMambaEnc
```bash
nnUNetv2_predict -i ./data/nnUNet_raw/Dataset417_ISIC2017_Task1/imagesTs -o ./data/nnUNet_results/Dataset417_ISIC2017_Task1/nnUNetTrainerUMambaEnc__nnUNetPlans__2d/fold_all/prediction -d 417 -c 2d -f all -tr nnUNetTrainerUMambaEnc --disable_tta
```

Use Dataset601_ISIC2016_Task1, Dataset417_ISIC2017_Task1, or Dataset600_ISIC2018_Task1 with the corresponding dataset IDs (601, 417, 600).

## Evaluation

Example (UMambaBot):

```bash
python evaluation/eval_isic_umamba.py --gt_dir ./data/nnUNet_raw/Dataset417_ISIC2017_Task1/labelsTs --pred_dir ./data/nnUNet_results/Dataset417_ISIC2017_Task1/nnUNetTrainerUMambaBot__nnUNetPlans__2d/fold_all/prediction
```

Example (UMambaEnc):

```bash
python evaluation/eval_isic_umamba.py --gt_dir ./data/nnUNet_raw/Dataset417_ISIC2017_Task1/labelsTs --pred_dir ./data/nnUNet_results/Dataset417_ISIC2017_Task1/nnUNetTrainerUMambaEnc__nnUNetPlans__2d/fold_all/prediction
```
