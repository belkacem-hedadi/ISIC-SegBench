# MSVM-UNet

MSVM-UNet for skin lesion segmentation on ISIC 2016, 2017 and 2018.

> **Incomplete:** this project will not run until the two files below are added.

| Missing file | Must expose |
| --- | --- |
| `models/MSVM_UNet/__init__.py` | the `MSVM_UNet` model class |
| `models/MSVM_UNet/vmamba/__init__.py` | `ENCODERS` and `VSSM` |

Copy them from your original `models/Mamba/MSVM_UNet/` folder, together with any other files or pretrained weights they load. The package now lives in `models/MSVM_UNet/`, so update any `models.Mamba.` import paths.

## Setup

Needs Linux, an NVIDIA GPU and CUDA. Install a CUDA build of PyTorch first, then the requirements and the selective-scan kernel from [VMamba](https://github.com/MzeroMiko/VMamba):

```bash
pip install -r requirements.txt
git clone https://github.com/MzeroMiko/VMamba.git
cd VMamba/kernels/selective_scan && pip install .
```

## Data

Point `--base_dir` at the folder that holds the official ISIC folders for one year:

```text
isic2016
    ISBI2016_ISIC_Part1_Training_Data/
    ISBI2016_ISIC_Part1_Training_GroundTruth/
    ISBI2016_ISIC_Part1_Test_Data/
    ISBI2016_ISIC_Part1_Test_GroundTruth/

isic2017
    ISIC-2017_Training_Data/
    ISIC-2017_Training_Part1_GroundTruth/
    ISIC-2017_Validation_Data/
    ISIC-2017_Validation_Part1_GroundTruth/
    ISIC-2017_Test_v2_Data/
    ISIC-2017_Test_v2_Part1_GroundTruth/

isic2018
    ISIC2018_Task1-2_Training_Input/
    ISIC2018_Task1_Training_GroundTruth/
    ISIC2018_Task1-2_Validation_Input/
    ISIC2018_Task1_Validation_GroundTruth/
    ISIC2018_Task1-2_Test_Input/
    ISIC2018_Task1_Test_GroundTruth/
```

ISIC 2016 has no official validation set, so 20% of its training images are held out (seed 42).

`--dataset_name isic18` is also supported for file lists: `train.txt`, `val.txt`, `images/` and `masks/0/`.

## Usage

Train:

```bash
python main.py --dataset_name isic2018 --base_dir ./data/ISIC2018 --gpu 0
```

Test the best checkpoint:

```bash
python main.py --dataset_name isic2018 --base_dir ./data/ISIC2018 --gpu 0 --just_for_test --do_bootstrap
```

Swap in `isic2016` or `isic2017` as needed. `--gpu` defaults to `7`, so set it for your machine. Other defaults: 100 epochs, batch size 8, learning rate 0.01, image size 256, seed 42.
