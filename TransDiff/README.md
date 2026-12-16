# TransDiff

Diffusion-based skin lesion segmentation on ISIC 2016, 2017 and 2018. A Swin Transformer encodes the image, and a DiT-B/2 denoises the mask latent of the Stable Diffusion VAE (`stabilityai/sd-vae-ft-mse`). At test time the mask is sampled from noise in 300 steps and decoded.

## Setup

```bash
pip install -r requirements.txt
```

The VAE weights are downloaded from Hugging Face on the first run, so the machine needs internet access then.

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

## Usage

```bash
python main.py --dataset_name isic2018 --base_dir ./data/ISIC2018
```

Swap in `isic2016` or `isic2017` as needed. The script trains for 100 epochs, validates every 10 epochs, then tests the best checkpoint on the test set with 5 bootstrap runs. The settings are fixed in `main.py`: batch size 8, AdamW with learning rate 1e-4, 300 diffusion steps, image size 256, seed 42. A CUDA GPU is strongly recommended.
