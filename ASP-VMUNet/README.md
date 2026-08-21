# ASP-VMUNet

Official code for reproducing our results on ISIC 2016, 2017, and 2018
skin lesion segmentation, based on ASP-VMUNet: Atrous Shifted Parallel
Vision Mamba U-Net. The architecture pairs an atrous-scan, shift-round
Mamba branch with a supplementary CNN branch, fused via SE and SK
attention, in a 6-stage U-Net.

## Structure

```
model.py      
modules.py    
config.py     
engine.py     
evaluation
dataset.py    
utils.py      
train.py      
```

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

```bash
python train.py --dataset isic16
python train.py --dataset isic17
python train.py --dataset isic18
```

Each dataset defaults to the configuration used to produce the reported
results. A different configuration (e.g. for an ablation) can be
selected with `--config`:

```bash
python train.py --dataset isic18 --config setting_config_atrousv2_ULPSR_step2_CNN_SE_SK
```


