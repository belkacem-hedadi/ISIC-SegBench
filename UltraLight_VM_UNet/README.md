# UltraLight_VM_UNet

Segmentation pipeline for UltraLight_VM_UNet, trained and evaluated on ISIC2016, ISIC2017, and ISIC2018.

## Contents

- `configs/` - `config_setting.py` is the active config that `train.py`/`test.py` import; it's currently set to ISIC2017. `config_setting_ISIC2016.py` and `config_setting_ISIC2018.py` hold the other two datasets' settings - copy the one you want into `config_setting.py` before running.
- `models/` - architecture definition. `UltraLight_VM_UNet.py` isn't included here yet (see note below).
- `data_preparation/` - one script per dataset, building `data_train.npy` / `mask_train.npy` / `data_val.npy` / `mask_val.npy` / `data_test.npy` / `mask_test.npy` for `loader.py`. Set the base path at the top of each script first.
- `loader.py` - `isic_loader` dataset class (normalization + train-time flip/rotate augmentation).
- `engine.py` - `train_one_epoch`, `val_one_epoch`, `test_one_epoch`.
- `utils.py` - seeding, logging, optimizer/scheduler factories, losses (`BCELoss`, `DiceLoss`, `BceDiceLoss`), and metrics (Dice, IoU, HD95).
- `train.py` - resumes from `checkpoints/latest.pth` if present, saves `best.pth`, and runs a final test with the best weights.
- `test.py` - standard evaluation, or `--bootstrap` for a 5-run bootstrap over multiple seeds.

## Usage

```bash
python data_preparation/Prepare_ISIC2017.py      # build the .npy splits
python train.py
python test.py --ckpt checkpoints/best-epoch<N>-loss<L>.pth
python test.py --ckpt checkpoints/best-epoch<N>-loss<L>.pth --bootstrap
```

## Missing file

`models/UltraLight_VM_UNet.py` wasn't part of the files provided for this reorganization. It needs to expose a class matching this constructor call from `train.py`/`test.py`:

```python
UltraLight_VM_UNet(
    num_classes=model_cfg['num_classes'],
    input_channels=model_cfg['input_channels'],
    c_list=model_cfg['c_list'],
    split_att=model_cfg['split_att'],
    bridge=model_cfg['bridge'],
)
```
