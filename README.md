# ISIC-SegBench: A Comprehensive Benchmark for Skin Lesion Segmentation

ISIC-SegBench benchmarks **39 segmentation architectures** — CNN, Transformer, Mamba/SSM, and diffusion/flow-based models — on the **ISIC 2016, 2017 and 2018** lesion boundary segmentation challenges under a single protocol: identical data splits, the same training budget (100 epochs, batch size 8), and the same evaluation code. Every model is trained and evaluated with the code in its folder, so any number in the tables below can be reproduced end to end.

Authors: B. Hedadi, S. E. Bekhouche, F. Dornaika, A. M. Djouamaa, A. Z. Sellam — University of the Basque Country (UPV/EHU), IKERBASQUE, University of Biskra, ISASI-CNR Lecce.

**Paper:** *ISIC-SegBench: A Comprehensive Benchmark for Skin Lesion Segmentation* (under review).

## Contents

- [Results](#results)
- [Model zoo and contents](#model-zoo-and-contents)
- [Datasets](#datasets)
- [Training and evaluation protocol](#training-and-evaluation-protocol)
- [Getting started](#getting-started)
- [Citation](#citation)

## Results

Dice (%) and HD95 (px) on the official ISIC test sets, mean ± std over five bootstrap-resampled inference passes (seeds 42, 123, 456, 789, 2024). Bold = best per column. mIoU, Accuracy, Precision, Recall and Specificity tables are in the paper.

| Model | Dice '16 | Dice '17 | Dice '18 | HD95 '16 | HD95 '17 | HD95 '18 | Download |
|---|---|---|---|---|---|---|---|
| [U-Net [31]](https://arxiv.org/abs/1505.04597) | 89.32 ± 0.79 | 82.48 ± 0.38 | 85.88 ± 0.39 | 16.21 ± 1.06 | 22.77 ± 1.07 | 22.13 ± 0.78 | [model]() |
| [UNet-EfficientNet-B0 [33]](https://proceedings.mlr.press/v97/tan19a.html) | 92.13 ± 0.42 | 84.40 ± 0.38 | 89.36 ± 0.42 | 10.40 ± 0.65 | 17.17 ± 0.65 | 15.03 ± 0.75 | [model]() |
| [U-Bench [34]](https://arxiv.org/abs/2510.07041) | 91.04 ± 0.64 | 83.15 ± 0.55 | 87.38 ± 0.55 | 14.83 ± 1.17 | 22.53 ± 0.46 | 21.78 ± 1.02 | [model]() |
| [Vision Transformer [7]](https://arxiv.org/abs/2010.11929) | 92.10 ± 0.33 | 85.65 ± 0.34 | 88.72 ± 0.08 | 210.56 ± 1.47 | 207.57 ± 1.54 | 212.81 ± 0.78 | [model]() |
| [SwinNet [22]](https://arxiv.org/abs/2204.05585) | 92.96 ± 0.57 | 86.82 ± 0.51 | 90.61 ± 0.28 | 3.76 ± 0.71 | 12.31 ± 0.98 | 7.59 ± 0.50 | [model]() |
| [Swin-UNet [4]](https://arxiv.org/abs/2105.05537) | 90.92 ± 0.40 | 82.86 ± 0.60 | 87.43 ± 0.30 | 45.63 ± 0.98 | 38.81 ± 0.69 | 47.03 ± 0.93 | [model]() |
| [TransUNet [6]](https://arxiv.org/abs/2102.04306) | 93.34 ± 0.64 | 82.97 ± 0.85 | 89.31 ± 0.55 | **1.74 ± 0.62** | 6.10 ± 0.52 | **2.95 ± 0.42** | [model]() |
| [TCSAFormer [40]](https://arxiv.org/abs/2508.04058) | 91.68 ± 0.40 | 83.63 ± 0.44 | 87.17 ± 0.16 | 14.27 ± 0.52 | 22.22 ± 0.72 | 23.15 ± 0.46 | [model]() |
| [ScaleFusionNet [29]](https://arxiv.org/abs/2503.03327) | 90.30 ± 0.38 | 81.66 ± 0.44 | 87.05 ± 0.50 | 6.44 ± 0.59 | 13.79 ± 0.52 | 10.74 ± 0.57 | [model]() |
| [EM-Net [46]](https://www.sciencedirect.com/science/article/abs/pii/S0957417425012904) | 91.16 ± 0.77 | 82.25 ± 0.38 | 88.92 ± 0.45 | 11.25 ± 1.14 | 18.23 ± 0.64 | 15.05 ± 0.61 | [model]() |
| [UltraLight VM-UNet [39]](https://arxiv.org/abs/2403.20035) | 90.22 ± 0.49 | 81.40 ± 0.79 | 85.74 ± 0.54 | 14.02 ± 0.70 | 23.64 ± 0.94 | 23.44 ± 1.06 | [model]() |
| [MUCM_Net [42]](https://arxiv.org/abs/2405.15925) | 90.33 ± 0.73 | 82.79 ± 0.59 | 87.18 ± 0.43 | 16.02 ± 1.22 | 21.73 ± 0.63 | 21.28 ± 0.78 | [model]() |
| [AC-MambaSeg [26]](https://arxiv.org/abs/2405.03011) | 91.19 ± 0.40 | 84.04 ± 0.57 | 86.12 ± 0.23 | 5.32 ± 0.26 | 11.54 ± 0.75 | 11.56 ± 0.43 | [model]() |
| [VM-UNet [32]](https://arxiv.org/abs/2402.02491) | 93.11 ± 0.37 | 83.08 ± 1.33 | 88.72 ± 0.32 | 11.89 ± 0.59 | 21.64 ± 1.10 | 17.49 ± 0.55 | [model]() |
| [VM-UNet V2 [43]](https://arxiv.org/abs/2403.09157) | 90.59 ± 0.31 | 83.19 ± 0.62 | 88.07 ± 0.27 | 5.74 ± 0.73 | 11.47 ± 0.72 | 7.89 ± 0.41 | [model]() |
| [ASP-VMUNet [1]](https://arxiv.org/abs/2503.19427) | 91.54 ± 0.38 | 84.80 ± 0.62 | 89.19 ± 0.37 | 12.57 ± 0.48 | 19.70 ± 0.73 | 17.67 ± 0.74 | [model]() |
| [CFM_UNet [27]](https://doi.org/10.1038/s41598-025-92010-y) | 89.71 ± 0.69 | 81.94 ± 0.41 | 86.13 ± 0.43 | 14.15 ± 0.60 | 22.30 ± 0.27 | 20.68 ± 0.84 | [model]() |
| [H-vmunet [38]](https://arxiv.org/abs/2403.13642) | 92.16 ± 0.44 | 85.06 ± 0.53 | 87.59 ± 0.51 | 5.73 ± 0.24 | 12.58 ± 0.66 | 10.76 ± 0.50 | [model]() |
| [SkinMamba [47]](https://arxiv.org/abs/2409.10890) | 91.31 ± 0.36 | 83.87 ± 0.43 | 88.13 ± 0.43 | 11.26 ± 0.35 | 17.86 ± 0.55 | 17.79 ± 0.67 | [model]() |
| [MedVKAN [45]](https://arxiv.org/abs/2505.11797) | 90.56 ± 1.14 | 83.25 ± 0.55 | 87.96 ± 0.29 | 14.63 ± 2.28 | 20.21 ± 0.62 | 19.40 ± 0.62 | [model]() |
| [MSVM_UNet [5]](https://arxiv.org/abs/2408.13735) | 90.12 ± 0.80 | 82.87 ± 0.23 | 87.73 ± 0.38 | 15.17 ± 1.41 | 22.53 ± 0.68 | 18.46 ± 0.47 | [model]() |
| [MK-UNet [44]](https://arxiv.org/abs/2501.02559) | 91.05 ± 0.73 | 83.88 ± 0.65 | 87.15 ± 0.38 | 71.27 ± 11.10 | 366.58 ± 12.02 | 228.67 ± 15.34 | [model]() |
| [DAMamba-B [17]](https://arxiv.org/abs/2502.12627) | 92.48 ± 0.28 | 86.47 ± 0.58 | 88.37 ± 0.51 | 74.07 ± 6.26 | 366.54 ± 14.01 | 207.71 ± 8.07 | [model]() |
| [Spatial-Mamba-B [41]](https://arxiv.org/abs/2410.15091) | 93.06 ± 0.26 | 89.03 ± 0.43 | 89.98 ± 0.49 | 67.34 ± 3.45 | 337.61 ± 14.44 | 203.72 ± 9.14 | [model]() |
| [MambaVision-B [9]](https://arxiv.org/abs/2407.08083) | 94.47 ± 0.33 | 89.20 ± 0.38 | 90.80 ± 0.37 | 50.03 ± 2.51 | 308.78 ± 12.14 | 165.14 ± 5.79 | [model]() |
| [U-Mamba-Bot [23]](https://arxiv.org/abs/2401.04722) | 91.55 ± 0.64 | 83.70 ± 0.47 | 87.30 ± 0.10 | 12.33 ± 0.81 | 21.35 ± 0.70 | 23.85 ± 0.61 | [model]() |
| [U-Mamba-Enc [23]](https://arxiv.org/abs/2401.04722) | 91.51 ± 0.71 | 83.44 ± 0.64 | 86.78 ± 0.23 | 12.27 ± 0.87 | 21.86 ± 0.83 | 23.92 ± 0.82 | [model]() |
| [Swin-UMamba [18]](https://arxiv.org/abs/2402.03302) | 91.97 ± 0.69 | 83.53 ± 0.82 | 87.83 ± 0.17 | 15.47 ± 1.02 | 24.78 ± 0.97 | 22.23 ± 0.57 | [model]() |
| [LEDNet-SwinUMamba [24]](https://doi.org/10.1038/s41598-026-38056-y) | **96.78 ± 0.15** | **94.25 ± 0.37** | **95.47 ± 0.24** | 2.40 ± 0.48 | **2.56 ± 0.30** | 3.12 ± 0.44 | [model]() |
| [LiteMamba-Bound [10]](https://doi.org/10.1016/j.ymeth.2025.01.008) | 90.97 ± 0.64 | 83.51 ± 0.25 | 88.23 ± 0.41 | 14.72 ± 0.73 | 21.68 ± 0.43 | 19.46 ± 0.52 | [model]() |
| [MambaLiteUNet [30]](https://arxiv.org/abs/2604.20286) | 92.51 ± 0.54 | 84.65 ± 0.71 | 86.81 ± 0.67 | 12.88 ± 0.76 | 21.45 ± 0.18 | 21.46 ± 1.01 | [model]() |
| [Aleatoric Uncertainty [25]](https://arxiv.org/abs/2507.22418) | 87.93 ± 0.26 | 79.09 ± 0.70 | 84.44 ± 0.82 | 4.61 ± 0.13 | 9.64 ± 0.57 | 7.90 ± 0.54 | [model]() |
| [MedSegDiff-V2 [37]](https://arxiv.org/abs/2301.11798) | 87.79 ± 0.34 | 78.75 ± 0.70 | 82.99 ± 0.33 | 12.69 ± 1.04 | 27.71 ± 0.96 | 18.37 ± 0.56 | [model]() |
| [DermoSegDiff [3]](https://doi.org/10.1007/978-3-031-46005-0_13) | 86.41 ± 0.63 | 79.61 ± 1.16 | 83.31 ± 1.35 | 7.10 ± 0.53 | 8.89 ± 0.50 | 7.82 ± 0.60 | [model]() |
| [Diff-SFCT [15]](https://doi.org/10.1109/BIBM58861.2023.10385510) | 90.29 ± 0.16 | 81.21 ± 0.54 | 88.19 ± 0.39 | 12.62 ± 0.46 | 21.95 ± 0.83 | 16.96 ± 0.82 | [model]() |
| [TransDiff [20]](https://doi.org/10.1007/s10489-024-05496-w) | 94.13 ± 0.37 | 92.10 ± 0.54 | 89.63 ± 0.82 | 13.08 ± 0.79 | 19.26 ± 0.75 | 22.21 ± 1.51 | [model]() |
| [SegDT-VAE-TAESD [2]](https://arxiv.org/abs/2507.15595) | 94.40 ± 0.48 | 92.47 ± 0.53 | 92.23 ± 0.72 | 13.05 ± 0.75 | 17.28 ± 0.82 | 17.14 ± 1.16 | [model]() |
| [SegDT-VAE-KL [2]](https://arxiv.org/abs/2507.15595) | 91.35 ± 0.82 | 92.34 ± 0.57 | 90.71 ± 0.64 | 17.82 ± 1.40 | 17.61 ± 0.88 | 19.90 ± 1.36 | [model]() |
| [SegDT-w/o-VAE [2]](https://arxiv.org/abs/2507.15595) | 93.99 ± 0.48 | 92.12 ± 0.37 | 90.18 ± 0.58 | 15.44 ± 0.97 | 18.18 ± 0.54 | 21.62 ± 0.79 | [model]() |

## Model zoo and contents

Each architecture lives in a self-contained folder with its training and evaluation code and ISIC 2016/2017/2018 dataset loaders. Params (M), FLOPs (G) and throughput (img/s, single-image inputs on an RTX 4090) are measured at each model's native input resolution.

| Model | Family | Folder | Params (M) | FLOPs (G) | Input | Throughput (img/s) |
|---|---|---|---|---|---|---|
| [U-Net [31]](https://arxiv.org/abs/1505.04597) | CNN | [`UNet-Baseline`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/UNet-Baseline) | 31.39 | 85.27 | 224×224 | 387.79 |
| [UNet-EfficientNet-B0 [33]](https://proceedings.mlr.press/v97/tan19a.html) | CNN | [`UNet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/UNet) | 6.25 | 4.53 | 224×224 | 204.77 |
| [U-Bench [34]](https://arxiv.org/abs/2510.07041) | CNN | [`U_Net`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/U_Net) | 34.53 | 131.19 | 224×224 | 350.16 |
| [Vision Transformer [7]](https://arxiv.org/abs/2010.11929) | Transformer | [`ViT`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/ViT) | 86.39 | 18.56 | 224×224 | 386.85 |
| [SwinNet [22]](https://arxiv.org/abs/2204.05585) | Transformer | [`SwinNet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/SwinNet) | 199.18 | 249.04 | 224×224 | 52.24 |
| [Swin-UNet [4]](https://arxiv.org/abs/2105.05537) | Transformer | [`SwinUNet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/SwinUNet) | 97.71 | 34.67 | 224×224 | 102.04 |
| [TransUNet [6]](https://arxiv.org/abs/2102.04306) | Hybrid CNN-Transformer | [`TransUNet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/TransUNet) | 105.28 | 50.73 | 224×224 | 37.11 |
| [TCSAFormer [40]](https://arxiv.org/abs/2508.04058) | Transformer | [`TCSAFormer`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/TCSAFormer) | 21.97 | 11.55 | 224×224 | 10.25 |
| [ScaleFusionNet [29]](https://arxiv.org/abs/2503.03327) | Hybrid CNN-Transformer | [`ScaleFusionNet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/ScaleFusionNet) | 71.14 | 12.07 | 224×224 | 56.95 |
| [EM-Net [46]](https://www.sciencedirect.com/science/article/abs/pii/S0957417425012904) | Hybrid CNN-Transformer | — | 112.96 | 69.9 | 224×224 | 25.78 |
| [UltraLight VM-UNet [39]](https://arxiv.org/abs/2403.20035) | Mamba/SSM | [`UltraLight_VM_UNet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/UltraLight_VM_UNet) | 0.049 | 0.13 | 256×256 | 50.01 |
| [MUCM_Net [42]](https://arxiv.org/abs/2405.15925) | Mamba/SSM | [`MUCM_Net`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/MUCM_Net) | 0.14 | 0.08 | 256×256 | 176.32 |
| [AC-MambaSeg [26]](https://arxiv.org/abs/2405.03011) | Mamba/SSM | [`AC_MambaSeg`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/AC_MambaSeg) | 7.99 | 2.09 | 256×256 | 24.22 |
| [VM-UNet [32]](https://arxiv.org/abs/2402.02491) | Mamba/SSM | [`VM-UNet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/VM-UNet) | 27.43 | 4.11 | 256×256 | 84.81 |
| [VM-UNet V2 [43]](https://arxiv.org/abs/2403.09157) | Mamba/SSM | [`VM-UNetV2`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/VM-UNetV2) | 22.77 | 4.4 | 256×256 | 54.34 |
| [ASP-VMUNet [1]](https://arxiv.org/abs/2503.19427) | Mamba/SSM | [`ASP-VMUNet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/ASP-VMUNet) | 4.27 | 2.14 | 256×256 | 6.9 |
| [CFM_UNet [27]](https://doi.org/10.1038/s41598-025-92010-y) | Mamba/SSM | [`CFM_UNet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/CFM_UNet) | 57.2 | 12.35 | 256×256 | 76.45 |
| [H-vmunet [38]](https://arxiv.org/abs/2403.13642) | Mamba/SSM | [`H_vmunet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/H_vmunet) | 8.97 | 2.7 | 256×256 | 8.91 |
| [SkinMamba [47]](https://arxiv.org/abs/2409.10890) | Mamba/SSM | [`SkinMamba`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/SkinMamba) | 14.08 | 5.09 | 256×256 | 46.53 |
| [MedVKAN [45]](https://arxiv.org/abs/2505.11797) | Mamba/SSM | [`MedVKAN`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/MedVKAN) | 51.87 | 28.25 | 256×256 | 72.12 |
| [MSVM_UNet [5]](https://arxiv.org/abs/2408.13735) | Mamba/SSM | [`MSVM_UNet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/MSVM_UNet) | 35.92 | 3.81 | 256×256 | 83.36 |
| [MK-UNet [44]](https://arxiv.org/abs/2501.02559) | Mamba/SSM | — | 0.32 | 0.66 | 256×256 | 196.07 |
| [DAMamba-B [17]](https://arxiv.org/abs/2502.12627) | Mamba/SSM | [`DAMamba`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/DAMamba) | 116.73 | 74.03 | 256×256 | 13.49 |
| [Spatial-Mamba-B [41]](https://arxiv.org/abs/2410.15091) | Mamba/SSM | [`Spatial-Mamba`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/Spatial-Mamba) | 96.31 | 15.84 | 256×256 | 58.56 |
| [MambaVision-B [9]](https://arxiv.org/abs/2407.08083) | Mamba/SSM | [`MambaVision`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/MambaVision) | 100.46 | 49.04 | 256×256 | 39.02 |
| [U-Mamba-Bot [23]](https://arxiv.org/abs/2401.04722) | Mamba/SSM | [`U-Mamba`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/U-Mamba) | 47.51 | 31.14 | 256×256 | 14.62 |
| [U-Mamba-Enc [23]](https://arxiv.org/abs/2401.04722) | Mamba/SSM | [`U-Mamba`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/U-Mamba) | 46.39 | 30.4 | 256×256 | 12.49 |
| [Swin-UMamba [18]](https://arxiv.org/abs/2402.03302) | Mamba/SSM | [`Swin-UMamba`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/Swin-UMamba) | 59.88 | 79.39 | 256×256 | 46.9 |
| [LEDNet-SwinUMamba [24]](https://doi.org/10.1038/s41598-026-38056-y) | Mamba/SSM | [`LEDNet-SwinUMamba`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/LEDNet-SwinUMamba) | 59.89 | 79.81 | 256×256 | 47.56 |
| [LiteMamba-Bound [10]](https://doi.org/10.1016/j.ymeth.2025.01.008) | Mamba/SSM | [`LiteMamba-Bound`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/LiteMamba-Bound) | 0.96 | 3.22 | 256×256 | 68.04 |
| [MambaLiteUNet [30]](https://arxiv.org/abs/2604.20286) | Mamba/SSM | [`MambaLiteUNet`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/MambaLiteUNet) | 0.91 | 0.62 | 256×256 | 49.04 |
| [Aleatoric Uncertainty [25]](https://arxiv.org/abs/2507.22418) | Diffusion/Flow | [`Aleatoric-Uncertainty`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/Aleatoric-Uncertainty) | 23.25 | 61.59 | 128×128 | 0.23 |
| [MedSegDiff-V2 [37]](https://arxiv.org/abs/2301.11798) | Diffusion | [`MedSegDiff`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/MedSegDiff) | 46 | 983 | 256×256 | 0.01 |
| [DermoSegDiff [3]](https://doi.org/10.1007/978-3-031-46005-0_13) | Diffusion | [`DermoSegDiff`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/DermoSegDiff) | 88.44 | 26.02 | 224×224 | 0.02 |
| [Diff-SFCT [15]](https://doi.org/10.1109/BIBM58861.2023.10385510) | Diffusion | [`DiffSFCT`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/DiffSFCT) | 212.72 | 162.65 | 224×224 | 1.74 |
| [TransDiff [20]](https://doi.org/10.1007/s10489-024-05496-w) | Diffusion | [`TransDiff`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/TransDiff) | 216.05 | 60.34 | 256×256 | 0.11 |
| [SegDT-VAE-TAESD [2]](https://arxiv.org/abs/2507.15595) | Rectified-Flow | — | 10.19 | 3.78 | 256×256 | 3.39 |
| [SegDT-VAE-KL [2]](https://arxiv.org/abs/2507.15595) | Diffusion | — | 10.19 | 3.78 | 256×256 | 0.13 |
| [SegDT-w/o-VAE [2]](https://arxiv.org/abs/2507.15595) | Rectified-Flow | — | 10.19 | 3.78 | 256×256 | 2.56 |

Notes:

- [`UNet-Baseline/`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/UNet-Baseline) is the from-scratch U-Net of the paper (31.39M parameters). [`UNet/`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/UNet) uses a pretrained EfficientNet-B0 encoder (6.25M), [`U_Net/`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/U_Net) is the U-Bench variant (34.53M).
- [`U-Mamba/`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/U-Mamba) covers both benchmark variants: `nnUNetTrainerUMambaBot` and `nnUNetTrainerUMambaEnc`.

## Datasets

| Dataset | Train | Validation | Test | Source |
|---|---|---|---|---|
| ISIC 2016 | 720 | 180 | 379 | [challenge page](https://challenge.isic-archive.com/landing/2016/) |
| ISIC 2017 | 2,000 | 150 | 600 | [challenge page](https://challenge.isic-archive.com/landing/2017/) |
| ISIC 2018 | 2,594 | 100 | 1,000 | [challenge page](https://challenge.isic-archive.com/landing/2018/45/) |

ISIC 2016 has no official validation split; its 900 training images were split 80/20 into train/validation, and the official 379-image test set was used only for final evaluation. Images are resized to each model's required input resolution; training uses random rotation and random flips.

## Training and evaluation protocol

| Setting | Value |
|---|---|
| Hardware | 1 × NVIDIA RTX 4090 |
| Epochs / batch size | 100 / 8 (all models) |
| Loss (deterministic models) | Dice + cross-entropy |
| Optimizer | AdamW for Transformer and Mamba models; Adam/SGD as prescribed for CNNs and generative models |
| Input resolution | 224×224 (CNN/Transformer, DermoSegDiff, Diff-SFCT), 128×128 (Aleatoric Uncertainty), 256×256 (Mamba family, MedSegDiff-V2, TransDiff, SegDT) |
| Metrics | Dice, mIoU, HD95, Accuracy, Precision, Recall, Specificity |

Each model is trained once. The best-on-validation checkpoint is selected (the test set is never used for selection), then five inference passes are run on bootstrap-resampled test sets (sampling with replacement, seeds 42, 123, 456, 789, 2024); reported values are the mean and sample standard deviation across passes.

## Getting started

Each folder is self-contained. Typical workflow:

```bash
git clone https://github.com/belkacem-hedadi/ISIC-SegBench.git
cd ISIC-SegBench/<folder>       # e.g. LEDNet-SwinUMamba
pip install -r requirements.txt
# point the dataset loader / config to your local ISIC copy
python train.py
python test.py
```

Three framework styles are present; each folder's README documents its exact commands:

1. **Self-contained PyTorch scripts** (most folders): set the dataset root in the config or dataset file, then run the train/test scripts.
2. **nnU-Net v2** ([`U-Mamba/`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/U-Mamba), [`Swin-UMamba/`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/Swin-UMamba)): run the provided dataset-conversion scripts, then `nnUNetv2_plan_and_preprocess` and `nnUNetv2_train` with the model's trainer (`nnUNetTrainerUMambaBot`, `nnUNetTrainerSwinUMamba`).
3. **MMSegmentation** ([`MambaVision/`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/MambaVision), [`Spatial-Mamba/`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/Spatial-Mamba), [`DAMamba/`](https://github.com/belkacem-hedadi/ISIC-SegBench/tree/main/DAMamba)): install mmengine/mmsegmentation plus the model's CUDA kernels, point `data_root` to your ISIC copy, and use the configs provided in the folder.

## Citation

If you use ISIC-SegBench (code, weights, or results), please cite:

```bibtex
@article{hedadi2026isicsegbench,
  title   = {ISIC-SegBench: A Comprehensive Benchmark for Skin Lesion Segmentation},
  author  = {Hedadi, Belkacem and Bekhouche, Salah Eddine and Dornaika, Fadi and Djouamaa, Ahmed Marouane and Sellam, Abdellah Zakaria},
  journal = {Under review},
  year    = {2026}
}
```

Each benchmarked architecture keeps its own license and citation — see the folder of the model you use, and cite the original paper (linked in the tables above) alongside this benchmark.

## License

Code is released for research purposes. Folders adapted from public implementations retain the license of the original project where one applies.
