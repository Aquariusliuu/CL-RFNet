# CL-RFNet

Official PyTorch implementation of **CL-RFNet: A Contrastive Closed-Loop
Framework for Multimodal Image Registration and Fusion via High-Frequency
Prompting**.

CL-RFNet contains a forward registration-to-fusion path and a backward
contrastive-feedback path. The registration branch combines geometric position
embedding (GPE), geometric self/cross attention, SoftBBS correspondence and a
progressive coarse-to-fine decoder with residual registration attention blocks
(RRAB). The fusion branch contains a Modality Balancer, Feature Aggregation
Core, High-Frequency Injector (HFInjector), and a refinement multi-branch
decoder.

## Repository structure

- `Train/train_reg_co_fusion_sa.py`: end-to-end CL-RFNet training.
- `Test/test_reg_co_fusion.py`: registration and fusion inference.
- `models/`: registration and fusion networks.
- `loss/`: registration, fusion, and contrastive distance-ratio losses.
- `dataloader/`: paired image loading and negative deformation generation.
- `data/`: offline deformation generation and YCbCr-to-RGB utilities.
- `Evaluation/metrics.py`: registration metrics used in the paper.
- `Pretrain/`: pretrained registration and fusion weights on M3FD.

## Pretrained models

The M3FD pretrained weights are included in this repository:

```text
Pretrain/clrfnet_registration.pth
Pretrain/clrfnet_fusion.pth
```

Use them for inference with:

```powershell
python Test\test_reg_co_fusion.py `
  --ir path\to\infrared `
  --it path\to\ground_truth_visible `
  --vi path\to\warped_visible `
  --ckpt-reg Pretrain\clrfnet_registration.pth `
  --ckpt-fuse Pretrain\clrfnet_fusion.pth `
  --output outputs\test
```

## Input paths

All image directories are supplied by the user:

- `--ir`: infrared image directory.
- `--it`: ground-truth visible image directory aligned with the infrared images.
- `--vi`: warped visible image directory to be registered.

Images in the three directories must use matching file names.

## Installation

```powershell
pip install -r requirements.txt
```

## Test

```powershell
python Test\test_reg_co_fusion.py `
  --ir path\to\infrared `
  --it path\to\ground_truth_visible `
  --vi path\to\warped_visible `
  --ckpt-reg Pretrain\clrfnet_registration.pth `
  --ckpt-fuse Pretrain\clrfnet_fusion.pth `
  --output outputs\test
```

Registered and fused images are written to `outputs/test`.

## Registration metrics

The paper reports MSE, NCC, LNCC, and MI for registration. Evaluate a result
directory against its aligned reference directory with:

```powershell
python Evaluation\metrics.py `
  --registered outputs\test\registered `
  --reference path\to\ground_truth_visible `
  --output outputs\test\registration_metrics.csv
```

## Data utilities

Generate a deformed moving-image directory (the default `heavy` level uses
Gaussian sigma 16; `middle` and `light` use 24 and 32):

```powershell
python data\generate_affine_deform_data.py `
  --visible path\to\ground_truth_visible `
  --output path\to\warped_visible `
  --level heavy
```

Restore color to fused luminance images from the visible-image chrominance:

```powershell
python data\fuse_Ycbcr_rgb.py `
  --fused-y outputs\test\fused `
  --visible path\to\ground_truth_visible `
  --output outputs\test\fused_rgb
```

## Train

```powershell
python Train\train_reg_co_fusion_sa.py `
  --ir path\to\infrared `
  --it path\to\ground_truth_visible `
  --vi path\to\warped_visible
```

Training writes model-only checkpoints to `outputs/train`; optimizer states are
not saved.
