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
  --ir D:\datasets\M3FD\Test\ir `
  --it D:\datasets\M3FD\Test\vi `
  --vi D:\datasets\M3FD\Test\vi_warp `
  --ckpt-reg Pretrain\clrfnet_registration.pth `
  --ckpt-fuse Pretrain\clrfnet_fusion.pth `
  --output outputs\test
```

## Data layout

```text
data/M3FD/
|-- Train/
|   |-- ir/
|   |-- vi/
|   `-- vi_warp/
`-- Test/
    |-- ir/
    |-- vi/
    `-- vi_warp/
```

Training data paths must be supplied with `--ir`, `--it`, and `--vi`.
Here, `--it` denotes the aligned visible target and `--vi` denotes the deformed
moving image (`vi_warp`).

## Installation

```powershell
pip install -r requirements.txt
```

## Test

```powershell
python Test\test_reg_co_fusion.py `
  --ir D:\datasets\M3FD\Test\ir `
  --it D:\datasets\M3FD\Test\vi `
  --vi D:\datasets\M3FD\Test\vi_warp `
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
  --reference data\M3FD\Test\vi `
  --output outputs\test\registration_metrics.csv
```

## Data utilities

Generate a deformed moving-image directory (the default `heavy` level uses
Gaussian sigma 16; `middle` and `light` use 24 and 32):

```powershell
python data\generate_affine_deform_data.py `
  --visible data\M3FD\Train\vi `
  --output data\M3FD\Train\vi_warp `
  --level heavy
```

Restore color to fused luminance images from the visible-image chrominance:

```powershell
python data\fuse_Ycbcr_rgb.py `
  --fused-y outputs\test\fused `
  --visible data\M3FD\Test\vi `
  --output outputs\test\fused_rgb
```

## Train

```powershell
python Train\train_reg_co_fusion_sa.py `
  --ir D:\datasets\M3FD\Train\ir `
  --it D:\datasets\M3FD\Train\vi `
  --vi D:\datasets\M3FD\Train\vi_warp
```

Training writes model-only checkpoints to `outputs/train`; optimizer states are
not saved.
