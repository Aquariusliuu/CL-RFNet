"""End-to-end evaluation for CL-RFNet."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataloader.joint_data import JointTestData
from models.co_fusion_net import CLRFFusionNet
from models.mpdrnet import CLRFRegistrationNet

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate CL-RFNet registration and fusion"
    )
    parser.add_argument(
        "--it",
        type=Path,
        default=PROJECT_ROOT / "data" / "M3FD" / "Test" / "vi",
        help="Aligned moving-image target directory",
    )
    parser.add_argument(
        "--vi",
        type=Path,
        default=PROJECT_ROOT / "data" / "M3FD" / "Test" / "vi_warp",
        help="Deformed moving visible image directory (I_m)",
    )
    parser.add_argument(
        "--ir",
        type=Path,
        default=PROJECT_ROOT / "data" / "M3FD" / "Test" / "ir",
        help="Fixed infrared image directory (I_f)",
    )
    parser.add_argument(
        "--ckpt-reg",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "clrfnet_registration.pth",
    )
    parser.add_argument(
        "--ckpt-fuse",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "clrfnet_fusion.pth",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "outputs" / "test"
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def local_correlation(moving, fixed, patch_size=32):
    """Return a dense local correlation map with input-size preservation."""
    moving = moving.float()
    fixed = fixed.float()
    height, width = moving.shape[-2:]
    padding = patch_size // 2

    def local_mean(image):
        image = functional.pad(
            image, (padding, padding, padding, padding), mode="reflect"
        )
        pooled = functional.avg_pool2d(image, patch_size, stride=1)
        return pooled[..., :height, :width]

    moving_mean = local_mean(moving)
    fixed_mean = local_mean(fixed)
    moving_std = torch.sqrt(local_mean(moving**2) - moving_mean**2 + 1e-5)
    fixed_std = torch.sqrt(local_mean(fixed**2) - fixed_mean**2 + 1e-5)
    correlation = (
        local_mean(moving * fixed) - moving_mean * fixed_mean
    ) / (moving_std * fixed_std)
    return correlation.clamp(-1, 1)


def load_state_dict(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def save_tensor_image(tensor, path):
    image = tensor.detach().squeeze().cpu().clamp(0, 1).numpy()
    if image.ndim == 3:
        image = np.moveaxis(image, 0, -1)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.round(image * 255).astype(np.uint8))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate(registration_network, fusion_network, loader, output, device):
    registration_network.eval()
    fusion_network.eval()
    registration_dir = output / "registered"
    fusion_dir = output / "fused"

    artifact_correlations, global_correlations, elapsed_times = [], [], []

    for (fixed_image, aligned_moving, deformed_moving), paths in tqdm(loader):
        fixed_image = fixed_image.to(device, non_blocking=True)
        aligned_moving = aligned_moving.to(device, non_blocking=True)
        deformed_moving = deformed_moving.to(device, non_blocking=True)
        file_names = [Path(path).name for path in paths[0]]

        synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            (
                registered_moving,
                _,
                _,
                _,
                registered_moving_encoding,
                fixed_encoding,
                fixed_feature,
                warp_heavy_feature,
                warp_middle_feature,
                warp_light_feature,
                high_resolution_detail,
            ) = registration_network(
                aligned_moving,
                fixed_image,
                deformed_moving,
                deformed_moving,
                deformed_moving,
            )

            moving_batch = torch.cat(
                (
                    registered_moving_encoding,
                    fixed_feature,
                    warp_heavy_feature,
                    warp_middle_feature,
                    warp_light_feature,
                ),
                dim=0,
            )
            fused_batch = fusion_network(
                moving_batch,
                fixed_encoding.repeat(5, 1, 1, 1),
                high_resolution_detail.repeat(5, 1, 1, 1),
            )
            batch_size = registered_moving_encoding.shape[0]
            fused, _, _, _, _ = torch.split(fused_batch, batch_size, dim=0)

            residual = torch.abs(registered_moving - fixed_image)
            correlation = local_correlation(registered_moving, fixed_image)
            threshold = torch.quantile(residual.flatten(1), 0.8, dim=1)
            mask = residual > threshold[:, None, None, None]
            artifact_lcc = (correlation * mask).flatten(1).sum(1) / (
                mask.flatten(1).sum(1) + 1e-5
            )
            artifact_correlations.extend(artifact_lcc.cpu().tolist())
            global_correlations.extend(correlation.flatten(1).mean(1).cpu().tolist())

        synchronize(device)
        elapsed_times.append(time.perf_counter() - start)

        for index, file_name in enumerate(file_names):
            save_tensor_image(registered_moving[index], registration_dir / file_name)
            save_tensor_image(fused[index], fusion_dir / file_name)

    if not elapsed_times:
        raise RuntimeError("The test data loader is empty.")
    print(f"Global alignment LCC: {statistics.mean(global_correlations):.4f}")
    print(
        "Artifact-region alignment LCC: "
        f"{statistics.mean(artifact_correlations):.4f}"
    )
    measured_times = elapsed_times[1:] or elapsed_times
    print(f"Average inference time: {statistics.mean(measured_times):.4f} s")

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = JointTestData(args.ir, args.it, args.vi)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
        num_workers=args.num_workers,
    )

    registration_network = CLRFRegistrationNet().to(device)
    fusion_network = CLRFFusionNet(feat_channels=16).to(device)
    registration_network.load_state_dict(load_state_dict(args.ckpt_reg, device))
    fusion_network.load_state_dict(load_state_dict(args.ckpt_fuse, device))
    evaluate(registration_network, fusion_network, loader, args.output, device)


if __name__ == "__main__":
    main(parse_args())
