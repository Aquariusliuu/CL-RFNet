"""Evaluate registered images with MSE, NCC, LNCC, and MI."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registered", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("registration_metrics.csv"))
    parser.add_argument("--lncc-window", type=int, default=17)
    parser.add_argument("--mi-bins", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def read_grayscale(path, device):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Invalid image: {path}")
    return torch.from_numpy(image.copy()).to(device=device, dtype=torch.float32)[None, None] / 255.0


def mse(registered, reference):
    return functional.mse_loss(registered, reference)


def ncc(registered, reference, epsilon=1e-6):
    registered = registered.flatten(1)
    reference = reference.flatten(1)
    registered = registered - registered.mean(dim=1, keepdim=True)
    reference = reference - reference.mean(dim=1, keepdim=True)
    numerator = (registered * reference).mean(dim=1)
    denominator = torch.sqrt(
        registered.square().mean(dim=1) * reference.square().mean(dim=1) + epsilon
    )
    return (numerator / denominator).mean()


def lncc(registered, reference, window=17, epsilon=1e-5):
    kernel = torch.ones(1, 1, window, window, device=registered.device)
    padding = window // 2
    area = float(window * window)
    reg_sum = functional.conv2d(registered, kernel, padding=padding)
    ref_sum = functional.conv2d(reference, kernel, padding=padding)
    reg_mean, ref_mean = reg_sum / area, ref_sum / area
    cross = functional.conv2d(registered * reference, kernel, padding=padding)
    cross = cross - ref_mean * reg_sum - reg_mean * ref_sum + reg_mean * ref_mean * area
    reg_var = functional.conv2d(registered.square(), kernel, padding=padding)
    reg_var = reg_var - 2 * reg_mean * reg_sum + reg_mean.square() * area
    ref_var = functional.conv2d(reference.square(), kernel, padding=padding)
    ref_var = ref_var - 2 * ref_mean * ref_sum + ref_mean.square() * area
    return (cross.square() / (reg_var * ref_var + epsilon)).mean()


def mutual_information(registered, reference, bins=256, epsilon=1e-12):
    registered_bin = (registered.clamp(0, 1) * (bins - 1)).long().flatten()
    reference_bin = (reference.clamp(0, 1) * (bins - 1)).long().flatten()
    joint = torch.bincount(
        registered_bin * bins + reference_bin, minlength=bins * bins
    ).float().reshape(bins, bins)
    joint = joint / joint.sum()
    registered_prob = joint.sum(dim=1, keepdim=True)
    reference_prob = joint.sum(dim=0, keepdim=True)
    independent = registered_prob * reference_prob
    valid = joint > 0
    return (joint[valid] * torch.log((joint[valid] + epsilon) / (independent[valid] + epsilon))).sum()


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def main(args):
    device = select_device(args.device)
    registered_paths = sorted(
        path for path in args.registered.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    rows = []
    for registered_path in registered_paths:
        reference_path = args.reference / registered_path.name
        registered = read_grayscale(registered_path, device)
        reference = read_grayscale(reference_path, device)
        if registered.shape != reference.shape:
            raise ValueError(f"Image-size mismatch: {registered_path.name}")
        rows.append(
            {
                "image": registered_path.name,
                "MSE": mse(registered, reference).item(),
                "NCC": ncc(registered, reference).item(),
                "LNCC": lncc(registered, reference, args.lncc_window).item(),
                "MI": mutual_information(registered, reference, args.mi_bins).item(),
            }
        )
    if not rows:
        raise RuntimeError("No registered images were found")
    average = {key: float(np.mean([row[key] for row in rows])) for key in ("MSE", "NCC", "LNCC", "MI")}
    rows.append({"image": "Average", **average})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=("image", "MSE", "NCC", "LNCC", "MI"))
        writer.writeheader()
        writer.writerows(rows)
    print("Average " + ", ".join(f"{key}={value:.5f}" for key, value in average.items()))
    print(f"Saved metrics to {args.output}")


if __name__ == "__main__":
    main(parse_args())
