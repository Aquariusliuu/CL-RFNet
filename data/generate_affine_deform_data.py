"""Generate CL-RFNet moving images with smooth random deformation fields."""

import argparse
from pathlib import Path

import cv2
import kornia
import numpy as np
import torch
import torch.nn.functional as functional
from kornia.filters.kernels import get_gaussian_kernel2d


SIGMA_BY_LEVEL = {"light": 32.0, "middle": 24.0, "heavy": 16.0}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visible", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--displacement-output", type=Path)
    parser.add_argument("--level", choices=SIGMA_BY_LEVEL, default="heavy")
    parser.add_argument("--kernel-size", type=int, default=101)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def read_grayscale(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Invalid image: {path}")
    return kornia.utils.image_to_tensor(image / 255.0).float().unsqueeze(0)


def smooth_deformation(image, kernel_size, sigma, generator):
    batch, _, height, width = image.shape
    noise = torch.rand(
        batch, 2, height, width, generator=generator, dtype=image.dtype
    ) * 2 - 1
    kernel = get_gaussian_kernel2d(
        (kernel_size, kernel_size), (sigma, sigma)
    )[None].to(image.dtype)
    displacement = torch.cat(
        (
            kornia.filters.filter2d(noise[:, :1], kernel, border_type="constant"),
            kornia.filters.filter2d(noise[:, 1:], kernel, border_type="constant"),
        ),
        dim=1,
    ).permute(0, 2, 3, 1)
    base_grid = kornia.utils.create_meshgrid(height, width).to(image.dtype)
    warped = functional.grid_sample(
        image,
        (base_grid + displacement).clamp(-1, 1),
        mode="bilinear",
        align_corners=False,
    )
    return warped, displacement


def save_grayscale(path, tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = tensor.squeeze().clamp(0, 1).numpy()
    success, encoded = cv2.imencode(path.suffix or ".png", np.uint8(image * 255))
    if not success:
        raise ValueError(f"Unsupported output format: {path.suffix}")
    encoded.tofile(path)


def main(args):
    if args.kernel_size % 2 == 0:
        raise ValueError("--kernel-size must be odd")
    generator = torch.Generator().manual_seed(args.seed)
    sigma = SIGMA_BY_LEVEL[args.level]
    visible_paths = sorted(
        path for path in args.visible.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    for visible_path in visible_paths:
        warped, displacement = smooth_deformation(
            read_grayscale(visible_path), args.kernel_size, sigma, generator
        )
        save_grayscale(args.output / visible_path.name, warped)
        if args.displacement_output:
            args.displacement_output.mkdir(parents=True, exist_ok=True)
            np.save(
                args.displacement_output / f"{visible_path.stem}_disp.npy",
                displacement.permute(0, 3, 1, 2).numpy(),
            )


if __name__ == "__main__":
    main(parse_args())
