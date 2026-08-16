"""Colorize fused luminance with chrominance from visible images."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fused-y", type=Path, required=True)
    parser.add_argument("--visible", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_image(path, flag):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)
    if image is None:
        raise ValueError(f"Invalid image: {path}")
    return image


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".png"
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        raise ValueError(f"Unsupported output format: {suffix}")
    encoded.tofile(path)


def main(args):
    fused_paths = sorted(path for path in args.fused_y.iterdir() if path.is_file())
    for fused_path in fused_paths:
        visible_path = args.visible / fused_path.name
        fused_y = read_image(fused_path, cv2.IMREAD_GRAYSCALE)
        visible_bgr = read_image(visible_path, cv2.IMREAD_COLOR)
        if fused_y.shape != visible_bgr.shape[:2]:
            raise ValueError(f"Image-size mismatch: {fused_path.name}")
        visible_ycrcb = cv2.cvtColor(visible_bgr, cv2.COLOR_BGR2YCrCb)
        fused_ycrcb = visible_ycrcb.copy()
        fused_ycrcb[..., 0] = fused_y
        fused_bgr = cv2.cvtColor(fused_ycrcb, cv2.COLOR_YCrCb2BGR)
        write_image(args.output / fused_path.name, fused_bgr)


if __name__ == "__main__":
    main(parse_args())
