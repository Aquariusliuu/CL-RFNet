"""Paired training and test datasets for the third experiment."""

from pathlib import Path

import cv2
import kornia
import torch
import torch.nn as nn
import torch.nn.functional as functional
from kornia.filters.kernels import get_gaussian_kernel2d


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_paths(folder):
    return [path for path in sorted(Path(folder).glob("*")) if path.suffix.lower() in IMAGE_SUFFIXES]


def read_grayscale(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Invalid image: {path}")
    return kornia.utils.image_to_tensor(image / 255.0).float()


class AffineTransform(nn.Module):
    def __init__(self, degrees=0, translate=0.0, scale=1.0):
        super().__init__()
        self.transform = kornia.augmentation.RandomAffine(
            degrees,
            (translate, translate),
            (scale, scale),
            shear=None,
            return_transform=True,
            p=1,
        )

    @staticmethod
    def parameter_to_theta(parameter, width, height):
        theta = torch.zeros((parameter.shape[0], 2, 3), device=parameter.device)
        theta[:, 0, 0] = parameter[:, 0, 0]
        theta[:, 0, 1] = parameter[:, 0, 1] * height / width
        theta[:, 0, 2] = (
            parameter[:, 0, 2] * 2 / width
            + parameter[:, 0, 0]
            + parameter[:, 0, 1]
            - 1
        )
        theta[:, 1, 0] = parameter[:, 1, 0] * width / height
        theta[:, 1, 1] = parameter[:, 1, 1]
        theta[:, 1, 2] = (
            parameter[:, 1, 2] * 2 / height
            + parameter[:, 1, 0]
            + parameter[:, 1, 1]
            - 1
        )
        return theta

    def forward(self, image):
        _, _, height, width = image.shape
        warped, parameter = self.transform(image)
        theta = self.parameter_to_theta(parameter, width, height)
        base = kornia.utils.create_meshgrid(
            height, width, device=image.device
        ).to(image.dtype)
        grid = functional.affine_grid(theta, size=image.size(), align_corners=False)
        return warped, -(grid - base)


class ElasticTransform(nn.Module):
    def __init__(self, kernel_size=101, sigma=16, alpha=(1.0, 1.0)):
        super().__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.alpha = alpha

    def forward(self, image):
        batch_size, _, height, width = image.shape
        noise = torch.rand(
            batch_size, 2, height, width, device=image.device, dtype=image.dtype
        ) * 2 - 1
        kernel = get_gaussian_kernel2d(
            (self.kernel_size, self.kernel_size), (self.sigma, self.sigma)
        )[None].to(device=image.device, dtype=image.dtype)
        displacement_x = (
            kornia.filters.filter2d(
                noise[:, :1], kernel=kernel, border_type="constant"
            )
            * self.alpha[0]
        )
        displacement_y = (
            kornia.filters.filter2d(
                noise[:, 1:], kernel=kernel, border_type="constant"
            )
            * self.alpha[1]
        )
        displacement = torch.cat((displacement_x, displacement_y), dim=1).permute(
            0, 2, 3, 1
        )
        base = kornia.utils.create_meshgrid(
            height, width, device=image.device
        ).to(image.dtype)
        warped = functional.grid_sample(
            image,
            (base + displacement).clamp(-1, 1),
            mode="bilinear",
            align_corners=False,
        )
        return warped, displacement


def create_deformation(visible, sigma):
    affine = AffineTransform()
    elastic = ElasticTransform(kernel_size=101, sigma=sigma, alpha=(1.0, 1.0))
    visible_affine, affine_displacement = affine(visible.unsqueeze(0))
    visible_warped, elastic_displacement = elastic(visible_affine)
    return visible_warped, affine_displacement + elastic_displacement


class JointTrainData(torch.utils.data.Dataset):
    def __init__(self, ir_folder, target_folder, vi_folder, crop=lambda image: image):
        self.ir_paths = image_paths(ir_folder)
        self.target_paths = image_paths(target_folder)
        self.vi_paths = image_paths(vi_folder)
        self.crop = crop
        if not (len(self.ir_paths) == len(self.target_paths) == len(self.vi_paths)):
            raise ValueError("Training directories contain different image counts.")

    def __len__(self):
        return len(self.ir_paths)

    def __getitem__(self, index):
        infrared = read_grayscale(self.ir_paths[index])
        target = read_grayscale(self.target_paths[index])
        visible = read_grayscale(self.vi_paths[index])

        warp_light, displacement_light = create_deformation(visible, sigma=32)
        warp_middle, displacement_middle = create_deformation(visible, sigma=24)
        warp_heavy, displacement_heavy = create_deformation(visible, sigma=16)

        paired = torch.cat((visible, infrared), dim=0).unsqueeze(0)
        patch = torch.cat(
            (
                paired,
                warp_light,
                warp_middle,
                warp_heavy,
                displacement_light.permute(0, 3, 1, 2),
                displacement_middle.permute(0, 3, 1, 2),
                displacement_heavy.permute(0, 3, 1, 2),
            ),
            dim=1,
        )
        patch = self.crop(patch)
        (
            visible,
            infrared,
            warp_light,
            warp_middle,
            warp_heavy,
            displacement_light,
            displacement_middle,
            displacement_heavy,
        ) = torch.split(patch, (1, 1, 1, 1, 1, 2, 2, 2), dim=1)

        return (
            target,
            visible.squeeze(0),
            infrared.squeeze(0),
            warp_light.squeeze(0),
            warp_middle.squeeze(0),
            warp_heavy.squeeze(0),
            displacement_light.squeeze(0),
            displacement_middle.squeeze(0),
            displacement_heavy.squeeze(0),
        )


class JointTestData(torch.utils.data.Dataset):
    def __init__(self, ir_folder, target_folder, vi_folder):
        self.ir_paths = image_paths(ir_folder)
        self.target_paths = image_paths(target_folder)
        self.vi_paths = image_paths(vi_folder)
        if not (len(self.ir_paths) == len(self.target_paths) == len(self.vi_paths)):
            raise ValueError("Test directories contain different image counts.")

    def __len__(self):
        return len(self.ir_paths)

    def __getitem__(self, index):
        ir_path = self.ir_paths[index]
        target_path = self.target_paths[index]
        vi_path = self.vi_paths[index]
        if ir_path.name != vi_path.name:
            raise ValueError(f"Mismatched pair: {ir_path.name} != {vi_path.name}")
        return (
            (
                read_grayscale(ir_path),
                read_grayscale(target_path),
                read_grayscale(vi_path),
            ),
            (str(ir_path), str(target_path), str(vi_path)),
        )
