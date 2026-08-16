"""Fusion loss used by the third experiment."""

import torch
import torch.nn as nn
import torch.nn.functional as functional
from monai.losses.ssim_loss import SSIMLoss


class SobelGradient(nn.Module):
    def __init__(self):
        super().__init__()
        horizontal = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        )
        vertical = torch.tensor(
            [[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32
        )
        self.register_buffer("horizontal", horizontal[None, None])
        self.register_buffer("vertical", vertical[None, None])

    def forward(self, image):
        horizontal = functional.conv2d(image, self.horizontal, padding=1)
        vertical = functional.conv2d(image, self.vertical, padding=1)
        return horizontal.abs() + vertical.abs()


class FusionSALoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ssim = SSIMLoss(spatial_dims=2)
        self.sobel = SobelGradient()
        self.l1 = nn.L1Loss()

    def forward(self, fused, infrared, visible):
        infrared_ssim = self.ssim(fused, infrared)
        visible_ssim = self.ssim(fused, visible)
        fused_gradient = self.sobel(fused)
        source_gradient = torch.maximum(
            self.sobel(infrared), self.sobel(visible)
        )
        gradient_loss = self.l1(fused_gradient, source_gradient)
        intensity_loss = self.l1(fused, torch.maximum(infrared, visible))
        total = (
            infrared_ssim
            + visible_ssim
            + 20.0 * gradient_loss
            + 6.0 * intensity_loss
        )
        return total, infrared_ssim, visible_ssim
