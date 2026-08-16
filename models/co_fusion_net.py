"""Compact final CoFusionNet implementation used by the saved checkpoint."""

import torch
import torch.nn as nn
import torch.nn.functional as functional


def group_count(channels, preferred=8):
    for groups in range(preferred, 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvGNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, groups=None):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )
        self.gn = nn.GroupNorm(groups or group_count(out_channels), out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, image):
        return self.activation(self.gn(self.conv(image)))


class ResBlockGN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        groups = group_count(channels)
        self.conv1 = ConvGNReLU(channels, channels, groups=groups)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, features):
        return self.activation(features + self.conv2(self.conv1(features)))


class HFInjector(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Conv2d(channels, channels, 1, bias=False)
        self.gate = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.Sigmoid())

    def forward(self, high_frequency):
        return self.gate(self.reduce(high_frequency)) * high_frequency


class ChannelAttentionSimple(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, features):
        return self.sigmoid(self.fc(features))


class SpatialAttentionSimple(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1, kernel_size, padding=kernel_size // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, features):
        average = features.mean(1, keepdim=True)
        maximum = features.max(1, keepdim=True).values
        return self.sigmoid(self.conv(torch.cat((average, maximum), dim=1)))


class CrossFusionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        groups = group_count(channels)
        self.ir_conv = ConvGNReLU(channels, channels, groups=groups)
        self.vi_conv = ConvGNReLU(channels, channels, groups=groups)
        self.ca_ir = ChannelAttentionSimple(channels)
        self.ca_vi = ChannelAttentionSimple(channels)
        self.sa_ir = SpatialAttentionSimple()
        self.sa_vi = SpatialAttentionSimple()
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, infrared, visible):
        infrared = self.ir_conv(infrared)
        visible = self.vi_conv(visible)
        infrared = infrared * self.ca_ir(infrared) * self.sa_ir(infrared)
        visible = visible * self.ca_vi(visible) * self.sa_vi(visible)
        return self.fuse(torch.cat((infrared, visible), dim=1))


class SmallDecoder(nn.Module):
    def __init__(self, in_channels, middle_channels=32, out_channels=1):
        super().__init__()
        groups = group_count(middle_channels)
        self.net = nn.Sequential(
            ConvGNReLU(in_channels, middle_channels, groups=groups),
            ResBlockGN(middle_channels),
            nn.Conv2d(middle_channels, out_channels, 3, padding=1),
        )

    def forward(self, features):
        return self.net(features)


class ModalityBalancer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels // 2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2, 1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 2, 1),
        )

    def forward(self, infrared, visible):
        features = torch.cat((infrared, visible), dim=1)
        global_score = self.fc(self.pool(features))
        spatial_score = self.spatial(features)
        weights = torch.softmax(global_score.expand_as(spatial_score) + spatial_score, dim=1)
        return weights[:, :1], weights[:, 1:]


class CLRFFusionNet(nn.Module):
    def __init__(self, in_ir_ch=8, in_vi_ch=8, lap_ch=1, feat_channels=32):
        super().__init__()
        channels = feat_channels
        self.pre_ir = nn.Sequential(
            nn.Conv2d(in_ir_ch, channels, 3, padding=1, bias=False),
            nn.GroupNorm(group_count(channels), channels),
            nn.ReLU(True),
        )
        self.pre_vi = nn.Sequential(
            nn.Conv2d(in_vi_ch, channels, 3, padding=1, bias=False),
            nn.GroupNorm(group_count(channels), channels),
            nn.ReLU(True),
        )
        self.pre_lap = nn.Conv2d(lap_ch, channels, 3, padding=1, bias=False)
        self.cross_block = CrossFusionBlock(channels)
        self.modbal = ModalityBalancer(channels)
        self.hf_injector = HFInjector(channels)
        self.hf_gain = nn.Parameter(torch.tensor(1.0))
        self.ca = ChannelAttentionSimple(channels, reduction=8)
        self.refine = nn.Sequential(ResBlockGN(channels), ResBlockGN(channels))
        self.decoder = SmallDecoder(
            channels, middle_channels=channels, out_channels=1
        )
        self.vi_skip = nn.Conv2d(in_vi_ch, 1, kernel_size=1, bias=False)
        self.gamma_vi = nn.Parameter(torch.tensor(0.5))

        # Retained for strict compatibility with the published checkpoint.
        self.w_ir = nn.Parameter(torch.tensor(0.45))
        self.w_vi = nn.Parameter(torch.tensor(0.55))

    def forward(self, warped_visible, fixed_infrared, laplacian_detail):
        visible = self.pre_ir(warped_visible)
        infrared = self.pre_vi(fixed_infrared)
        detail = functional.interpolate(
            laplacian_detail,
            size=infrared.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        detail = self.hf_injector(self.pre_lap(detail)) * self.hf_gain
        fused = self.cross_block(infrared, visible)
        infrared_weight, visible_weight = self.modbal(infrared, visible)
        fused = fused + infrared * infrared_weight + visible * visible_weight + detail
        fused = self.refine(fused * self.ca(fused))
        decoded = self.decoder(fused)
        skip = self.vi_skip(
            functional.interpolate(
                warped_visible,
                size=decoded.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        return decoded + self.gamma_vi * skip


# Backward-compatible name for older scripts and released checkpoints.
CoFusionNet = CLRFFusionNet
