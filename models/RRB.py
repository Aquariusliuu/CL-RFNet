import torch
import torch.nn as nn


# class RRAB(nn.Module):
#     def __init__(self, channels):
#         super().__init__()
#
#         # Local detail
#         self.local = nn.Conv2d(channels, channels, 3, padding=1)
#
#         # Dilated structure restoration
#         self.dilated = nn.Conv2d(channels, channels, 3, padding=2, dilation=2)
#
#         # Edge extraction
#         self.edge_conv = nn.Sequential(
#             nn.Conv2d(channels, channels, 3, padding=1, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(channels, channels, 1)
#         )
#
#         # Fusion and residual
#         self.fuse = nn.Conv2d(channels * 3, channels, 1)
#         self.act = nn.ReLU(inplace=True)
#
#     def forward(self, x):
#         identity = x
#
#         # 1) local detail
#         f_local = self.act(self.local(x))
#
#         # 2) structural detail
#         f_dilated = self.act(self.dilated(x))
#
#         # 3) edge detail
#         f_edge = self.edge_conv(x)
#
#         # concat
#         f = torch.cat([f_local, f_dilated, f_edge], dim=1)
#
#         # fuse
#         f = self.fuse(f)
#
#         return f + identity


class RRAB(nn.Module):
    def __init__(self, channels):
        super().__init__()

        # learnable fusion
        self.fuse = nn.Conv2d(channels * 2, channels, 1)

        # high-frequency branch
        self.hf = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )

        # spatial attention
        self.satt = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, mov_warp, fix):
        # high-frequency enhancement (from fix)
        hf = self.hf(fix)

        # residual enhancement
        enhanced = mov_warp + hf

        # spatial attention from fix
        att = self.satt(fix)

        return enhanced * att + mov_warp * (1 - att)


class RRAB2(nn.Module):
    def __init__(self):
        super(RRAB2, self).__init__()

        # 输入通道 = 2（warp + raw）
        self.fuse = nn.Conv2d(2, 2, kernel_size=1)

        # 简单残差增强，可按你原来的 RRAB 改
        self.att = nn.Sequential(
            nn.Conv2d(2, 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2, 1, 1)
        )

    def forward(self, mov_warp, fix):
        # mov_warp: [B,1,H,W]
        # fix:      [B,1,H,W]
        x = torch.cat([mov_warp, fix], dim=1)   # [B,2,H,W]
        f = self.fuse(x)                        # [B,2,H,W]
        out = self.att(f)                       # [B,1,H,W]
        return out


