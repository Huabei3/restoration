from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class KPNUNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        depth: int,
        kernel_channels: int,
        
        scale_channels: int,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        channels = in_channels
        for i in range(depth):
            out_channels = base_channels * (2 ** i)
            self.down_blocks.append(ConvBlock(channels, out_channels))
            self.downsamples.append(nn.Conv2d(out_channels, out_channels, kernel_size=2, stride=2))
            channels = out_channels

        self.bottleneck = ConvBlock(channels, channels * 2)
        channels = channels * 2

        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            out_channels = base_channels * (2 ** i)
            self.upsamples.append(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.up_blocks.append(ConvBlock(channels + out_channels, out_channels))
            channels = out_channels

        self.kernel_head = nn.Conv2d(channels, kernel_channels, kernel_size=1)
        self.scale_head = nn.Conv2d(channels, scale_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        skips = []
        out = x
        for block, down in zip(self.down_blocks, self.downsamples):
            out = block(out)
            skips.append(out)
            out = down(out)

        out = self.bottleneck(out)

        for up, block, skip in zip(self.upsamples, self.up_blocks, reversed(skips)):
            out = up(out)
            if out.shape[-2:] != skip.shape[-2:]:
                out = F.interpolate(out, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            out = torch.cat([out, skip], dim=1)
            out = block(out)

        kernels = self.kernel_head(out)
        scales = self.scale_head(out)
        return kernels, scales
