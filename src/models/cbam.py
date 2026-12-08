"""CBAM — Convolutional Block Attention Module (Woo vd., ECCV 2018) (PDF §5.3).

İki adımlı dikkat:
  1) Kanal dikkati: "hangi özellik haritası önemli?"
     ca = σ( MLP(AvgPool(x)) + MLP(MaxPool(x)) ),   x' = x · ca
  2) Uzamsal dikkat: "görüntünün neresi önemli?"
     sa = σ( Conv7×7([ortalama_c(x'), maksimum_c(x')]) ),   çıktı = x' · sa
"""
from __future__ import annotations

import torch
from torch import nn


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(                                   # paylaşılan MLP (1×1 evrişimle)
            nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(torch.mean(x, dim=(2, 3), keepdim=True))
        mx = self.mlp(torch.amax(x, dim=(2, 3), keepdim=True))
        return torch.sigmoid(avg + mx)                              # B×C×1×1


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return torch.sigmoid(self.conv(pooled))                     # B×1×H×W


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channels = channels
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
        self.last_spatial_map: torch.Tensor | None = None          # görselleştirme için saklanır

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        sa = self.spatial_attention(x)
        self.last_spatial_map = sa.detach()
        return x * sa
