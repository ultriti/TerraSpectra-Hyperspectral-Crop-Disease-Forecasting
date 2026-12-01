from __future__ import annotations

import torch
from torch import nn


class CNN3DEncoder(nn.Module):
    """Spectral-spatial 3D-CNN encoder for (B, 1, bands, height, width)."""

    def __init__(self, channels: tuple[int, ...] = (16, 32, 64)) -> None:
        super().__init__()
        if not channels or any(channel < 1 for channel in channels):
            raise ValueError("channels must contain positive integers.")
        blocks: list[nn.Module] = []
        in_channels = 1
        for out_channels in channels:
            blocks.extend(
                [
                    nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm3d(out_channels),
                    nn.GELU(),
                ]
            )
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.out_channels = channels[-1]
        self.global_pool = nn.AdaptiveAvgPool3d(1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 5 or inputs.shape[1] != 1:
            raise ValueError("Expected input with shape (batch, 1, bands, height, width).")
        return self.features(inputs)


class CNN3DBaseline(nn.Module):
    """Global-pooling 3D-CNN baseline with the same encoder family as the hybrid."""

    def __init__(
        self,
        num_classes: int,
        channels: tuple[int, ...] = (16, 32, 64),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two.")
        self.encoder = CNN3DEncoder(channels)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self.encoder.out_channels, num_classes),
        )
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.encoder(inputs)))
