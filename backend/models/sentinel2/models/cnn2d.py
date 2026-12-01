from __future__ import annotations

import torch
from torch import nn


class Sentinel2CNN2D(nn.Module):
    """Compact 2D CNN accepting channel-first spectral/index feature patches."""

    def __init__(
        self,
        input_channels: int = 16,
        channels: tuple[int, ...] = (32, 64, 128),
        num_classes: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if input_channels <= 0 or len(channels) < 1 or any(c <= 0 for c in channels):
            raise ValueError("input_channels and all convolution widths must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        blocks = []
        in_channels = input_channels
        for index, out_channels in enumerate(channels):
            blocks.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])
            if index < len(channels) - 1:
                blocks.append(nn.MaxPool2d(kernel_size=2, ceil_mode=True))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_channels, num_classes))
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError("CNN input must have shape (batch, channels, height, width).")
        return self.classifier(self.pool(self.features(inputs)))
