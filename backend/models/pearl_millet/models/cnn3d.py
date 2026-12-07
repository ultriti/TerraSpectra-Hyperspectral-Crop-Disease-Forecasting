"""Configurable 3D CNN for spectral-spatial HSI patches."""

from __future__ import annotations

import torch
from torch import nn


class Hyperspectral3DCNN(nn.Module):
    def __init__(
        self,
        input_bands: int = 282,
        num_classes: int = 3,
        channels: list[int] | tuple[int, ...] = (16, 32, 64),
        kernel_size: int = 3,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        if input_bands <= 0 or num_classes <= 1 or not channels:
            raise ValueError("input_bands, num_classes, and channels must be positive.")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        padding = kernel_size // 2
        layers: list[nn.Module] = []
        in_channels = 1
        for index, out_channels in enumerate(channels):
            layers.extend(
                [
                    nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
                    nn.BatchNorm3d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )
            if index == 0:
                layers.append(nn.MaxPool3d(kernel_size=(2, 2, 2), ceil_mode=True))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_channels, num_classes))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm3d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 5 or inputs.shape[1] != 1:
            raise ValueError(f"Expected (batch, 1, bands, height, width); received {tuple(inputs.shape)}.")
        return self.classifier(self.pool(self.features(inputs)))
