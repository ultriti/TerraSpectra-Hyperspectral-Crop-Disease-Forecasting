from __future__ import annotations

import torch
from torch import nn

from .cnn3d_encoder import CNN3DEncoder
from .vision_transformer import FeatureVisionTransformer


class HyperionCNNViT(nn.Module):
    """3D-CNN feature extractor followed by a ViT over its spatial-spectral tokens."""

    def __init__(
        self,
        num_classes: int,
        channels: tuple[int, ...] = (16, 32, 64),
        embed_dim: int = 96,
        depth: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = CNN3DEncoder(channels)
        self.transformer = FeatureVisionTransformer(
            feature_channels=self.encoder.out_channels,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            heads=heads,
            dropout=dropout,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.transformer(self.encoder(inputs))
