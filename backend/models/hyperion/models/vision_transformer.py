from __future__ import annotations

import torch
from torch import nn

from .patch_embedding import CNNFeaturePatchEmbedding


class FeatureVisionTransformer(nn.Module):
    """Transformer encoder for CNN feature-map tokens, not raw/unrelated inputs."""

    def __init__(
        self,
        feature_channels: int,
        num_classes: int,
        embed_dim: int = 96,
        depth: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        token_grid: tuple[int, int, int] = (1, 4, 4),
    ) -> None:
        super().__init__()
        if heads < 1:
            raise ValueError("The number of attention heads must be positive.")
        if embed_dim % heads:
            raise ValueError("embed_dim must be divisible by the number of attention heads.")
        if min(token_grid) < 1 or min(depth, num_classes) < 1:
            raise ValueError("depth, classes and token grid dimensions must be positive.")
        self.patch_embedding = CNNFeaturePatchEmbedding(feature_channels, embed_dim, token_grid)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        if feature_map.ndim != 5:
            raise ValueError("Expected CNN feature map shaped (batch, channels, depth, height, width).")
        tokens = self.patch_embedding(feature_map)
        encoded = self.transformer(tokens)
        return self.classifier(self.norm(encoded[:, 0]))
