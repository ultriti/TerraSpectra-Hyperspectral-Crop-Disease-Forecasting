from __future__ import annotations

import torch
from torch import nn


class CNNFeaturePatchEmbedding(nn.Module):
    """Pool CNN feature volumes to tokens and project them to transformer width."""

    def __init__(
        self,
        feature_channels: int,
        embed_dim: int,
        token_grid: tuple[int, int, int] = (1, 4, 4),
    ) -> None:
        super().__init__()
        if min(token_grid) < 1:
            raise ValueError("token_grid dimensions must be positive.")
        token_count = token_grid[0] * token_grid[1] * token_grid[2]
        self.pool = nn.AdaptiveAvgPool3d(token_grid)
        self.projection = nn.Linear(feature_channels, embed_dim)
        self.class_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, token_count + 1, embed_dim))
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def tokenize(self, feature_map: torch.Tensor) -> torch.Tensor:
        if feature_map.ndim != 5:
            raise ValueError("Expected CNN features shaped (B,C,D,H,W).")
        pooled = self.pool(feature_map)
        return self.projection(pooled.flatten(2).transpose(1, 2))

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenize(feature_map)
        cls = self.class_token.expand(tokens.shape[0], -1, -1)
        return torch.cat((cls, tokens), dim=1) + self.position_embedding
