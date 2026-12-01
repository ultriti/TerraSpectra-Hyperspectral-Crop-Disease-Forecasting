from __future__ import annotations

from typing import Any

from torch import nn

from models.hyperion.models.cnn3d_encoder import CNN3DBaseline
from models.hyperion.models.hybrid_model import HyperionCNNViT


def build_model(name: str, config: dict[str, Any], num_classes: int) -> nn.Module:
    channels_value = config.get("cnn_channels", config.get("channels"))
    if not channels_value:
        raise ValueError("Model configuration must provide cnn_channels or channels.")
    channels = tuple(int(value) for value in channels_value)
    dropout = float(config["dropout"])
    if name == "3dcnn":
        return CNN3DBaseline(num_classes=num_classes, channels=channels, dropout=dropout)
    if name == "hybrid":
        return HyperionCNNViT(
            num_classes=num_classes,
            channels=channels,
            embed_dim=int(config["embed_dim"]),
            depth=int(config.get("transformer_depth", config.get("depth"))),
            heads=int(config.get("attention_heads", config.get("heads"))),
            dropout=dropout,
        )
    raise ValueError(f"Unknown model: {name}")
