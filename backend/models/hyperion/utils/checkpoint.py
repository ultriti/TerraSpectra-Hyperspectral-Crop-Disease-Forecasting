from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(path: str | Path, state: dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, destination)
    return destination


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    required = {
        "model_state_dict",
        "model_config",
        "model_name",
        "class_names",
        "class_ids",
        "band_indices",
        "raw_band_count",
        "normalization",
    }
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint is missing required metadata: {sorted(missing)}")
    bands = checkpoint["band_indices"]
    if (
        not isinstance(bands, list)
        or not bands
        or min(bands) < 0
        or max(bands) >= int(checkpoint["raw_band_count"])
        or len(checkpoint["normalization"]["mean"]) != len(bands)
        or len(checkpoint["normalization"]["std"]) != len(bands)
    ):
        raise ValueError("Checkpoint band indices and normalization dimensions are inconsistent.")
    if len(checkpoint["class_names"]) != len(checkpoint["class_ids"]):
        raise ValueError("Checkpoint class names and IDs have different lengths.")
    return checkpoint
