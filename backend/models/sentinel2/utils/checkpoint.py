from __future__ import annotations

from pathlib import Path

import joblib
import torch

from ..models.cnn2d import Sentinel2CNN2D
from ..utils.errors import Sentinel2DataError


def save_estimator(path: str | Path, estimator, metadata: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"estimator": estimator, "metadata": metadata}, destination)


def load_estimator(path: str | Path):
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "estimator" not in artifact or "metadata" not in artifact:
        raise Sentinel2DataError(f"Invalid estimator checkpoint: {path}.")
    return artifact["estimator"], artifact["metadata"]


def save_cnn(path: str | Path, model: Sentinel2CNN2D, metadata: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, destination)


def load_cnn(path: str | Path, device: str | torch.device = "cpu"):
    artifact = torch.load(path, map_location=device, weights_only=True)
    metadata = artifact.get("metadata")
    if not isinstance(metadata, dict) or "architecture" not in metadata:
        raise Sentinel2DataError(f"Invalid CNN checkpoint metadata: {path}.")
    architecture = metadata["architecture"]
    model = Sentinel2CNN2D(**architecture)
    model.load_state_dict(artifact["state_dict"], strict=True)
    model.to(device).eval()
    return model, metadata
