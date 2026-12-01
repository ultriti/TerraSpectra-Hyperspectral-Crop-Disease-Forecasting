from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.errors import Sentinel2DataError


class Sentinel2PatchDataset(Dataset):
    """Torch adapter for HWC Sentinel-2 patches; tensors are returned as CHW."""

    def __init__(self, patches: np.ndarray, labels: np.ndarray | None = None) -> None:
        if patches.ndim != 4:
            raise Sentinel2DataError("patches must have shape (samples, height, width, channels).")
        if labels is not None and (labels.ndim != 1 or len(labels) != len(patches)):
            raise Sentinel2DataError("labels must be a one-dimensional array matching patches.")
        if not np.isfinite(patches).all():
            raise Sentinel2DataError("Patches contain NaN or infinite values; mask or clean them first.")
        self.patches = np.asarray(patches, dtype=np.float32)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int):
        image = torch.from_numpy(self.patches[index]).permute(2, 0, 1).contiguous()
        if self.labels is None:
            return image
        return image, torch.tensor(self.labels[index], dtype=torch.long)
