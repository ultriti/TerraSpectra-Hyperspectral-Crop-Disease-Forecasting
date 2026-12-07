"""Patch dataset adapter for channels-last and channels-first HSI arrays."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import BandNormalizer


class HyperspectralPatchDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        normalizer: BandNormalizer,
        layout: str = "channels_last",
    ) -> None:
        self.images = images
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.normalizer = normalizer
        self.layout = layout

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample_index = int(self.indices[index])
        patch = self.normalizer.transform(self.images[sample_index], self.layout)
        label = int(self.labels[sample_index])
        return torch.from_numpy(patch), torch.tensor(label, dtype=torch.long)
