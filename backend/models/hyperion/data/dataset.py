from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .normalization import PerBandNormalizer
from .pca import TrainingPCA


class HyperionPatchDataset(Dataset):
    """Memory-mapped patch dataset with the fitted training-only preprocessor."""

    def __init__(
        self,
        patches: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        band_indices: np.ndarray,
        normalizer: PerBandNormalizer,
        sample_quality: np.ndarray | None = None,
        pca: TrainingPCA | None = None,
    ) -> None:
        if len(labels) != len(patches):
            raise ValueError("Patch and label sample counts differ.")
        if sample_quality is not None and sample_quality.shape != (len(patches), patches.shape[-1]):
            raise ValueError("sample_quality dimensions do not match the sample and band counts.")
        self.patches = patches
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.band_indices = np.asarray(band_indices, dtype=np.int64)
        self.normalizer = normalizer
        self.sample_quality = sample_quality
        self.pca = pca

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        source_index = int(self.indices[item])
        quality = self.sample_quality[source_index] if self.sample_quality is not None else None
        patch = np.asarray(self.patches[source_index])
        transformed = (
            self.pca.transform_patch(patch, self.band_indices, self.normalizer, quality)
            if self.pca is not None
            else self.normalizer.transform_patch(patch, self.band_indices, quality)
        )
        return torch.from_numpy(transformed), torch.tensor(int(self.labels[source_index]), dtype=torch.long)
