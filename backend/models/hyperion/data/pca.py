from __future__ import annotations

from pathlib import Path

import numpy as np

from .normalization import PerBandNormalizer


class TrainingPCA:
    """Optional IncrementalPCA fitted only to selected training-patch pixels."""

    def __init__(self) -> None:
        self.pca = None

    def fit(
        self,
        patches: np.ndarray,
        train_indices: np.ndarray,
        band_indices: np.ndarray,
        normalizer: PerBandNormalizer,
        n_components: int,
        sample_quality: np.ndarray | None = None,
        sample_batch_size: int = 8,
    ) -> "TrainingPCA":
        from sklearn.decomposition import IncrementalPCA

        if not 1 <= n_components <= len(band_indices):
            raise ValueError(f"n_components must be between 1 and {len(band_indices)}.")
        if not len(train_indices):
            raise ValueError("PCA requires training samples.")
        self.pca = IncrementalPCA(n_components=n_components, batch_size=max(1024, n_components))
        for offset in range(0, len(train_indices), sample_batch_size):
            sample_indices = train_indices[offset : offset + sample_batch_size]
            pixel_batches = []
            for sample_index in sample_indices:
                quality = sample_quality[sample_index] if sample_quality is not None else None
                normalized = normalizer.transform_patch(
                    np.asarray(patches[sample_index]), band_indices, quality
                )
                pixel_batches.append(
                    normalized[0].transpose(1, 2, 0).reshape(-1, len(band_indices))
                )
            pixels = np.concatenate(pixel_batches, axis=0)
            self.pca.partial_fit(pixels)
        return self

    @property
    def n_components(self) -> int:
        if self.pca is None:
            raise RuntimeError("PCA has not been fitted.")
        return int(self.pca.n_components_)

    def transform_patch(
        self,
        patch: np.ndarray,
        band_indices: np.ndarray,
        normalizer: PerBandNormalizer,
        sample_quality: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("PCA has not been fitted.")
        normalized = normalizer.transform_patch(patch, band_indices, sample_quality)
        _, _, height, width = normalized.shape
        pixels = normalized[0].transpose(1, 2, 0).reshape(-1, len(band_indices))
        projected = self.pca.transform(pixels).reshape(height, width, self.n_components)
        return np.ascontiguousarray(projected.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    def save(self, path: str | Path) -> Path:
        if self.pca is None:
            raise RuntimeError("PCA has not been fitted.")
        import joblib

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pca, destination)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "TrainingPCA":
        import joblib

        projector = cls()
        projector.pca = joblib.load(path)
        return projector
