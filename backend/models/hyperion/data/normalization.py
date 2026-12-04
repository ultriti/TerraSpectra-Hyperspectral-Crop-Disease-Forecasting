from __future__ import annotations

from pathlib import Path

import numpy as np


class PerBandNormalizer:
    """Training-only z-score statistics with deterministic invalid-value imputation."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(
        self,
        patches: np.ndarray,
        train_indices: np.ndarray,
        band_indices: np.ndarray,
        sample_quality: np.ndarray | None = None,
        batch_size: int = 8,
    ) -> "PerBandNormalizer":
        if patches.ndim != 4:
            raise ValueError("Expected patches shaped (samples,height,width,bands).")
        if len(train_indices) == 0:
            raise ValueError("Cannot fit normalization without training samples.")
        if band_indices.ndim != 1 or not len(band_indices):
            raise ValueError("band_indices must be a non-empty 1D array.")
        if sample_quality is not None:
            expected = (len(patches), patches.shape[-1])
            if sample_quality.shape != expected or sample_quality.dtype != np.bool_:
                raise ValueError(f"sample_quality must be bool{expected}, got {sample_quality.shape}.")

        width = len(band_indices)
        counts = np.zeros(width, dtype=np.int64)
        sums = np.zeros(width, dtype=np.float64)
        squares = np.zeros(width, dtype=np.float64)
        for offset in range(0, len(train_indices), batch_size):
            indices = train_indices[offset : offset + batch_size]
            batch = np.asarray(patches[indices][..., band_indices], dtype=np.float32)
            if sample_quality is not None:
                good = sample_quality[indices][:, band_indices]
                batch = np.where(good[:, None, None, :], batch, np.nan)
            finite = np.isfinite(batch)
            safe = np.where(finite, batch, 0.0).astype(np.float64, copy=False)
            counts += finite.sum(axis=(0, 1, 2))
            sums += safe.sum(axis=(0, 1, 2))
            squares += np.square(safe).sum(axis=(0, 1, 2))
        if np.any(counts == 0):
            bad = np.flatnonzero(counts == 0).tolist()
            raise ValueError(f"No valid training values for selected band positions {bad}.")
        mean = sums / counts
        variance = np.maximum(squares / counts - np.square(mean), 0.0)
        std = np.sqrt(variance)
        std[std < 1e-8] = 1.0
        self.mean, self.std = mean.astype(np.float32), std.astype(np.float32)
        return self

    def transform_patch(
        self,
        patch: np.ndarray,
        band_indices: np.ndarray,
        sample_quality: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer has not been fitted.")
        if patch.ndim != 3:
            raise ValueError(f"Expected one H,W,B patch, got {patch.shape}.")
        values = np.asarray(patch[..., band_indices], dtype=np.float32).copy()
        if sample_quality is not None:
            if sample_quality.shape != (patch.shape[-1],) or sample_quality.dtype != np.bool_:
                raise ValueError(f"sample_quality must be bool[{patch.shape[-1]}].")
            values[..., ~sample_quality[band_indices]] = np.nan
        values = np.where(np.isfinite(values), values, self.mean[None, None, :])
        normalized = (values - self.mean[None, None, :]) / self.std[None, None, :]
        return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    def save(self, path: str | Path, band_indices: np.ndarray) -> None:
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer has not been fitted.")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, mean=self.mean, std=self.std, band_indices=band_indices)

    @classmethod
    def load(cls, path: str | Path) -> tuple["PerBandNormalizer", np.ndarray]:
        with np.load(path, allow_pickle=False) as archive:
            normalizer = cls()
            normalizer.mean = np.asarray(archive["mean"], dtype=np.float32)
            normalizer.std = np.asarray(archive["std"], dtype=np.float32)
            indices = np.asarray(archive["band_indices"], dtype=np.int64)
        if normalizer.mean.shape != normalizer.std.shape or np.any(normalizer.std <= 0):
            raise ValueError("Invalid saved normalization statistics.")
        return normalizer, indices
