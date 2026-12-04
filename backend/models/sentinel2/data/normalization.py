from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from ..utils.errors import Sentinel2DataError


class PerBandStandardizer:
    """Per-band z-score transform fitted only on explicitly selected training pixels."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(
        self,
        features: np.ndarray,
        train_indices: Iterable[int],
        valid_masks: np.ndarray | None = None,
    ) -> "PerBandStandardizer":
        if features.ndim != 4:
            raise Sentinel2DataError("Features must have shape (samples, height, width, channels).")
        indices = np.asarray(list(train_indices), dtype=np.int64)
        if indices.size == 0 or np.any(indices < 0) or np.any(indices >= len(features)):
            raise Sentinel2DataError("Training indices must select at least one valid sample.")
        if valid_masks is not None and valid_masks.shape != features.shape[:3]:
            raise Sentinel2DataError("valid_masks must have shape (samples, height, width).")

        channels = features.shape[-1]
        sums = np.zeros(channels, dtype=np.float64)
        squared_sums = np.zeros(channels, dtype=np.float64)
        counts = np.zeros(channels, dtype=np.int64)
        for sample_index in indices:
            sample = np.asarray(features[sample_index], dtype=np.float64)
            pixel_mask = (
                np.asarray(valid_masks[sample_index], dtype=bool)
                if valid_masks is not None
                else np.ones(sample.shape[:2], dtype=bool)
            )
            for channel in range(channels):
                values = sample[..., channel][pixel_mask]
                values = values[np.isfinite(values)]
                if values.size:
                    sums[channel] += values.sum(dtype=np.float64)
                    squared_sums[channel] += np.square(values).sum(dtype=np.float64)
                    counts[channel] += values.size
        if np.any(counts == 0):
            empty = np.flatnonzero(counts == 0).tolist()
            raise Sentinel2DataError(f"No finite training pixels for feature channels {empty}.")

        mean = sums / counts
        variance = np.maximum(squared_sums / counts - np.square(mean), 0.0)
        scale = np.sqrt(variance)
        scale[scale == 0.0] = 1.0
        self.mean_ = mean.astype(np.float32)
        self.scale_ = scale.astype(np.float32)
        return self

    def transform(
        self, features: np.ndarray, valid_masks: np.ndarray | None = None
    ) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise Sentinel2DataError("Standardizer must be fitted or loaded before transform.")
        if features.shape[-1] != len(self.mean_):
            raise Sentinel2DataError("Feature channel count differs from fitted statistics.")
        transformed = (features.astype(np.float32, copy=False) - self.mean_) / self.scale_
        transformed = np.nan_to_num(transformed, nan=0.0, posinf=0.0, neginf=0.0)
        if valid_masks is not None:
            if valid_masks.shape != transformed.shape[:-1]:
                raise Sentinel2DataError("valid_masks shape does not match features.")
            transformed[~valid_masks] = 0.0
        return transformed.astype(np.float32, copy=False)

    def save(self, path: str | Path, feature_names: Iterable[str] = ()) -> None:
        if self.mean_ is None or self.scale_ is None:
            raise Sentinel2DataError("Cannot save an unfitted standardizer.")
        np.savez_compressed(
            path,
            mean=self.mean_,
            scale=self.scale_,
            feature_names=np.asarray(list(feature_names), dtype=str),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PerBandStandardizer":
        with np.load(path, allow_pickle=False) as artifact:
            mean = np.asarray(artifact["mean"], dtype=np.float32)
            scale = np.asarray(artifact["scale"], dtype=np.float32)
        if mean.ndim != 1 or scale.shape != mean.shape or np.any(scale <= 0):
            raise Sentinel2DataError("Normalization artifact has invalid mean/scale arrays.")
        instance = cls()
        instance.mean_, instance.scale_ = mean, scale
        return instance
