"""Training-only per-band normalization and invalid-value handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class BandNormalizer:
    def __init__(self, remove_bands: list[int] | None = None) -> None:
        self.remove_bands = sorted(set(remove_bands or []))
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.band_standard_deviation: np.ndarray | None = None
        self.finite_count: np.ndarray | None = None
        self.training_invalid_value_count = 0

    def fit(
        self, images: np.ndarray, train_indices: np.ndarray, layout: str = "channels_last"
    ) -> "BandNormalizer":
        if layout not in {"channels_last", "channels_first"}:
            raise ValueError(f"Unsupported patch layout: {layout}")
        band_axis = -1 if layout == "channels_last" else 1
        bands = images.shape[band_axis]
        if any(index < 0 or index >= bands for index in self.remove_bands):
            raise ValueError(f"remove_bands must be within [0, {bands - 1}].")
        if len(self.remove_bands) == bands:
            raise ValueError("At least one spectral band must remain after band removal.")
        if len(train_indices) == 0:
            raise ValueError("Cannot fit normalization with an empty training split.")

        sums = np.zeros(bands, dtype=np.float64)
        sums_squared = np.zeros(bands, dtype=np.float64)
        counts = np.zeros(bands, dtype=np.int64)
        invalid_count = 0
        for start in range(0, len(train_indices), 8):
            block = np.asarray(images[train_indices[start : start + 8]], dtype=np.float64)
            if layout == "channels_last":
                block = block.reshape(-1, bands)
            else:
                block = np.moveaxis(block, 1, -1).reshape(-1, bands)
            valid = np.isfinite(block)
            invalid_count += int(block.size - valid.sum())
            counts += valid.sum(axis=0)
            cleaned = np.where(valid, block, 0.0)
            sums += cleaned.sum(axis=0)
            sums_squared += np.square(cleaned).sum(axis=0)
        if np.any(counts == 0):
            empty_bands = np.flatnonzero(counts == 0).tolist()
            raise ValueError(f"Training split has no finite observations in bands {empty_bands}.")
        mean = sums / counts
        variance = np.maximum(sums_squared / counts - np.square(mean), 0.0)
        raw_std = np.sqrt(variance)
        std = raw_std.copy()
        std[std < 1e-8] = 1.0
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.band_standard_deviation = raw_std.astype(np.float32)
        self.finite_count = counts
        self.training_invalid_value_count = invalid_count
        return self

    def transform(self, patch: np.ndarray, layout: str = "channels_last") -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("BandNormalizer.fit must be called before transform.")
        patch = np.asarray(patch, dtype=np.float32)
        band_axis = -1 if layout == "channels_last" else 0
        if patch.shape[band_axis] != len(self.mean):
            raise ValueError(f"Expected {len(self.mean)} spectral bands, received {patch.shape[band_axis]}.")
        keep = [index for index in range(len(self.mean)) if index not in self.remove_bands]
        if layout == "channels_last":
            fill = self.mean.reshape((1,) * (patch.ndim - 1) + (len(self.mean),))
            safe = np.where(np.isfinite(patch), patch, fill)
            safe = (safe - self.mean) / self.std
            return np.ascontiguousarray(safe[..., keep].transpose(2, 0, 1)[None, ...], dtype=np.float32)
        fill = self.mean.reshape((len(self.mean),) + (1,) * (patch.ndim - 1))
        safe = np.where(np.isfinite(patch), patch, fill)
        safe = (safe - self.mean[:, None, None]) / self.std[:, None, None]
        return np.ascontiguousarray(safe[keep][None, ...], dtype=np.float32)

    def to_dict(self) -> dict:
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer has not been fitted.")
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "training_band_standard_deviation": self.band_standard_deviation.tolist(),
            "remove_bands": self.remove_bands,
            "training_invalid_value_count": self.training_invalid_value_count,
        }

    def save(self, path: str | Path) -> None:
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer has not been fitted.")
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            mean=self.mean,
            std=self.std,
            band_standard_deviation=self.band_standard_deviation,
            remove_bands=np.asarray(self.remove_bands, dtype=np.int64),
            finite_count=self.finite_count,
        )

    @classmethod
    def load(cls, path: str | Path) -> "BandNormalizer":
        with np.load(path, allow_pickle=False) as saved:
            normalizer = cls(saved["remove_bands"].astype(int).tolist())
            normalizer.mean = saved["mean"].astype(np.float32)
            normalizer.std = saved["std"].astype(np.float32)
            normalizer.band_standard_deviation = saved["band_standard_deviation"].astype(np.float32)
            normalizer.finite_count = saved["finite_count"].astype(np.int64)
        return normalizer