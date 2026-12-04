from __future__ import annotations

from pathlib import Path
import csv

import numpy as np


def load_band_quality_mask(path: str | Path, key: str = "band_quality_mask") -> np.ndarray:
    """Read the static per-band quality mask from NPY or a named NPZ array."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Band-quality mask source not found: {source}")
    if source.suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            if key not in archive:
                raise ValueError(f"{source} does not contain {key!r}.")
            mask = np.asarray(archive[key])
    else:
        mask = np.load(source, allow_pickle=False)
    if mask.ndim != 1 or mask.dtype != np.bool_:
        raise ValueError("Static quality mask must be a one-dimensional boolean array.")
    if not mask.any():
        raise ValueError("The quality mask excludes every spectral band.")
    return mask


def select_usable_bands(
    band_count: int,
    quality_mask: np.ndarray | None = None,
    excluded_indices: tuple[int, ...] = (),
) -> np.ndarray:
    """Return zero-based band indices, retaining the supplied spectral order."""
    if band_count < 1:
        raise ValueError("band_count must be positive.")
    usable = np.ones(band_count, dtype=bool)
    if quality_mask is not None:
        if quality_mask.shape != (band_count,) or quality_mask.dtype != np.bool_:
            raise ValueError(f"Quality mask must be bool[{band_count}], got {quality_mask.shape}.")
        usable &= quality_mask
    for index in excluded_indices:
        if index < 0 or index >= band_count:
            raise ValueError(f"Excluded band index {index} is outside 0..{band_count - 1}.")
        usable[index] = False
    indices = np.flatnonzero(usable)
    if not len(indices):
        raise ValueError("No spectral bands remain after quality filtering.")
    return indices


def load_band_information(
    path: str | Path, sensor_name: str, expected_count: int
) -> list[dict[str, str | int | float]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Band information file not found: {source}")
    with source.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("sensor_name") == sensor_name]
    rows.sort(key=lambda row: int(row["band_index"]))
    if len(rows) != expected_count:
        raise ValueError(
            f"Expected {expected_count} {sensor_name} band rows; found {len(rows)}."
        )
    if [int(row["band_index"]) for row in rows] != list(range(1, expected_count + 1)):
        raise ValueError(f"{sensor_name} band indexes are missing or out of order.")
    return [
        {
            "band_index": int(row["band_index"]),
            "band_name": row["band_name"],
            "wavelength_nm": float(row["wavelength_nm"]),
            "quality_usable": row["quality_usable"].strip().lower() == "true",
        }
        for row in rows
    ]
