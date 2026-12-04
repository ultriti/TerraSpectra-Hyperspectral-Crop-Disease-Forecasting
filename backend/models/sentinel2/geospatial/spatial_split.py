from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from ..utils.errors import Sentinel2DataError


def make_spatial_splits(
    metadata,
    labels: np.ndarray,
    *,
    group_column: str = "field_id",
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    scene_crs=None,
    spatial_block_size_m: float | None = 1000.0,
) -> dict[str, np.ndarray]:
    fractions = np.asarray([train_fraction, validation_fraction, test_fraction], dtype=float)
    if np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0):
        raise Sentinel2DataError("Train, validation and test fractions must be positive and sum to 1.")
    if len(metadata) != len(labels):
        raise Sentinel2DataError("Metadata row count must match labels.")
    if group_column not in metadata:
        raise Sentinel2DataError(f"Spatial split group column {group_column!r} is missing.")
    if len(labels) < 3:
        raise Sentinel2DataError("At least three labeled observations are required for grouped splits.")

    groups = metadata[group_column].astype(str).to_numpy()
    coordinate_columns = {"longitude", "latitude"}
    if (
        spatial_block_size_m is not None
        and spatial_block_size_m > 0
        and coordinate_columns.issubset(metadata.columns)
        and scene_crs is not None
        and getattr(scene_crs, "is_projected", False)
    ):
        try:
            from rasterio.warp import transform
            x, y = transform(
                "EPSG:4326",
                scene_crs,
                metadata["longitude"].astype(float).tolist(),
                metadata["latitude"].astype(float).tolist(),
            )
            block_x = np.floor(np.asarray(x) / spatial_block_size_m).astype(np.int64)
            block_y = np.floor(np.asarray(y) / spatial_block_size_m).astype(np.int64)
            groups = np.asarray([f"{gx}:{gy}" for gx, gy in zip(block_x, block_y)])
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Spatial blocking requires Rasterio.") from exc
    else:
        warnings.warn(
            "Projected coordinates are unavailable; splitting by field identifier only.",
            RuntimeWarning,
            stacklevel=2,
        )

    indices = np.arange(len(labels))
    test_splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_fraction, random_state=seed
    )
    train_validation_idx, test_idx = next(test_splitter.split(indices, labels, groups))
    relative_validation = validation_fraction / (train_fraction + validation_fraction)
    validation_splitter = GroupShuffleSplit(
        n_splits=1, test_size=relative_validation, random_state=seed + 1
    )
    train_sub_idx, validation_sub_idx = next(
        validation_splitter.split(
            train_validation_idx,
            labels[train_validation_idx],
            groups[train_validation_idx],
        )
    )
    result = {
        "train": train_validation_idx[train_sub_idx],
        "validation": train_validation_idx[validation_sub_idx],
        "test": test_idx,
    }
    all_indices = np.concatenate(tuple(result.values()))
    if len(np.unique(all_indices)) != len(labels) or set(all_indices.tolist()) != set(indices.tolist()):
        raise Sentinel2DataError("Spatial splits do not form a complete, non-overlapping partition.")
    group_sets = {name: set(groups[idx]) for name, idx in result.items()}
    if (
        group_sets["train"] & group_sets["validation"]
        or group_sets["train"] & group_sets["test"]
        or group_sets["validation"] & group_sets["test"]
    ):
        raise Sentinel2DataError("A spatial group appears in more than one split.")
    return result


def save_splits(splits: dict[str, np.ndarray], path: str | Path, seed: int) -> None:
    np.savez_compressed(path, seed=np.asarray(seed), **splits)
