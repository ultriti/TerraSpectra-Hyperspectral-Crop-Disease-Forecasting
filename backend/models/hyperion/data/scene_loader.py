from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np


def load_hyperion_scene(path: str | Path) -> dict[str, Any]:
    """Read a raster as H,W,B while retaining georeferencing and a validity mask."""
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError("Rasterio is required to read Hyperion GeoTIFFs.") from exc

    scene_path = Path(path)
    if not scene_path.is_file():
        raise FileNotFoundError(f"Hyperion raster not found: {scene_path}")
    with rasterio.open(scene_path) as source:
        if source.count < 1:
            raise ValueError(f"Raster has no spectral bands: {scene_path}")
        values = source.read(masked=True)
        cube = np.ma.filled(values, np.nan).astype(np.float32, copy=False)
        cube = np.moveaxis(cube, 0, -1)
        band_valid = np.isfinite(cube)
        dataset_valid_pixels = source.dataset_mask() > 0
        valid_pixels = np.all(band_valid, axis=-1) & dataset_valid_pixels
        metadata = {
            "path": str(scene_path.resolve()),
            "width": source.width,
            "height": source.height,
            "band_count": source.count,
            "crs": source.crs.to_string() if source.crs else None,
            "transform": tuple(source.transform),
            "bounds": tuple(source.bounds),
            "nodata": source.nodata,
            "descriptions": list(source.descriptions),
            "tags": source.tags(),
            "profile": source.profile.copy(),
        }
    if metadata["crs"] is None:
        raise ValueError("Hyperion raster has no CRS; geospatial inference is not safe.")
    if cube.shape[0] < 1 or cube.shape[1] < 1:
        raise ValueError(f"Invalid raster dimensions: {cube.shape}.")
    return {
        "cube": cube,
        "band_valid": band_valid,
        "dataset_valid_pixels": dataset_valid_pixels,
        "valid_pixels": valid_pixels,
        "metadata": metadata,
    }


def load_patch_arrays(
    patches_path: str | Path, labels_path: str | Path
) -> tuple[np.ndarray, np.ndarray]:
    """Open NPY sample arrays without eagerly copying their contents."""
    patches_file, labels_file = Path(patches_path), Path(labels_path)
    if not patches_file.is_file() or not labels_file.is_file():
        raise FileNotFoundError(f"Patch or label file missing: {patches_file}, {labels_file}")
    patches = np.load(patches_file, mmap_mode="r", allow_pickle=False)
    labels = np.load(labels_file, mmap_mode="r", allow_pickle=False)
    if patches.ndim != 4:
        raise ValueError(f"Expected (samples,height,width,bands), got {patches.shape}.")
    if labels.ndim != 1 or len(labels) != len(patches):
        raise ValueError(f"Labels shape {labels.shape} does not match {len(patches)} patches.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Expected integer labels, got {labels.dtype}.")
    return patches, labels


def read_metadata(path: str | Path) -> list[dict[str, str]]:
    metadata_path = Path(path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    with metadata_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Metadata file is empty: {metadata_path}")
    return rows


def inspect_patch_dataset(
    patches: np.ndarray, labels: np.ndarray, metadata: list[dict[str, str]]
) -> dict[str, Any]:
    """Return shape, invalid-value, class-count and provenance evidence."""
    if len(patches) != len(labels) or len(labels) != len(metadata):
        raise ValueError("Patch, label and metadata sample counts differ.")
    finite_count = 0
    total_values = int(np.prod(patches.shape))
    for start in range(0, len(patches), 16):
        finite_count += int(np.isfinite(patches[start : start + 16]).sum())
    classes, counts = np.unique(labels, return_counts=True)
    return {
        "sample_count": len(patches),
        "patch_shape": list(patches.shape[1:]),
        "dtype": str(patches.dtype),
        "label_dtype": str(labels.dtype),
        "non_finite_count": total_values - finite_count,
        "class_distribution": {
            str(int(label)): int(count) for label, count in zip(classes, counts)
        },
        "metadata_columns": list(metadata[0]),
        "provenance": "synthetic" if any(
            "synthetic" in key.lower() or "simulated" in key.lower()
            for row in metadata[:1] for key, value in row.items()
            if value and value.lower() in {"true", "synthetic", "simulated"}
        ) else "unverified",
    }
