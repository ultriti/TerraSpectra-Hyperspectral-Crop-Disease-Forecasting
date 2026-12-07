"""Loading and validating the Pearl Millet patch dataset."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

CLASS_NAMES = {0: "WW", 1: "WS1", 2: "WS2"}
_IMAGE_KEYS = ("X", "x", "images", "patches", "data", "cube", "pearl_millet_X")
_LABEL_KEYS = ("y", "labels", "targets", "ground_truth", "pearl_millet_y")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _find_npz_array(archive: np.lib.npyio.NpzFile, candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in archive.files:
            return candidate
    return None


def _labels_from_metadata(rows: list[dict[str, str]]) -> np.ndarray:
    if not rows:
        raise ValueError("Metadata CSV has no samples.")
    for column in ("stress_label", "label", "class_id", "stress_class"):
        if column not in rows[0]:
            continue
        values = [row[column] for row in rows]
        if column == "stress_class":
            mapping = {"WW": 0, "WS1": 1, "WS2": 2}
            try:
                return np.asarray([mapping[value.strip().upper()] for value in values], dtype=np.int64)
            except KeyError as exc:
                raise ValueError(f"Unknown water-stress class in metadata: {exc.args[0]}") from exc
        try:
            return np.asarray([int(value) for value in values], dtype=np.int64)
        except ValueError as exc:
            raise ValueError(f"Column {column!r} must contain integer class IDs.") from exc
    raise ValueError("Metadata CSV must contain a stress_label, label, class_id, or stress_class column.")


def load_dataset(
    data_path: str | Path,
    labels_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    """Load N,H,W,B patches and integer labels, without squeezing dimensions."""
    data_file = Path(data_path)
    if not data_file.is_file():
        raise FileNotFoundError(f"Hyperspectral data file does not exist: {data_file}")

    metadata_file = Path(metadata_path) if metadata_path else None
    rows = _read_csv(metadata_file) if metadata_file else []
    labels_file = Path(labels_path) if labels_path else None

    if data_file.suffix.lower() == ".npy":
        images = np.load(data_file, mmap_mode="r", allow_pickle=False)
        if labels_file is None:
            if data_file.stem.endswith("_X"):
                candidate = data_file.with_name(data_file.stem[:-2] + "_y.npy")
                if candidate.is_file():
                    labels_file = candidate
        if labels_file and labels_file.is_file():
            labels = np.load(labels_file, mmap_mode="r", allow_pickle=False)
        elif rows:
            labels = _labels_from_metadata(rows)
        else:
            raise ValueError("Provide labels_path or a metadata CSV containing labels for the .npy data.")
    elif data_file.suffix.lower() == ".npz":
        with np.load(data_file, allow_pickle=False) as archive:
            image_key = _find_npz_array(archive, _IMAGE_KEYS)
            label_key = _find_npz_array(archive, _LABEL_KEYS)
            if image_key is None:
                for key in archive.files:
                    if archive[key].ndim in (3, 4):
                        image_key = key
                        break
            if image_key is None:
                raise ValueError(f"Could not identify a hyperspectral array in {data_file}. Keys: {archive.files}")
            images = archive[image_key]
            if label_key is not None:
                labels = archive[label_key]
            elif labels_file and labels_file.is_file():
                labels = np.load(labels_file, allow_pickle=False)
            elif rows:
                labels = _labels_from_metadata(rows)
            else:
                raise ValueError("No labels found in the NPZ, labels_path, or metadata CSV.")
    else:
        raise ValueError(f"Unsupported data format {data_file.suffix!r}; use .npy or .npz.")

    images = np.asarray(images)
    labels = np.asarray(labels).reshape(-1)
    if images.ndim != 4:
        raise ValueError(f"Expected patches shaped (samples, height, width, bands), got {images.shape}.")
    if labels.ndim != 1 or len(labels) != len(images):
        raise ValueError(f"Sample mismatch: {len(images)} patches but {len(labels)} labels.")
    if len(rows) and len(rows) != len(images):
        raise ValueError(f"Sample mismatch: {len(images)} patches but {len(rows)} metadata rows.")
    if not np.issubdtype(labels.dtype, np.integer):
        if not np.all(np.isfinite(labels)) or not np.all(labels == np.floor(labels)):
            raise ValueError("Labels must be finite integer class IDs.")
        labels = labels.astype(np.int64)
    else:
        labels = labels.astype(np.int64, copy=False)
    unexpected = sorted(set(np.unique(labels).tolist()) - set(CLASS_NAMES))
    if unexpected:
        raise ValueError(f"Unexpected label IDs {unexpected}; expected IDs {sorted(CLASS_NAMES)}.")
    return images, labels, rows


def load_band_metadata(
    path: str | Path | None, sensor_name: str | None, expected_bands: int
) -> dict[str, Any]:
    if path is None:
        return {
            "source": "not provided; source array band order preserved",
            "band_count": expected_bands,
            "wavelength_nm": None,
        }
    metadata_path = Path(path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Band metadata file does not exist: {metadata_path}")
    rows = _read_csv(metadata_path)
    if sensor_name and rows and "sensor_name" in rows[0]:
        rows = [row for row in rows if row["sensor_name"].strip().casefold() == sensor_name.casefold()]
    if len(rows) != expected_bands:
        raise ValueError(
            f"Band metadata has {len(rows)} rows for sensor {sensor_name!r}; expected {expected_bands}."
        )
    if rows and "band_index" in rows[0]:
        rows.sort(key=lambda row: int(row["band_index"]))
        indices = [int(row["band_index"]) for row in rows]
        if indices not in (list(range(expected_bands)), list(range(1, expected_bands + 1))):
            raise ValueError("Band indices are not contiguous; refusing to infer a band ordering.")
    wavelengths = None
    if rows and "wavelength_nm" in rows[0]:
        wavelengths = [float(row["wavelength_nm"]) for row in rows]
        if not np.all(np.diff(wavelengths) > 0):
            raise ValueError("Band wavelengths must be in strictly ascending band order.")
    source_unusable_bands = []
    quality_usable = None
    if rows and "quality_usable" in rows[0]:
        values = [row["quality_usable"].strip().casefold() for row in rows]
        if not all(value in {"true", "false", "1", "0", "yes", "no"} for value in values):
            raise ValueError("Band quality_usable metadata must contain boolean values.")
        quality_usable = [value in {"true", "1", "yes"} for value in values]
        source_unusable_bands = [index for index, usable in enumerate(quality_usable) if not usable]
    return {
        "source": str(metadata_path),
        "sensor_name": sensor_name,
        "band_count": len(rows),
        "wavelength_nm": wavelengths,
        "band_names": [row.get("band_name") for row in rows] if rows else None,
        "quality_usable": quality_usable,
        "source_unusable_band_indices": source_unusable_bands,
    }


def inspect_dataset(images: np.ndarray, labels: np.ndarray, metadata: list[dict[str, str]]) -> dict[str, Any]:
    """Report shapes, labels, non-finite values, and available grouping metadata."""
    invalid_count = 0
    sample_count = len(images)
    for start in range(0, sample_count, 16):
        block = np.asarray(images[start : start + 16])
        invalid_count += int(block.size - np.isfinite(block).sum())
    classes, counts = np.unique(labels, return_counts=True)
    groups = {}
    if metadata:
        for column in ("field_id", "plot_id", "region_id", "acquisition_id"):
            values = [row.get(column, "").strip() for row in metadata]
            if values and all(values) and len(set(values)) < len(values):
                groups[column] = len(set(values))
    return {
        "sample_count": sample_count,
        "patch_shape": list(images.shape[1:]),
        "array_dtype": str(images.dtype),
        "label_dtype": str(labels.dtype),
        "invalid_value_count": invalid_count,
        "class_distribution": {
            CLASS_NAMES[int(class_id)]: int(count) for class_id, count in zip(classes, counts)
        },
        "available_repeated_group_columns": groups,
        "metadata_columns": list(metadata[0]) if metadata else [],
    }


def write_inspection_report(report: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
