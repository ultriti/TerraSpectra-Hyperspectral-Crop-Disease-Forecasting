from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .band_processor import SENTINEL2_INPUT_BANDS
from ..utils.errors import Sentinel2DataError


def _resolve(root: Path, configured_path: str) -> Path:
    path = Path(configured_path)
    return path if path.is_absolute() else root / path


def _load_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return list(reader), list(reader.fieldnames or [])


def inspect_dataset(
    *,
    root: str | Path,
    patches_path: str | Path,
    labels_path: str | Path,
    metadata_path: str | Path,
    ground_truth_path: str | Path,
    boundaries_path: str | Path,
    scene_path: str | Path,
    archive_path: str | Path | None = None,
    band_metadata_path: str | Path | None = None,
    ground_truth_verified: bool = False,
) -> dict[str, Any]:
    root = Path(root)
    patches_path = _resolve(root, str(patches_path))
    labels_path = _resolve(root, str(labels_path))
    metadata_path = _resolve(root, str(metadata_path))
    ground_truth_path = _resolve(root, str(ground_truth_path))
    boundaries_path = _resolve(root, str(boundaries_path))
    scene_path = _resolve(root, str(scene_path))
    archive_path = _resolve(root, str(archive_path)) if archive_path else None
    band_metadata_path = (
        _resolve(root, str(band_metadata_path)) if band_metadata_path else None
    )
    paths = [patches_path, labels_path, metadata_path, ground_truth_path, boundaries_path, scene_path]
    paths.extend(path for path in (archive_path, band_metadata_path) if path is not None)
    for path in paths:
        if not path.is_file():
            raise Sentinel2DataError(f"Configured dataset file does not exist: {path}.")

    patches = np.load(patches_path, mmap_mode="r", allow_pickle=False)
    labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
    if patches.ndim != 4:
        raise Sentinel2DataError(f"Expected (samples,height,width,bands) patches; got {patches.shape}.")
    if labels.ndim != 1 or len(labels) != len(patches):
        raise Sentinel2DataError("Label count/shape does not match the sample array.")

    finite_count = 0
    value_min, value_max = float("inf"), float("-inf")
    for start in range(0, len(patches), 64):
        chunk = np.asarray(patches[start:start + 64])
        finite = np.isfinite(chunk)
        finite_count += int(finite.sum())
        if finite.any():
            value_min = min(value_min, float(chunk[finite].min()))
            value_max = max(value_max, float(chunk[finite].max()))

    metadata, metadata_columns = _load_csv(metadata_path)
    ground_truth, ground_truth_columns = _load_csv(ground_truth_path)
    label_counts = Counter(str(int(value)) for value in labels)
    split_counts = Counter(row.get("split", "unknown") for row in metadata)
    metadata_labels_match = all(
        int(row["stress_label"]) == int(labels[index])
        for index, row in enumerate(metadata)
        if "stress_label" in row
    )
    archive_summary = None
    archive_band_order_matches = None
    if archive_path:
        with np.load(archive_path, allow_pickle=False) as archive:
            archive_names = tuple(str(name).upper() for name in archive["band_names"].tolist())
            archive_x_shape = tuple(archive["X"].shape)
            archive_labels_match = np.array_equal(np.asarray(archive["y"]), labels)
            archive_summary = {
                "path": str(archive_path),
                "keys": list(archive.files),
                "patch_array_shape": list(archive_x_shape),
                "labels_shape": list(archive["y"].shape),
                "labels_match_npy": bool(archive_labels_match),
                "band_names": list(archive_names),
                "wavelengths_nm": np.asarray(archive["wavelengths_nm"]).tolist(),
                "sample_id_count": int(len(archive["sample_id"])),
            }
            archive_band_order_matches = archive_names == SENTINEL2_INPUT_BANDS
    try:
        import rasterio

        with rasterio.open(scene_path) as scene:
            tags = {str(key): str(value) for key, value in scene.tags().items()}
            descriptions = tuple(str(value or "") for value in scene.descriptions)
            scene_summary = {
                "shape": [scene.height, scene.width, scene.count],
                "crs": str(scene.crs) if scene.crs else None,
                "resolution": [abs(float(scene.transform.a)), abs(float(scene.transform.e))],
                "nodata": scene.nodata,
                "band_descriptions": list(descriptions),
                "tags": tags,
            }
            if scene.crs:
                from rasterio.warp import transform
                xs, ys = transform(
                    "EPSG:4326",
                    scene.crs,
                    [float(row["longitude"]) for row in metadata],
                    [float(row["latitude"]) for row in metadata],
                )
                inside = [
                    scene.bounds.left <= x < scene.bounds.right
                    and scene.bounds.bottom < y <= scene.bounds.top
                    for x, y in zip(xs, ys)
                ]
                scene_summary["metadata_points_within_extent"] = int(sum(inside))
                scene_summary["metadata_point_count"] = len(inside)
    except ImportError as exc:
        raise RuntimeError("Dataset inspection of raster metadata requires Rasterio.") from exc

    try:
        boundary_document = json.loads(boundaries_path.read_text(encoding="utf-8"))
        boundary_properties = boundary_document.get("features", [{}])[0].get("properties", {})
        boundary_synthetic = bool(
            boundary_document.get("synthetic")
            or boundary_document.get("not_real_field_boundaries")
            or boundary_properties.get("synthetic")
        )
        boundary_count = len(boundary_document.get("features", []))
    except (OSError, json.JSONDecodeError) as exc:
        raise Sentinel2DataError(f"Could not inspect field boundaries: {exc}") from exc

    tags_upper = {key.upper(): value.upper() for key, value in scene_summary["tags"].items()}
    is_synthetic = (
        boundary_synthetic
        or tags_upper.get("SYNTHETIC") == "TRUE"
        or tags_upper.get("NOT_REAL_IMAGERY") == "TRUE"
    )
    expected_order = list(SENTINEL2_INPUT_BANDS)
    band_order_matches = [name.strip().upper() for name in descriptions] == expected_order
    band_metadata_summary = None
    band_metadata_order_matches = None
    if band_metadata_path:
        band_rows, band_columns = _load_csv(band_metadata_path)
        sentinel_rows = sorted(
            (row for row in band_rows if row.get("sensor_name", "").lower() == "sentinel-2"),
            key=lambda row: int(row["band_index"]),
        )
        metadata_names = tuple(row["band_name"].upper() for row in sentinel_rows)
        band_metadata_order_matches = metadata_names == SENTINEL2_INPUT_BANDS
        band_metadata_summary = {
            "path": str(band_metadata_path),
            "columns": band_columns,
            "band_count": len(sentinel_rows),
            "band_names": list(metadata_names),
            "wavelengths_nm": [float(row["wavelength_nm"]) for row in sentinel_rows],
            "simulated_fwhm_nm": [float(row["simulated_fwhm_nm"]) for row in sentinel_rows],
            "quality_usable": [row["quality_usable"].lower() == "true" for row in sentinel_rows],
            "fwhm_is_marked_simulated": "simulated_fwhm_nm" in band_columns,
        }
    training_blockers = []
    if is_synthetic:
        training_blockers.append("dataset/scene/field-boundary provenance is synthetic")
    missing_provenance = {"scene_id", "acquisition_date"}.difference(
        {column.lower() for column in ground_truth_columns}
    )
    if missing_provenance:
        training_blockers.append(
            "ground truth lacks " + ", ".join(sorted(missing_provenance))
        )
    if not ground_truth_verified:
        training_blockers.append("ground truth has not been independently verified")
    if not metadata_labels_match:
        training_blockers.append("patch labels disagree with metadata")
    if (
        not band_order_matches
        or archive_band_order_matches is False
        or band_metadata_order_matches is False
    ):
        training_blockers.append(
            "raster, NPZ archive, or band-metadata order differs from the documented full band order"
        )
    if archive_summary and (
        tuple(archive_summary["patch_array_shape"]) != tuple(patches.shape)
        or not archive_summary["labels_match_npy"]
    ):
        training_blockers.append("NPZ and standalone NPY arrays do not match")

    return {
        "dataset_name": "TerraSpectra Sentinel-2",
        "provenance": {
            "synthetic": is_synthetic,
            "ground_truth_verified": bool(ground_truth_verified),
            "training_allowed": not training_blockers,
            "training_blockers": training_blockers,
        },
        "patches": {
            "path": str(patches_path),
            "shape": list(patches.shape),
            "dtype": str(patches.dtype),
            "finite_values": finite_count,
            "total_values": int(patches.size),
            "minimum": value_min if finite_count else None,
            "maximum": value_max if finite_count else None,
            "class_counts": dict(label_counts),
        },
        "labels": {
            "shape": list(labels.shape),
            "dtype": str(labels.dtype),
            "metadata_label_match": metadata_labels_match,
        },
        "bands": {
            "array_band_count": int(patches.shape[-1]),
            "documented_order": expected_order,
            "raster_descriptions": list(descriptions),
            "raster_full_band_order_matches": band_order_matches,
            "archive_full_band_order_matches": archive_band_order_matches,
            "metadata_full_band_order_matches": band_metadata_order_matches,
            "default_excluded_band": "B10",
        },
        "dataset_archive": archive_summary,
        "band_metadata": band_metadata_summary,
        "metadata": {
            "rows": len(metadata),
            "columns": metadata_columns,
            "unique_field_ids": len({row.get("field_id") for row in metadata}),
            "observation_dates": len({row.get("observation_date") for row in metadata}),
            "split_counts": dict(split_counts),
        },
        "ground_truth": {
            "rows": len(ground_truth),
            "columns": ground_truth_columns,
            "has_scene_and_acquisition_match_keys": not missing_provenance,
        },
        "field_boundaries": {
            "feature_count": boundary_count,
            "synthetic": boundary_synthetic,
        },
        "example_scene": scene_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect local Sentinel-2 dataset files.")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "sentinel2.yaml"),
    )
    parser.add_argument("--output", default=None, help="Optional JSON report path.")
    args = parser.parse_args()
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Dataset inspection requires PyYAML.") from exc
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    repository_root = Path(__file__).resolve().parents[4]
    dataset = config["dataset"]
    report = inspect_dataset(
        root=repository_root,
        patches_path=dataset["patches"],
        labels_path=dataset["labels"],
        metadata_path=dataset["metadata"],
        ground_truth_path=dataset["ground_truth"],
        boundaries_path=dataset["field_boundaries"],
        scene_path=dataset["example_scene"],
        archive_path=dataset.get("archive"),
        band_metadata_path=dataset.get("band_metadata"),
        ground_truth_verified=bool(dataset.get("ground_truth_verified", False)),
    )
    rendered = json.dumps(report, indent=2, default=str)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
