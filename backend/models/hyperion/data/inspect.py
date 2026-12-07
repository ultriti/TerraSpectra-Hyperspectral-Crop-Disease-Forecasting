from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from models.hyperion.data.band_processor import load_band_information, load_band_quality_mask
from models.hyperion.data.scene_loader import (
    inspect_patch_dataset,
    load_hyperion_scene,
    load_patch_arrays,
    read_metadata,
)
from models.hyperion.training.trainer import _resolve, read_config

MODEL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = MODEL_ROOT / "configs" / "hyperion.yaml"
DEFAULT_OUTPUT = MODEL_ROOT / "outputs" / "metrics" / "dataset_inspection.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect configured Hyperion patches and metadata.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    config, base = read_config(args.config)
    data = config["data"]
    patches, labels = load_patch_arrays(
        _resolve(base, data["patches"]), _resolve(base, data["labels"])
    )
    metadata = read_metadata(_resolve(base, data["metadata"]))
    report = inspect_patch_dataset(patches, labels, metadata)
    label_column = "stress_label" if "stress_label" in metadata[0] else "label_id"
    if label_column in metadata[0]:
        metadata_labels = np.asarray([int(row[label_column]) for row in metadata])
        report["metadata_label_alignment"] = bool(np.array_equal(labels, metadata_labels))
        if not report["metadata_label_alignment"]:
            raise ValueError(f"Dataset labels do not match metadata column {label_column}.")
        name_column = next(
            (column for column in ("stress_class", "condition_label", "class_name") if column in metadata[0]),
            None,
        )
        if name_column:
            report["class_name_distribution"] = {
                name: int(sum(row[name_column] == name for row, label in zip(metadata, labels) if int(label) == class_id))
                for class_id in np.unique(labels)
                for name in {row[name_column] for row, label in zip(metadata, labels) if int(label) == class_id}
            }
    report["provenance"] = (
        "synthetic"
        if data.get("synthetic_data")
        else "verified_real"
        if data.get("ground_truth_verified")
        else "unverified"
    )
    report["ground_truth_verified"] = bool(data.get("ground_truth_verified", False))
    report["scientific_validity"] = (
        report["provenance"] == "verified_real" and report["ground_truth_verified"]
    )
    if "ground_truth" in data:
        ground_truth_rows = read_metadata(_resolve(base, data["ground_truth"]))
        ground_truth_columns = set(ground_truth_rows[0])
        required_ground_truth = {
            "scene_id",
            "field_id",
            "latitude",
            "longitude",
            "observation_date",
            "acquisition_date",
            "crop_type",
        }
        has_condition = (
            "condition_label" in ground_truth_columns
            or "verified_condition" in ground_truth_columns
        )
        report["ground_truth"] = {
            "row_count": len(ground_truth_rows),
            "columns": sorted(ground_truth_columns),
            "missing_required_columns": sorted(required_ground_truth - ground_truth_columns),
            "has_condition_label": has_condition,
            "ready_for_scene_matching": not (required_ground_truth - ground_truth_columns)
            and has_condition,
        }
    if "band_quality_mask" in data:
        mask = load_band_quality_mask(_resolve(base, data["band_quality_mask"]))
        report["raw_band_count"] = len(mask)
        report["usable_band_count"] = int(mask.sum())
        report["excluded_band_indices_zero_based"] = np.flatnonzero(~mask).tolist()
        if "band_information" in data:
            band_information = load_band_information(
                _resolve(base, data["band_information"]), "Hyperion", len(mask)
            )
            report["band_order"] = [row["band_name"] for row in band_information]
            report["quality_mask_matches_band_metadata"] = bool(
                np.array_equal(
                    mask,
                    np.asarray([row["quality_usable"] for row in band_information], dtype=bool),
                )
            )
    if "demo_scene" in data:
        scene = load_hyperion_scene(_resolve(base, data["demo_scene"]))
        report["demo_scene"] = {
            "shape_hwb": list(scene["cube"].shape),
            "crs": scene["metadata"]["crs"],
            "transform": list(scene["metadata"]["transform"]),
            "bounds": scene["metadata"]["bounds"],
            "nodata": scene["metadata"]["nodata"],
            "valid_pixel_count": int(scene["valid_pixels"].sum()),
            "tags": scene["metadata"]["tags"],
            "synthetic": scene["metadata"]["tags"].get("SYNTHETIC", "").lower() == "true",
        }
    output = _resolve(base, args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()