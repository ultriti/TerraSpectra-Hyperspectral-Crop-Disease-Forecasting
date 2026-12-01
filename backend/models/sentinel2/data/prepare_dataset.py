from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .patch_extractor import extract_labeled_patches
from .scene_loader import load_sentinel2_scene
from .sentinel_metadata import read_l2a_metadata
from ..geospatial.ground_truth_matcher import load_ground_truth, match_ground_truth_to_scene
from ..utils.errors import Sentinel2DataError, TrainingBlockedError
from ..utils.provenance import assert_training_provenance


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _boundary_is_synthetic(path: Path, boundaries) -> bool:
    if "synthetic" in boundaries.columns:
        values = boundaries["synthetic"].astype(str).str.lower().isin({"true", "1", "yes"})
        if bool(values.any()):
            return True
    if path.suffix.lower() in {".geojson", ".json"}:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("synthetic") or document.get("not_real_field_boundaries"):
            return True
        for feature in document.get("features", []):
            properties = feature.get("properties", {})
            if str(properties.get("synthetic", "")).lower() in {"true", "1", "yes"}:
                return True
    return False


def prepare_dataset(
    *,
    manifest_path: str | Path,
    ground_truth_path: str | Path,
    boundaries_path: str | Path,
    output_path: str | Path,
    repository_root: str | Path,
    ground_truth_verified: bool,
    configured_synthetic: bool,
    selected_bands: tuple[str, ...],
    reflectance_scale_factor: float = 1.0,
    patch_size: int = 25,
    minimum_valid_fraction: float = 0.95,
    minimum_field_fraction: float = 0.80,
    target_resolution_m: float | None = 20.0,
    overwrite: bool = False,
) -> dict[str, Any]:
    try:
        import geopandas as gpd
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Scene preparation requires GeoPandas.") from exc

    root = Path(repository_root).resolve()
    manifest_file = _resolve(root, manifest_path)
    truth_file = _resolve(root, ground_truth_path)
    boundaries_file = _resolve(root, boundaries_path)
    destination = _resolve(root, output_path)
    if destination.exists() and not overwrite:
        raise Sentinel2DataError(f"Refusing to overwrite prepared data: {destination}.")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    scenes = manifest.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise Sentinel2DataError("Scene manifest must contain a non-empty 'scenes' array.")
    if manifest.get("synthetic") or manifest.get("not_real_imagery"):
        raise TrainingBlockedError("Scene manifest is marked synthetic; supervised preparation is blocked.")

    ground_truth = load_ground_truth(truth_file)
    boundaries = gpd.read_file(boundaries_file)
    if _boundary_is_synthetic(boundaries_file, boundaries):
        raise TrainingBlockedError("Field-boundary source is marked synthetic; supervised preparation is blocked.")
    assert_training_provenance(
        synthetic_data=configured_synthetic,
        ground_truth_verified=ground_truth_verified,
        ground_truth_columns=ground_truth.columns,
    )

    patches, masks, labels, records, scene_provenance = [], [], [], [], []
    for item in scenes:
        if not isinstance(item, dict) or not item.get("scene_id") or not item.get("acquisition_date"):
            raise Sentinel2DataError("Each manifest scene requires scene_id and acquisition_date.")
        if "stack" in item:
            source = _resolve(root, item["stack"])
        elif "band_paths" in item and isinstance(item["band_paths"], dict):
            source = {band: _resolve(root, path) for band, path in item["band_paths"].items()}
        else:
            raise Sentinel2DataError(
                f"Scene {item['scene_id']!r} must provide 'stack' or per-band 'band_paths'."
            )
        if not item.get("cloud_mask_path") or item.get("cloud_type") not in {"SCL", "QA60"}:
            raise Sentinel2DataError(
                f"Scene {item['scene_id']!r} requires an SCL or QA60 cloud mask."
            )
        cloud_path = _resolve(root, item["cloud_mask_path"]) if item.get("cloud_mask_path") else None
        scene_scale_factor = float(item.get("reflectance_scale_factor", reflectance_scale_factor))
        offsets = {}
        if item.get("metadata_xml"):
            metadata_xml = _resolve(root, item["metadata_xml"])
            l2a_metadata = read_l2a_metadata(metadata_xml)
            scene_scale_factor = l2a_metadata.quantification_value
            offsets = l2a_metadata.band_offsets_dn
        scene = load_sentinel2_scene(
            source,
            selected_bands=selected_bands,
            reflectance_scale_factor=scene_scale_factor,
            cloud_mask_path=cloud_path,
            cloud_type=item.get("cloud_type"),
            band_offsets_dn=offsets,
            target_resolution_m=target_resolution_m,
        )
        assert_training_provenance(
            synthetic_data=False,
            ground_truth_verified=ground_truth_verified,
            ground_truth_columns=ground_truth.columns,
            scene_tags=scene.tags,
        )
        matched = match_ground_truth_to_scene(
            ground_truth,
            boundaries,
            scene_id=str(item["scene_id"]),
            acquisition_date=item["acquisition_date"],
            scene_crs=scene.crs,
            scene_transform=scene.transform,
            scene_shape=scene.valid_mask.shape,
        )
        extracted = extract_labeled_patches(
            scene,
            matched,
            patch_size=patch_size,
            minimum_valid_fraction=minimum_valid_fraction,
            minimum_field_fraction=minimum_field_fraction,
        )
        patches.append(extracted.patches)
        masks.append(extracted.valid_masks)
        labels.append(extracted.labels)
        for record in extracted.records:
            record_copy = {
                key: value
                for key, value in record.items()
                if key not in {"geometry", "field_geometry"}
            }
            records.append(record_copy)
        scene_provenance.append({
            "scene_id": str(item["scene_id"]),
            "acquisition_date": str(item["acquisition_date"]),
            "tags": scene.tags,
            "crs": str(scene.crs),
            "resolution": scene.resolution,
            "reflectance_scale_factor": scene_scale_factor,
            "band_offsets_dn": offsets,
            "patches_kept": len(extracted.labels),
            "patches_rejected": extracted.rejected,
        })

    all_patches = np.concatenate(patches, axis=0)
    all_masks = np.concatenate(masks, axis=0)
    all_labels = np.concatenate(labels, axis=0)
    if not set(np.unique(all_labels).tolist()).issuperset({0, 1, 2}):
        raise Sentinel2DataError("Prepared dataset must include verified examples for classes 0, 1 and 2.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        patches=all_patches,
        valid_masks=all_masks,
        labels=all_labels,
        band_names=np.asarray(selected_bands, dtype=str),
    )
    provenance = {
        "synthetic_data": False,
        "ground_truth_verified": bool(ground_truth_verified),
        "ground_truth_columns": list(ground_truth.columns),
        "scene_provenance": scene_provenance,
        "patch_count": int(len(all_patches)),
        "class_counts": {
            str(int(class_id)): int(count)
            for class_id, count in zip(*np.unique(all_labels, return_counts=True))
        },
        "records": records,
        "manifest_path": str(manifest_file),
    }
    provenance_path = destination.with_suffix(".provenance.json")
    provenance_path.write_text(json.dumps(provenance, indent=2, default=str) + "\n", encoding="utf-8")
    return {
        "prepared_dataset": str(destination),
        "provenance": str(provenance_path),
        "samples": int(len(all_patches)),
        "class_counts": provenance["class_counts"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare verified Sentinel-2 training patches.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--manifest", required=True, help="JSON manifest of actual Sentinel-2 scenes.")
    parser.add_argument("--ground-truth", default=None)
    parser.add_argument("--field-boundaries", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--confirm-verified-ground-truth",
        action="store_true",
        help="Assert that labels were independently verified against acquisition records.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Scene preparation requires PyYAML.") from exc
    config_path = Path(args.config) if args.config else Path(__file__).resolve().parents[1] / "configs" / "sentinel2.yaml"
    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    repository_root = Path(__file__).resolve().parents[4]
    dataset_config = config["dataset"]
    feature_config = config["features"]
    result = prepare_dataset(
        manifest_path=args.manifest,
        ground_truth_path=args.ground_truth or dataset_config["ground_truth"],
        boundaries_path=args.field_boundaries or dataset_config["field_boundaries"],
        output_path=args.output or dataset_config["prepared_dataset"],
        repository_root=repository_root,
        ground_truth_verified=args.confirm_verified_ground_truth,
        configured_synthetic=bool(dataset_config.get("synthetic_data", False)),
        selected_bands=tuple(config["bands"]["selected"]),
        reflectance_scale_factor=float(config["bands"]["reflectance_scale_factor"]),
        patch_size=int(feature_config["patch_size"]),
        minimum_valid_fraction=float(feature_config["minimum_valid_fraction"]),
        minimum_field_fraction=float(feature_config["minimum_field_fraction"]),
        target_resolution_m=float(config["bands"]["target_resolution_m"]),
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
