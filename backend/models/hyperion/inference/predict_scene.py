from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from models.hyperion.data.scene_loader import load_hyperion_scene
from models.hyperion.geospatial.raster_writer import write_prediction_rasters
from models.hyperion.inference.predict_patch import _load_model, _load_preprocessor, _transform_patch
from models.hyperion.utils.visualization import write_scene_visualizations


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def _pad_patch(patch: np.ndarray, size: int) -> np.ndarray:
    height, width = patch.shape[:2]
    pad_h, pad_w = max(0, size - height), max(0, size - width)
    if not pad_h and not pad_w:
        return patch
    mode = "reflect" if height > 1 and width > 1 else "edge"
    return np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)


def predict_hyperion_scene(
    raster_path: str | Path,
    checkpoint_path: str | Path | None = None,
    tile_size: int | None = None,
    overlap: int = 5,
    output_dir: str | Path | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Classify overlapping scene patches and write georeferenced class/probability rasters."""
    if checkpoint_path is None:
        checkpoint_path = (
            Path(__file__).resolve().parents[1]
            / "outputs"
            / "checkpoints"
            / "best_hyperion_hybrid.pth"
        )
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, checkpoint = _load_model(checkpoint_path, device)
    expected_bands = int(checkpoint["raw_band_count"])
    if checkpoint.get("sample_quality_mask_used", False):
        raise ValueError(
            "This checkpoint requires per-sample band quality masks, which a scene raster "
            "does not provide. Supply a compatible checkpoint or a mask-aware scene source."
        )
    expected_tile = int(checkpoint["model_config"]["patch_size"])
    tile_size = expected_tile if tile_size is None else int(tile_size)
    if tile_size != expected_tile:
        raise ValueError(f"tile_size must match checkpoint patch size ({expected_tile}).")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must be in [0, tile_size).")
    scene = load_hyperion_scene(raster_path)
    cube = scene["cube"]
    metadata = scene["metadata"]
    if cube.shape[-1] != expected_bands:
        raise ValueError(
            f"Checkpoint expects {expected_bands} raw bands; raster has {cube.shape[-1]}."
        )
    expected_information = checkpoint.get("band_information")
    descriptions = metadata["descriptions"]
    band_order_verified = bool(expected_information and any(descriptions))
    if expected_information and any(descriptions):
        expected_names = [item["band_name"] for item in expected_information]
        if descriptions != expected_names:
            raise ValueError("Raster band descriptions/order differ from the checkpoint metadata.")
    normalizer, band_indices, pca = _load_preprocessor(checkpoint_path, checkpoint)
    class_count = len(checkpoint["class_names"])
    height, width = cube.shape[:2]
    probability_sum = np.zeros((class_count, height, width), dtype=np.float64)
    vote_count = np.zeros((height, width), dtype=np.uint32)
    stride = tile_size - overlap
    rows = _tile_starts(height, tile_size, stride)
    cols = _tile_starts(width, tile_size, stride)
    valid_pixels = np.all(np.isfinite(cube[..., band_indices]), axis=-1)
    valid_pixels &= scene["dataset_valid_pixels"]

    with torch.inference_mode():
        for top in rows:
            for left in cols:
                bottom, right = min(top + tile_size, height), min(left + tile_size, width)
                patch = _pad_patch(cube[top:bottom, left:right], tile_size)
                patch_valid = valid_pixels[top:bottom, left:right]
                if not patch_valid.any() or not patch_valid.all():
                    continue
                normalized = _transform_patch(patch, normalizer, band_indices, pca)
                inputs = torch.from_numpy(normalized).unsqueeze(0).to(device)
                probabilities = torch.softmax(model(inputs), dim=1)[0].cpu().numpy()
                probability_sum[:, top:bottom, left:right] += probabilities[:, None, None]
                vote_count[top:bottom, left:right] += 1

    nodata = 255
    class_map = np.full((height, width), nodata, dtype=np.uint8)
    probability_map = np.full((class_count, height, width), np.nan, dtype=np.float32)
    predicted = vote_count > 0
    if predicted.any():
        probability_map[:, predicted] = (
            probability_sum[:, predicted] / vote_count[predicted][None, :]
        ).astype(np.float32)
        predicted_indices = np.argmax(probability_map[:, predicted], axis=0)
        class_ids = np.asarray(checkpoint["class_ids"], dtype=np.uint8)
        class_map[predicted] = class_ids[predicted_indices]
    else:
        raise ValueError("No valid scene tiles were predicted; check nodata and quality masks.")

    output_dir = (
        Path(output_dir)
        if output_dir
        else Path(__file__).resolve().parents[1] / "outputs" / "predictions"
    )
    stem = Path(raster_path).stem
    class_path, probability_path = write_prediction_rasters(
        class_map,
        probability_map,
        metadata["profile"],
        output_dir / f"{stem}_classes.tif",
        output_dir / f"{stem}_probabilities.tif",
        nodata=nodata,
        tags={
            "MODEL": f"TerraSpectra Hyperion {checkpoint['model_name']}",
            "MODEL_EPOCH": str(checkpoint["epoch"]),
            "TRAINING_PROVENANCE": str(checkpoint.get("training_provenance", "unknown")),
            "SCIENTIFIC_VALIDITY": str(checkpoint.get("scientific_validity", False)).upper(),
            "SYNTHETIC_INPUT": str(
                metadata["tags"].get("SYNTHETIC", "").lower() == "true"
            ).upper(),
            **{
                f"CLASS_{class_id}": name
                for class_id, name in zip(checkpoint["class_ids"], checkpoint["class_names"])
            },
        },
    )
    band_information = checkpoint.get("band_information")
    visualization_paths: list[str] = []
    if band_information:
        wavelengths = [float(row["wavelength_nm"]) for row in band_information]
        confidence = np.max(probability_map, axis=0)
        visualization_paths = [
            str(path)
            for path in write_scene_visualizations(
                cube,
                wavelengths,
                predicted,
                output_dir / "visualizations",
                prediction=class_map,
                confidence=confidence,
            )
        ]
    return {
        "predicted_raster_path": str(class_path),
        "probability_raster_path": str(probability_path),
        "class_statistics": {
            name: int(np.sum(class_map == class_id))
            for class_id, name in zip(checkpoint["class_ids"], checkpoint["class_names"])
        },
        "geospatial_metadata": {
            "crs": metadata["crs"],
            "transform": list(metadata["transform"]),
            "bounds": metadata["bounds"],
            "dimensions": [height, width],
            "nodata": nodata,
        },
        "model_version": f"{checkpoint['model_name']}-epoch-{checkpoint['epoch']}",
        "training_provenance": checkpoint.get("training_provenance", "unknown"),
        "scientific_validity": bool(checkpoint.get("scientific_validity", False)),
        "visualization_paths": visualization_paths,
        "band_order_verified": band_order_verified,
    }


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Predict a Hyperion scene to georeferenced GeoTIFFs.")
    parser.add_argument("--raster", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--tile-size", type=int)
    parser.add_argument("--overlap", type=int, default=5)
    args = parser.parse_args()
    print(
        json.dumps(
            predict_hyperion_scene(
                args.raster,
                args.checkpoint,
                args.tile_size,
                args.overlap,
                args.output_dir,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
