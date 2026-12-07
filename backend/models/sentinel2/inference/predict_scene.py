from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..data.feature_engineering import build_feature_cube
from ..data.normalization import PerBandStandardizer
from ..data.scene_loader import Sentinel2Scene
from ..geospatial.acreage import class_acres
from ..geospatial.raster_writer import write_prediction_rasters
from ..models.feature_vectors import summarize_patches
from ..utils.checkpoint import load_cnn, load_estimator
from ..utils.errors import Sentinel2DataError


def _load_predictor(model_name: str, checkpoint_path: str | Path, device):
    if model_name == "cnn2d":
        model, metadata = load_cnn(checkpoint_path, device)
    elif model_name in {"random_forest", "xgboost"}:
        model, metadata = load_estimator(checkpoint_path)
    else:
        raise Sentinel2DataError(f"Unknown Sentinel-2 model name: {model_name}.")
    normalization_path = Path(metadata["normalization_artifact"])
    if not normalization_path.is_absolute():
        normalization_path = Path(checkpoint_path).resolve().parent / normalization_path
    normalization = PerBandStandardizer.load(normalization_path)
    return model, metadata, normalization


def predict_scene(
    scene: Sentinel2Scene,
    checkpoint_path: str | Path,
    *,
    model_name: str = "random_forest",
    tile_size: int = 256,
    batch_size: int = 128,
    minimum_valid_fraction: float | None = None,
    device: str | torch.device = "cpu",
    class_output: str | Path | None = None,
    probability_output: str | Path | None = None,
) -> dict:
    """Predict over a scene in spatial tiles, preserving the source CRS and affine transform."""
    if tile_size <= 0 or batch_size <= 0:
        raise Sentinel2DataError("tile_size and batch_size must be positive.")
    if not scene.cloud_mask_applied:
        raise Sentinel2DataError("Scene prediction requires an aligned SCL or QA60 cloud mask.")
    model, metadata, standardizer = _load_predictor(model_name, checkpoint_path, device)
    patch_size = int(metadata["patch_size"])
    radius = patch_size // 2
    threshold = (
        float(metadata.get("minimum_valid_fraction", 0.95))
        if minimum_valid_fraction is None
        else float(minimum_valid_fraction)
    )
    if not 0 <= threshold <= 1:
        raise Sentinel2DataError("minimum_valid_fraction must be between 0 and 1.")
    features, feature_names = build_feature_cube(
        scene.reflectance,
        scene.band_names,
        selected_bands=tuple(metadata["input_bands"]),
        include_indices=any(
            name in metadata["feature_names"] for name in ("NDVI", "NDWI", "NDRE", "EVI")
        ),
        index_names=tuple(
            name for name in metadata["feature_names"] if name in {"NDVI", "NDWI", "NDRE", "EVI"}
        ),
    )
    if tuple(feature_names) != tuple(metadata["feature_names"]):
        raise Sentinel2DataError("Scene feature order differs from the checkpoint configuration.")
    normalized = standardizer.transform(features, scene.valid_mask)
    height, width = scene.valid_mask.shape
    class_map = np.full((height, width), 255, dtype=np.uint8)
    probabilities_map = np.full((height, width, 3), np.nan, dtype=np.float32)

    integral = np.pad(
        scene.valid_mask.astype(np.int32).cumsum(axis=0).cumsum(axis=1),
        ((1, 0), (1, 0)),
    )

    def window_valid_fraction(row: int, col: int) -> float:
        top, left = row - radius, col - radius
        bottom, right = top + patch_size, left + patch_size
        count = (
            integral[bottom, right] - integral[top, right]
            - integral[bottom, left] + integral[top, left]
        )
        return float(count) / float(patch_size * patch_size)

    model.eval() if model_name == "cnn2d" else None
    for tile_top in range(0, height, tile_size):
        tile_bottom = min(tile_top + tile_size, height)
        for tile_left in range(0, width, tile_size):
            tile_right = min(tile_left + tile_size, width)
            rows, cols = np.where(scene.valid_mask[tile_top:tile_bottom, tile_left:tile_right])
            centers = []
            for local_row, local_col in zip(rows, cols):
                row, col = tile_top + int(local_row), tile_left + int(local_col)
                if row < radius or col < radius or row + radius >= height or col + radius >= width:
                    continue
                if window_valid_fraction(row, col) >= threshold:
                    centers.append((row, col))
            for start in range(0, len(centers), batch_size):
                batch_centers = centers[start:start + batch_size]
                patches = np.stack([
                    normalized[row - radius:row + radius + 1, col - radius:col + radius + 1]
                    for row, col in batch_centers
                ])
                if model_name == "cnn2d":
                    tensor = torch.from_numpy(patches.transpose(0, 3, 1, 2)).to(device)
                    with torch.no_grad():
                        batch_probabilities = torch.softmax(model(tensor), dim=1).cpu().numpy()
                else:
                    patch_masks = np.stack([
                        scene.valid_mask[row - radius:row + radius + 1, col - radius:col + radius + 1]
                        for row, col in batch_centers
                    ])
                    vectors = summarize_patches(patches, patch_masks)
                    batch_probabilities = model.predict_proba(vectors)
                class_ids = np.asarray(getattr(model, "classes_", range(3)), dtype=np.int64)
                for (row, col), probability in zip(batch_centers, batch_probabilities):
                    probabilities_map[row, col, class_ids] = probability
                    class_map[row, col] = int(class_ids[int(np.argmax(probability))])

    acreage = class_acres(class_map, scene.transform, scene.crs)
    if class_output is not None or probability_output is not None:
        if class_output is None or probability_output is None:
            raise Sentinel2DataError("Both class_output and probability_output must be supplied together.")
        write_prediction_rasters(
            class_map,
            probabilities_map,
            reference_scene=scene,
            class_path=class_output,
            probability_path=probability_output,
        )
    return {
        "class_map": class_map,
        "probabilities": probabilities_map,
        "acreage_by_class": acreage,
        "class_mapping": metadata["class_mapping"],
        "valid_prediction_pixels": int(np.count_nonzero(class_map != 255)),
    }
