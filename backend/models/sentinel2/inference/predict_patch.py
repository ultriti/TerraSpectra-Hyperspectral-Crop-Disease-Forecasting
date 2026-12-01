from __future__ import annotations

from pathlib import Path
from collections.abc import Sequence

import numpy as np
import torch

from ..data.band_processor import DEFAULT_MODEL_BANDS, SENTINEL2_INPUT_BANDS
from ..data.feature_engineering import build_feature_cube
from ..data.normalization import PerBandStandardizer
from ..models.feature_vectors import summarize_patches
from ..utils.checkpoint import load_cnn, load_estimator
from ..utils.errors import Sentinel2DataError


def _load_model(model_name: str, checkpoint_path: str | Path, device: str | torch.device):
    if model_name == "cnn2d":
        return load_cnn(checkpoint_path, device)
    if model_name in {"random_forest", "xgboost"}:
        return load_estimator(checkpoint_path)
    raise Sentinel2DataError(f"Unknown Sentinel-2 model name: {model_name}.")


def _normalizer(metadata: dict, checkpoint_path: str | Path) -> PerBandStandardizer:
    path = Path(metadata["normalization_artifact"])
    if not path.is_absolute():
        path = Path(checkpoint_path).resolve().parent / path
    if not path.is_file():
        raise Sentinel2DataError(f"Normalization artifact is missing: {path}.")
    return PerBandStandardizer.load(path)


def predict_patch(
    hyperspectral_patch: np.ndarray,
    checkpoint_path: str | Path,
    *,
    model_name: str = "random_forest",
    band_names: Sequence[str] | None = None,
    valid_mask: np.ndarray | None = None,
    device: str | torch.device = "cpu",
) -> dict:
    """Predict WW/WS1/WS2 from one HWC patch using saved band order and statistics."""
    patch = np.asarray(hyperspectral_patch, dtype=np.float32)
    if patch.ndim != 3:
        raise Sentinel2DataError("Patch must have shape (height, width, bands).")
    if band_names is None:
        if patch.shape[-1] == len(SENTINEL2_INPUT_BANDS):
            band_names = SENTINEL2_INPUT_BANDS
        elif patch.shape[-1] == len(DEFAULT_MODEL_BANDS):
            band_names = DEFAULT_MODEL_BANDS
        else:
            raise Sentinel2DataError(
                f"Cannot infer names for {patch.shape[-1]} channels; provide band_names explicitly."
            )
    names = tuple(str(value).upper() for value in band_names)
    if patch.shape[-1] != len(names):
        raise Sentinel2DataError("Patch channel count does not match band_names.")
    if "B10" in names and names not in (SENTINEL2_INPUT_BANDS,):
        raise Sentinel2DataError("B10 may only appear in the documented full Sentinel-2 band order.")

    model, metadata = _load_model(model_name, checkpoint_path, device)
    patch_size = int(metadata["patch_size"])
    if patch.shape[:2] != (patch_size, patch_size):
        raise Sentinel2DataError(
            f"Checkpoint expects {patch_size}x{patch_size} patches; received {patch.shape[:2]}."
        )
    if valid_mask is None:
        mask = np.isfinite(patch).all(axis=-1)
    else:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != patch.shape[:2]:
            raise Sentinel2DataError("valid_mask shape must match the patch's spatial dimensions.")
        mask = mask & np.isfinite(patch).all(axis=-1)
    if float(mask.mean()) < float(metadata.get("minimum_valid_fraction", 0.95)):
        raise Sentinel2DataError("Patch has too few clear, finite pixels for prediction.")

    input_bands = tuple(metadata["input_bands"])
    features, feature_names = build_feature_cube(
        patch[None, ...],
        names,
        selected_bands=input_bands,
        include_indices=any(name in metadata["feature_names"] for name in ("NDVI", "NDWI", "NDRE", "EVI")),
        index_names=tuple(
            name for name in metadata["feature_names"] if name in {"NDVI", "NDWI", "NDRE", "EVI"}
        ),
    )
    if tuple(feature_names) != tuple(metadata["feature_names"]):
        raise Sentinel2DataError("Patch feature order differs from the checkpoint configuration.")
    standardizer = _normalizer(metadata, checkpoint_path)
    normalized = standardizer.transform(features, mask[None, ...])
    if model_name == "cnn2d":
        model.eval()
        tensor = torch.from_numpy(normalized.transpose(0, 3, 1, 2)).to(device)
        with torch.no_grad():
            probabilities = torch.softmax(model(tensor), dim=1).cpu().numpy()[0]
    else:
        vector = summarize_patches(normalized, mask[None, ...])
        probabilities = model.predict_proba(vector)[0]
    classes = [int(value) for value in getattr(model, "classes_", range(len(probabilities)))]
    if len(classes) != len(probabilities):
        raise Sentinel2DataError("Model class order is inconsistent with its probability output.")
    class_mapping = metadata["class_mapping"]
    predicted_id = int(classes[int(np.argmax(probabilities))])
    return {
        "predicted_class": class_mapping.get(predicted_id, class_mapping.get(str(predicted_id))),
        "class_id": predicted_id,
        "probabilities": {
            str(class_mapping.get(class_id, class_mapping.get(str(class_id)))): float(probability)
            for class_id, probability in zip(classes, probabilities)
        },
    }
