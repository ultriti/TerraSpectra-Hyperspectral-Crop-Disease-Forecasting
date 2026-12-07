from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from models.hyperion.data.normalization import PerBandNormalizer
from models.hyperion.data.pca import TrainingPCA
from models.hyperion.models.factory import build_model
from models.hyperion.utils.checkpoint import load_checkpoint


def _load_model(
    checkpoint_path: str | Path, device: str | torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = load_checkpoint(checkpoint_path, device)
    class_count = len(checkpoint["class_names"])
    model = build_model(checkpoint["model_name"], checkpoint["model_config"], class_count)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


def _load_preprocessor(
    checkpoint_path: str | Path, checkpoint: dict[str, Any]
) -> tuple[PerBandNormalizer, np.ndarray, TrainingPCA | None]:
    normalizer = PerBandNormalizer()
    normalizer.mean = np.asarray(checkpoint["normalization"]["mean"], dtype=np.float32)
    normalizer.std = np.asarray(checkpoint["normalization"]["std"], dtype=np.float32)
    band_indices = np.asarray(checkpoint["band_indices"], dtype=np.int64)
    if len(normalizer.mean) != len(band_indices):
        raise ValueError("Checkpoint normalization and band-index dimensions differ.")
    pca = None
    if checkpoint.get("pca_configuration", {}).get("enabled"):
        artifact = Path(checkpoint_path).resolve().parent.parent / checkpoint["pca_artifact"]
        pca = TrainingPCA.load(artifact)
    return normalizer, band_indices, pca


def _transform_patch(
    patch: np.ndarray,
    normalizer: PerBandNormalizer,
    band_indices: np.ndarray,
    pca: TrainingPCA | None,
    sample_quality: np.ndarray | None = None,
) -> np.ndarray:
    if pca is not None:
        return pca.transform_patch(patch, band_indices, normalizer, sample_quality)
    return normalizer.transform_patch(patch, band_indices, sample_quality)


def predict_patch(
    hyperspectral_patch: np.ndarray,
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
    sample_quality: np.ndarray | None = None,
) -> dict[str, Any]:
    """Classify a single raw H,W,B patch using the checkpoint's training transforms."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, checkpoint = _load_model(checkpoint_path, device)
    patch = np.asarray(hyperspectral_patch)
    if patch.ndim != 3:
        raise ValueError(f"Expected (height,width,bands) patch, received {patch.shape}.")
    if patch.shape[-1] != int(checkpoint["raw_band_count"]):
        raise ValueError(
            f"Expected {checkpoint['raw_band_count']} raw bands, received {patch.shape[-1]}."
        )
    expected_size = int(checkpoint["model_config"]["patch_size"])
    if patch.shape[:2] != (expected_size, expected_size):
        raise ValueError(
            f"Expected spatial shape {(expected_size, expected_size)}, received {patch.shape[:2]}."
        )
    if checkpoint.get("sample_quality_mask_used", False) and sample_quality is None:
        raise ValueError("This checkpoint was trained with per-sample band masks; supply sample_quality.")
    normalizer, band_indices, pca = _load_preprocessor(checkpoint_path, checkpoint)
    tensor = torch.from_numpy(
        _transform_patch(patch, normalizer, band_indices, pca, sample_quality)
    ).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    class_ids = [int(value) for value in checkpoint["class_ids"]]
    class_names = list(checkpoint["class_names"])
    winner = int(np.argmax(probabilities))
    return {
        "predicted_class": class_names[winner],
        "class_id": class_ids[winner],
        "probabilities": {
            name: float(probabilities[index]) for index, name in enumerate(class_names)
        },
        "scientific_validity": bool(checkpoint.get("scientific_validity", False)),
        "training_provenance": checkpoint.get("training_provenance", "unknown"),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Classify one raw Hyperion H,W,B patch.")
    parser.add_argument("--patch", required=True, help="NPY file containing one H,W,B patch.")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    patch = np.load(args.patch, allow_pickle=False)
    print(predict_patch(patch, args.checkpoint))


if __name__ == "__main__":
    main()
