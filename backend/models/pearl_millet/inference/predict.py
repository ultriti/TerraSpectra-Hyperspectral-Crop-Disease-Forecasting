"""Single-patch inference using the normalizer embedded in a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from models.pearl_millet.data.preprocessing import BandNormalizer
from models.pearl_millet.models.cnn3d import Hyperspectral3DCNN
from models.pearl_millet.utils.checkpoint import load_checkpoint

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "outputs" / "checkpoints" / "best_model.pth"


def predict_patch(
    hyperspectral_patch: np.ndarray,
    checkpoint_path: str | Path | None = None,
    device: str | torch.device | None = None,
) -> dict:
    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = load_checkpoint(checkpoint_path, device)
    expected_bands = len(checkpoint["normalization"]["mean"])
    patch = np.asarray(hyperspectral_patch)
    if patch.ndim != 3:
        raise ValueError(f"Expected a single (height, width, bands) patch, received {patch.shape}.")
    if patch.shape[-1] != expected_bands:
        raise ValueError(f"Expected {expected_bands} bands, received {patch.shape[-1]}.")
    expected_height, expected_width = checkpoint["dataset_metadata"]["patch_shape"][:2]
    if list(patch.shape[:2]) != [expected_height, expected_width]:
        raise ValueError(f"Expected spatial shape {(expected_height, expected_width)}, received {patch.shape[:2]}.")
    normalizer = BandNormalizer(checkpoint["normalization"]["remove_bands"])
    normalizer.mean = np.asarray(checkpoint["normalization"]["mean"], dtype=np.float32)
    normalizer.std = np.asarray(checkpoint["normalization"]["std"], dtype=np.float32)
    inputs = torch.from_numpy(normalizer.transform(patch)).unsqueeze(0).to(device)
    model = Hyperspectral3DCNN(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        probabilities = torch.softmax(model(inputs), dim=1)[0].cpu().tolist()
    mapping = {int(key): value for key, value in checkpoint["class_mapping"].items()}
    class_id = int(np.argmax(probabilities))
    return {
        "predicted_class": mapping[class_id],
        "class_id": class_id,
        "probabilities": {mapping[index]: float(probabilities[index]) for index in sorted(mapping)},
    }


def main():
    parser = argparse.ArgumentParser(description="Predict water-stress class for one HSI patch.")
    parser.add_argument("--patch", required=True, help="Path to one H,W,B patch saved as a .npy file.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    args = parser.parse_args()
    patch = np.load(args.patch, allow_pickle=False)
    print(predict_patch(patch, args.checkpoint))


if __name__ == "__main__":
    main()
