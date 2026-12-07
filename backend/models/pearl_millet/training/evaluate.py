"""Re-evaluate the saved best checkpoint on the saved test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.pearl_millet.data.dataset import BandNormalizer, HyperspectralPatchDataset, load_dataset
from models.pearl_millet.models.cnn3d import Hyperspectral3DCNN
from models.pearl_millet.utils.checkpoint import load_checkpoint
from models.pearl_millet.utils.metrics import compute_metrics

MODEL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = MODEL_ROOT / "configs" / "pearl_millet.yaml"
DEFAULT_CHECKPOINT = MODEL_ROOT / "outputs" / "checkpoints" / "best_model.pth"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    args = parser.parse_args()
    from models.pearl_millet.training.trainer import load_config, _resolve

    root = Path(__file__).resolve().parents[4]
    config = load_config(args.config)
    output_root = _resolve(root, config["outputs"]["root"])
    data = config["data"]
    images, labels, _ = load_dataset(
        _resolve(root, data["data_path"]),
        _resolve(root, data["labels_path"]),
        _resolve(root, data["metadata_path"]),
    )
    with np.load(_resolve(root, "backend/models/pearl_millet/data/splits/split_indices.npz")) as archive:
        test_indices = archive["test"]
    normalizer = BandNormalizer.load(output_root / "preprocessing" / "normalization_stats.npz")
    dataset = HyperspectralPatchDataset(images, labels, test_indices, normalizer, data["layout"])
    loader = DataLoader(dataset, batch_size=int(config["training"]["batch_size"]), shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(_resolve(root, args.checkpoint), device)
    model = Hyperspectral3DCNN(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    truth, predictions = [], []
    with torch.inference_mode():
        for inputs, targets in loader:
            predictions.extend(model(inputs.to(device)).argmax(1).cpu().tolist())
            truth.extend(targets.tolist())
    mapping = checkpoint["class_mapping"]
    metrics = compute_metrics(truth, predictions, {int(key): value for key, value in mapping.items()})
    (output_root / "metrics" / "evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_root / "metrics" / "classification_report.txt").write_text(
        metrics["classification_report"], encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
