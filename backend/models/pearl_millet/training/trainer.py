"""Training, validation, early stopping, checkpointing, and final test evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from models.pearl_millet.data.dataset import (
    CLASS_NAMES,
    BandNormalizer,
    HyperspectralPatchDataset,
    create_splits,
    inspect_dataset,
    load_band_metadata,
    load_dataset,
    save_splits,
    write_inspection_report,
)
from models.pearl_millet.models.cnn3d import Hyperspectral3DCNN
from models.pearl_millet.utils.checkpoint import save_checkpoint
from models.pearl_millet.utils.metrics import compute_metrics
from models.pearl_millet.utils.reproducibility import set_seed
from models.pearl_millet.utils.visualization import save_evaluation_plots, save_training_plots


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return config


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _epoch(model, loader, loss_fn, device, optimizer=None, scaler=None, amp=False):
    training = optimizer is not None
    model.train(training)
    loss_total = 0.0
    y_true, y_pred = [], []
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(inputs)
                loss = loss_fn(logits, labels)
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        loss_total += float(loss.detach()) * len(labels)
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(logits.detach().argmax(dim=1).cpu().tolist())
    return loss_total / len(loader.dataset), np.asarray(y_true), np.asarray(y_pred)


def train(config_path: str | Path, data_override: str | None = None, epochs_override: int | None = None) -> dict:
    config = load_config(config_path)
    root = Path(__file__).resolve().parents[4]
    set_seed(int(config["seed"]))
    data_config = config["data"]
    configured_classes = {int(key): value for key, value in data_config["class_mapping"].items()}
    if configured_classes != CLASS_NAMES:
        raise ValueError(f"Configuration class mapping must be {CLASS_NAMES}.")
    if config["preprocessing"].get("normalization") != "standard":
        raise ValueError("Only training-split per-band standard normalization is currently supported.")
    data_path = _resolve(root, data_override or data_config["data_path"])
    labels_path = _resolve(root, data_config["labels_path"]) if data_config.get("labels_path") else None
    metadata_path = _resolve(root, data_config["metadata_path"]) if data_config.get("metadata_path") else None
    band_path = _resolve(root, data_config["band_metadata_path"]) if data_config.get("band_metadata_path") else None
    output_root = _resolve(root, config["outputs"]["root"])
    split_dir = _resolve(root, "backend/models/pearl_millet/data/splits")
    images, labels, metadata = load_dataset(data_path, labels_path, metadata_path)
    bands = images.shape[-1] if data_config["layout"] == "channels_last" else images.shape[1]
    height, width = images.shape[1:3] if data_config["layout"] == "channels_last" else images.shape[2:4]
    expected_size = data_config.get("expected_patch_size")
    if expected_size and [height, width] != list(expected_size):
        raise ValueError(f"Expected {expected_size} spatial patch size; dataset has {[height, width]}.")
    if bands != int(data_config["expected_bands"]):
        raise ValueError(f"Expected {data_config['expected_bands']} bands; dataset has {bands}.")
    if metadata_path is not None and not metadata:
        raise ValueError(f"Metadata file contained no sample rows: {metadata_path}")

    report = inspect_dataset(images, labels, metadata)
    report["data_path"] = str(data_path)
    report["band_order"] = load_band_metadata(band_path, data_config.get("sensor_name"), bands)
    report["class_mapping"] = {str(key): value for key, value in CLASS_NAMES.items()}

    splits, split_report = create_splits(
        labels,
        metadata,
        config["split"],
        int(config["seed"]),
        config["split"].get("group_column"),
        config["split"].get("spatial_axis", "longitude"),
    )
    split_report["dataset_path"] = str(data_path)
    save_splits(splits, split_report, split_dir)
    requested_removals = config["preprocessing"].get("remove_bands", [])
    source_unusable = report["band_order"].get("source_unusable_band_indices", [])
    normalizer = BandNormalizer(sorted(set(requested_removals) | set(source_unusable)))
    normalizer.fit(images, splits["train"], data_config["layout"])
    report["noisy_band_inspection"] = {
        "training_band_standard_deviation": normalizer.band_standard_deviation.tolist(),
        "near_constant_band_indices": np.flatnonzero(
            normalizer.band_standard_deviation < 1e-8
        ).tolist(),
        "source_unusable_band_indices": source_unusable,
        "removed_band_indices": normalizer.remove_bands,
        "removal_reason": "configured or explicitly marked unusable by source band metadata",
    }
    report["normalization_training_invalid_value_count"] = normalizer.training_invalid_value_count
    write_inspection_report(report, output_root / "metrics" / "dataset_inspection.json")
    print(json.dumps(report, indent=2))
    preprocessing_path = output_root / "preprocessing" / "normalization_stats.npz"
    normalizer.save(preprocessing_path)

    batch_size = int(config["training"]["batch_size"])
    workers = int(config["training"].get("num_workers", 0))
    loaders = {
        name: DataLoader(
            HyperspectralPatchDataset(images, labels, indices, normalizer, data_config["layout"]),
            batch_size=batch_size,
            shuffle=name == "train",
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
        )
        for name, indices in splits.items()
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = config["model"]
    model_args = {
        "input_bands": bands - len(normalizer.remove_bands),
        "num_classes": len(CLASS_NAMES),
        "channels": model_config["channels"],
        "kernel_size": int(model_config["kernel_size"]),
        "dropout": float(model_config["dropout"]),
    }
    model = Hyperspectral3DCNN(**model_args).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    loss_fn = torch.nn.CrossEntropyLoss()
    use_amp = device.type == "cuda" and bool(config["training"].get("mixed_precision", True))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    max_epochs = int(epochs_override or config["training"]["epochs"])
    patience = int(config["training"]["patience"])
    best_f1, best_epoch, stale_epochs = -1.0, 0, 0
    history = {"train_loss": [], "validation_loss": [], "train_accuracy": [], "validation_accuracy": []}
    checkpoint_args = {
        "model_config": model_args,
        "class_mapping": {int(key): value for key, value in CLASS_NAMES.items()},
        "spectral_band_config": report["band_order"],
        "normalization": normalizer.to_dict(),
        "training_config": config["training"],
        "split_metadata": split_report,
        "dataset_metadata": report,
        "seed": int(config["seed"]),
    }
    best_path = output_root / "checkpoints" / "best_model.pth"

    for epoch in range(1, max_epochs + 1):
        train_loss, train_true, train_pred = _epoch(
            model, loaders["train"], loss_fn, device, optimizer, scaler, use_amp
        )
        val_loss, val_true, val_pred = _epoch(model, loaders["validation"], loss_fn, device)
        train_metrics = compute_metrics(train_true, train_pred, CLASS_NAMES)
        val_metrics = compute_metrics(val_true, val_pred, CLASS_NAMES)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["validation_accuracy"].append(val_metrics["accuracy"])
        scheduler.step(val_metrics["macro_f1"])
        print(
            f"Epoch {epoch:03d}/{max_epochs} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}"
        )
        state = {
            "model_state_dict": model.state_dict(),
            **checkpoint_args,
            "epoch": epoch,
            "validation_metrics": val_metrics,
            "history": history,
        }
        save_checkpoint(output_root / "checkpoints" / "last_model.pth", state)
        if val_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, stale_epochs = val_metrics["macro_f1"], epoch, 0
            save_checkpoint(best_path, state)
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            print(f"Early stopping after {epoch} epochs; best epoch was {best_epoch}.")
            break

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    test_loss, test_true, test_pred = _epoch(model, loaders["test"], loss_fn, device)
    test_metrics = compute_metrics(test_true, test_pred, CLASS_NAMES)
    test_metrics["loss"] = test_loss
    metrics_dir = output_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "evaluation.json").write_text(
        json.dumps({"test": test_metrics, "best_epoch": best_epoch, "split": split_report}, indent=2),
        encoding="utf-8",
    )
    (metrics_dir / "classification_report.txt").write_text(
        test_metrics["classification_report"], encoding="utf-8"
    )
    save_training_plots(history, output_root / "plots")
    save_evaluation_plots(test_metrics, output_root / "plots")
    predictions_dir = output_root / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    with (predictions_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        import csv

        writer = csv.writer(stream)
        writer.writerow(["sample_index", "true_class_id", "true_class", "predicted_class_id", "predicted_class"])
        for index, truth, prediction in zip(splits["test"], test_true, test_pred):
            writer.writerow([int(index), int(truth), CLASS_NAMES[int(truth)], int(prediction), CLASS_NAMES[int(prediction)]])
    print(json.dumps({"test_metrics": test_metrics, "best_epoch": best_epoch, "device": str(device)}, indent=2))
    return test_metrics
