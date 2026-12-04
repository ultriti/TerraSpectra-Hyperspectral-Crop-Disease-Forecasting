from __future__ import annotations

import json
import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from models.hyperion.data.band_processor import (
    load_band_information,
    load_band_quality_mask,
    select_usable_bands,
)
from models.hyperion.data.dataset import HyperionPatchDataset
from models.hyperion.data.normalization import PerBandNormalizer
from models.hyperion.data.pca import TrainingPCA
from models.hyperion.data.scene_loader import inspect_patch_dataset, load_patch_arrays, read_metadata
from models.hyperion.data.split import create_spatial_splits
from models.hyperion.models.factory import build_model
from models.hyperion.utils.checkpoint import load_checkpoint, save_checkpoint
from models.hyperion.utils.metrics import classification_metrics
from models.hyperion.utils.reproducibility import set_seed
from models.hyperion.utils.visualization import write_evaluation_plots


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def read_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML configuration: {config_path}")
    return config, config_path.parent


def _load_sample_quality(npz_path: Path, expected_shape: tuple[int, int]) -> np.ndarray | None:
    with np.load(npz_path, allow_pickle=False) as archive:
        if "sample_quality_mask" not in archive:
            return None
        mask = np.asarray(archive["sample_quality_mask"])
    if mask.shape != expected_shape or mask.dtype != np.bool_:
        raise ValueError(f"Unexpected sample quality mask: {mask.shape}, {mask.dtype}.")
    return mask


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    truth: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    context = torch.enable_grad if training else torch.inference_mode
    with context():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=use_amp)
            labels = labels.to(device, non_blocking=use_amp)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            losses.append(float(loss.detach().item()))
            truth.append(labels.detach().cpu().numpy())
            predictions.append(logits.detach().argmax(dim=1).cpu().numpy())
    return (
        float(np.mean(losses)),
        np.concatenate(truth),
        np.concatenate(predictions),
    )


def _write_history(history: dict[str, list[float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def _fit_one_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: dict[str, Any],
    device: torch.device,
    class_names: list[str],
    class_ids: list[int],
    band_indices: np.ndarray,
    normalizer: PerBandNormalizer,
    split_report: dict[str, Any],
    provenance: str,
    band_information: list[dict[str, Any]] | None,
    raw_band_count: int,
    sample_quality_used: bool,
    pca_enabled: bool,
    pca_components: int | None,
    pca_artifact: str | None,
    output_dir: Path,
) -> tuple[nn.Module, dict[str, list[float]], int]:
    model.to(device)
    train_counts = torch.bincount(
        torch.as_tensor(train_loader.dataset.labels[train_loader.dataset.indices], dtype=torch.long),
        minlength=len(class_names),
    ).float()
    weights = train_counts.sum() / (len(class_names) * train_counts.clamp_min(1))
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "validation_loss": [],
        "train_accuracy": [],
        "validation_accuracy": [],
        "validation_macro_f1": [],
    }
    best_f1, best_epoch, stale = -1.0, 0, 0
    best_path = output_dir / f"best_hyperion_{name}.pth"
    model_config = {"num_classes": len(class_names)}
    if name == "3dcnn":
        model_config.update(
            channels=[int(layer.out_channels) for layer in model.encoder.features if isinstance(layer, nn.Conv3d)],
            dropout=float(config["dropout"]),
        )
    else:
        model_config.update(
            channels=[int(layer.out_channels) for layer in model.encoder.features if isinstance(layer, nn.Conv3d)],
            embed_dim=int(config["embed_dim"]),
            depth=int(config["transformer_depth"]),
            heads=int(config["attention_heads"]),
            dropout=float(config["dropout"]),
        )
    model_config["patch_size"] = int(config["patch_size"])
    for epoch in range(1, int(config["epochs"]) + 1):
        train_loss, train_true, train_pred = _run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_true, val_pred = _run_epoch(
            model, validation_loader, criterion, device
        )
        val_macro_f1 = float(f1_score(val_true, val_pred, average="macro", zero_division=0))
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        history["train_accuracy"].append(float(np.mean(train_true == train_pred)))
        history["validation_accuracy"].append(float(np.mean(val_true == val_pred)))
        history["validation_macro_f1"].append(val_macro_f1)
        scheduler.step(val_macro_f1)
        state = {
            "model_state_dict": model.state_dict(),
            "model_name": name,
            "model_config": model_config,
            "class_names": class_names,
            "class_ids": class_ids,
            "band_indices": band_indices.tolist(),
            "raw_band_count": raw_band_count,
            "band_information": band_information,
            "sample_quality_mask_used": sample_quality_used,
            "normalization": {
                "mean": normalizer.mean.tolist(),
                "std": normalizer.std.tolist(),
            },
            "split_metadata": split_report,
            "training_provenance": provenance,
            "scientific_validity": provenance == "verified_real",
            "training_configuration": dict(config),
            "pca_configuration": {
                "enabled": pca_enabled,
                "n_components": pca_components,
            },
            "pca_artifact": pca_artifact,
            "epoch": epoch,
        }
        save_checkpoint(output_dir / f"last_hyperion_{name}.pth", state)
        if val_macro_f1 > best_f1:
            best_f1, best_epoch, stale = val_macro_f1, epoch, 0
            save_checkpoint(best_path, state)
        else:
            stale += 1
        if stale >= int(config["patience"]):
            break
    _write_history(history, output_dir / f"{name}_history.json")
    if best_epoch == 0:
        raise RuntimeError(f"No best checkpoint was selected for {name}.")
    return build_model(name, config, len(class_names)).to(device), history, best_epoch


def train_from_config(config_path: str | Path, allow_synthetic_demo: bool = False) -> dict[str, Any]:
    config, config_base = read_config(config_path)
    data_config = config["data"]
    training_config = config["training"]
    model_config = config["model"]
    paths = {key: _resolve(config_base, value) for key, value in data_config.items() if isinstance(value, str)}
    synthetic = bool(data_config.get("synthetic_data", False))
    ground_truth_verified = bool(data_config.get("ground_truth_verified", False))
    demo_allowed = allow_synthetic_demo or bool(training_config.get("allow_synthetic_demo", False))
    if synthetic and not demo_allowed:
        raise ValueError(
            "Supervised training is disabled: this configuration points to synthetic "
            "Hyperion demonstration data. Supply verified real scene-matched labels, or "
            "explicitly pass --allow-synthetic-demo for a non-scientific software demo."
        )
    if not synthetic and not ground_truth_verified:
        raise ValueError(
            "Training is disabled until ground_truth_verified is true and the configured "
            "observations have been matched to scene IDs, acquisition dates and locations."
        )
    set_seed(int(training_config["seed"]))
    patches, labels = load_patch_arrays(paths["patches"], paths["labels"])
    metadata = read_metadata(paths["metadata"])
    report = inspect_patch_dataset(patches, labels, metadata)
    label_column = "stress_label" if "stress_label" in metadata[0] else "label_id"
    if label_column not in metadata[0] or not np.array_equal(
        labels, np.asarray([int(row[label_column]) for row in metadata], dtype=np.int64)
    ):
        raise ValueError(f"Labels do not match {label_column} in the supplied metadata.")
    if not synthetic:
        required_real_fields = {"scene_id", "acquisition_date", "field_id", "observation_date"}
        missing_real_fields = sorted(required_real_fields.difference(metadata[0]))
        if missing_real_fields:
            raise ValueError(
                f"Real supervised training metadata is missing required fields: {missing_real_fields}"
            )
    split, split_report = create_spatial_splits(labels, metadata, int(training_config["seed"]))
    if "band_quality_mask" in paths:
        quality_mask = load_band_quality_mask(paths["band_quality_mask"])
    else:
        quality_mask = None
    band_indices = select_usable_bands(patches.shape[-1], quality_mask)
    band_information = (
        load_band_information(paths["band_information"], "Hyperion", patches.shape[-1])
        if "band_information" in paths
        else None
    )
    if quality_mask is not None and band_information is not None:
        metadata_quality = np.asarray(
            [row["quality_usable"] for row in band_information], dtype=bool
        )
        if not np.array_equal(quality_mask, metadata_quality):
            raise ValueError("Quality mask does not match the ordered band-information metadata.")
    sample_quality = _load_sample_quality(
        paths["band_quality_mask"], (len(patches), patches.shape[-1])
    ) if "band_quality_mask" in paths else None
    normalizer = PerBandNormalizer().fit(
        patches, split["train"], band_indices, sample_quality
    )
    pca_components_value = model_config.get("pca_components")
    pca = None
    pca_artifact = None
    if pca_components_value is not None:
        pca_components = int(pca_components_value)
        pca = TrainingPCA().fit(
            patches,
            split["train"],
            band_indices,
            normalizer,
            pca_components,
            sample_quality,
        )
        pca_artifact = str(Path("preprocessing") / "pca_transform.pkl")
    output_root = _resolve(config_base, config["outputs"]["root"])
    if synthetic:
        output_root = output_root / "demo_synthetic"
    output_root.mkdir(parents=True, exist_ok=True)
    split_dir = output_root / "data" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(split_dir / "split_indices.npz", **split)
    split_report.update(
        {
            "synthetic_data": synthetic,
            "spatial_independence_established": False,
            "source_dataset": str(paths["patches"]),
            "sample_counts": {name: int(len(indices)) for name, indices in split.items()},
        }
    )
    (split_dir / "split_info.json").write_text(json.dumps(split_report, indent=2), encoding="utf-8")
    normalizer_path = output_root / "preprocessing" / "normalization_stats.npz"
    normalizer.save(normalizer_path, band_indices)
    np.savez_compressed(
        output_root / "preprocessing" / "band_configuration.npz",
        band_indices=band_indices,
        quality_mask=quality_mask if quality_mask is not None else np.ones(patches.shape[-1], dtype=bool),
    )
    band_configuration = {
        "raw_band_count": int(patches.shape[-1]),
        "usable_band_indices_zero_based": band_indices.tolist(),
        "usable_band_indices_one_based": (band_indices + 1).tolist(),
        "band_information": (
            [band_information[int(index)] for index in band_indices]
            if band_information is not None
            else None
        ),
        "pca_applied": pca is not None,
        "pca_components": pca.n_components if pca is not None else None,
        "atmospheric_correction_applied": False,
    }
    (output_root / "preprocessing" / "band_configuration.json").write_text(
        json.dumps(band_configuration, indent=2), encoding="utf-8"
    )
    if pca is not None:
        pca.save(output_root / pca_artifact)
    class_ids = sorted(int(value) for value in np.unique(labels))
    class_names_by_id = {
        label: next(
            (
                row.get("stress_class", row.get("condition_label", row.get("class_name", str(label))))
                for row, row_label in zip(metadata, labels)
                if int(row_label) == label
            ),
            str(label),
        )
        for label in class_ids
    }
    class_names = [class_names_by_id[label] for label in class_ids]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = HyperionPatchDataset(
        patches, labels, split["train"], band_indices, normalizer, sample_quality, pca
    )
    validation_dataset = HyperionPatchDataset(
        patches, labels, split["validation"], band_indices, normalizer, sample_quality, pca
    )
    loader_settings = {
        "batch_size": int(training_config["batch_size"]),
        "num_workers": int(training_config.get("num_workers", 0)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_settings)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_settings)
    results: dict[str, Any] = {
        "provenance": "synthetic" if synthetic else "verified_real",
        "scientific_validity": not synthetic and ground_truth_verified,
        "inspection": report,
        "split": split_report,
        "models": {},
        "class_names": class_names,
    }
    histories: dict[str, dict[str, list[float]]] = {}
    if class_ids != list(range(len(class_ids))):
        raise ValueError(
            "Class IDs must be contiguous integers starting at 0; provide a documented "
            "class mapping before training."
        )
    for model_name in ("3dcnn", "hybrid"):
        model = build_model(model_name, model_config, len(class_names))
        best_model, history, best_epoch = _fit_one_model(
            model_name,
            model,
            train_loader,
            validation_loader,
            {**training_config, **model_config},
            device,
            class_names,
            class_ids,
            band_indices,
            normalizer,
            split_report,
            "synthetic" if synthetic else "verified_real",
            band_information,
            patches.shape[-1],
            sample_quality is not None,
            pca is not None,
            pca_components_value,
            pca_artifact,
            output_root / "checkpoints",
        )
        histories[model_name] = history
        checkpoint = load_checkpoint(output_root / "checkpoints" / f"best_hyperion_{model_name}.pth", device)
        best_model.load_state_dict(checkpoint["model_state_dict"])
        test_dataset = HyperionPatchDataset(
            patches, labels, split["test"], band_indices, normalizer, sample_quality, pca
        )
        test_loader = DataLoader(test_dataset, shuffle=False, **loader_settings)
        criterion = nn.CrossEntropyLoss()
        test_loss, truth, prediction = _run_epoch(best_model, test_loader, criterion, device)
        metrics = classification_metrics(truth, prediction, class_names)
        metrics.update({"loss": test_loss, "best_epoch": best_epoch, "test_samples": len(truth)})
        results["models"][model_name] = metrics
        if model_name == "hybrid":
            prediction_path = output_root / "predictions" / "test_predictions.csv"
            prediction_path.parent.mkdir(parents=True, exist_ok=True)
            with prediction_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    ["sample_index", "true_class_id", "true_class", "predicted_class_id", "predicted_class"]
                )
                for sample_index, true_id, pred_id in zip(split["test"], truth, prediction):
                    writer.writerow(
                        [
                            int(sample_index),
                            int(true_id),
                            class_names[int(true_id)],
                            int(pred_id),
                            class_names[int(pred_id)],
                        ]
                    )
            (output_root / "metrics" / "classification_report.txt").parent.mkdir(parents=True, exist_ok=True)
            (output_root / "metrics" / "classification_report.txt").write_text(
                metrics["classification_report"], encoding="utf-8"
            )
    write_evaluation_plots(results, histories, output_root / "plots")
    (output_root / "metrics" / "training_history.json").write_text(
        json.dumps(histories, indent=2), encoding="utf-8"
    )
    comparison = {
        "data_provenance": results["provenance"],
        "scientific_validity": results["scientific_validity"],
        "class_names": class_names,
        "comparison": results["models"],
    }
    metrics_path = output_root / "metrics" / "evaluation.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison


def evaluate_checkpoint(config_path: str | Path, checkpoint_path: str | Path) -> dict[str, Any]:
    """Re-evaluate a saved model on the fixed test indices without fitting anything."""
    config, config_base = read_config(config_path)
    data = config["data"]
    paths = {key: _resolve(config_base, value) for key, value in data.items() if isinstance(value, str)}
    patches, labels = load_patch_arrays(paths["patches"], paths["labels"])
    metadata = read_metadata(paths["metadata"])
    output_root = _resolve(config_base, config["outputs"]["root"])
    if bool(data.get("synthetic_data", False)):
        output_root /= "demo_synthetic"
    with np.load(output_root / "data" / "splits" / "split_indices.npz", allow_pickle=False) as archive:
        test_indices = np.asarray(archive["test"], dtype=np.int64)
    checkpoint = load_checkpoint(checkpoint_path)
    normalizer = PerBandNormalizer()
    normalizer.mean = np.asarray(checkpoint["normalization"]["mean"], dtype=np.float32)
    normalizer.std = np.asarray(checkpoint["normalization"]["std"], dtype=np.float32)
    band_indices = np.asarray(checkpoint["band_indices"], dtype=np.int64)
    pca = (
        TrainingPCA.load(output_root / checkpoint["pca_artifact"])
        if checkpoint.get("pca_configuration", {}).get("enabled")
        else None
    )
    sample_quality = (
        _load_sample_quality(paths["band_quality_mask"], (len(patches), patches.shape[-1]))
        if "band_quality_mask" in paths
        else None
    )
    test_dataset = HyperionPatchDataset(
        patches, labels, test_indices, band_indices, normalizer, sample_quality, pca
    )
    model = build_model(checkpoint["model_name"], checkpoint["model_config"], len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loss, truth, prediction = _run_epoch(
        model,
        DataLoader(test_dataset, batch_size=int(config["training"]["batch_size"]), shuffle=False),
        nn.CrossEntropyLoss(),
        device,
    )
    report = classification_metrics(truth, prediction, checkpoint["class_names"])
    report.update({"loss": loss, "test_samples": len(truth), "checkpoint": str(checkpoint_path)})
    if len(metadata) != len(labels):
        raise ValueError("Metadata sample count changed since training.")
    return report
