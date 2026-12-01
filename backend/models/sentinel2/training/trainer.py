from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from ..data.dataset import Sentinel2PatchDataset
from ..data.feature_engineering import build_feature_cube
from ..data.normalization import PerBandStandardizer
from ..geospatial.spatial_split import make_spatial_splits, save_splits
from ..models.cnn2d import Sentinel2CNN2D
from ..models.feature_vectors import summarize_patches
from ..models.random_forest import build_random_forest
from ..models.xgboost_model import build_xgboost
from ..utils.checkpoint import save_cnn, save_estimator
from ..utils.errors import Sentinel2DataError, TrainingBlockedError
from ..utils.provenance import assert_training_provenance
from ..utils.reproducibility import seed_everything
from ..utils.visualization import save_confusion_matrix, save_learning_curves, save_per_class_f1
from .evaluate import CLASS_NAMES, classification_metrics


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _load_prepared_dataset(path: Path):
    if not path.is_file():
        raise Sentinel2DataError(
            f"Prepared dataset is missing: {path}. Prepare actual scenes first; no demo arrays are substituted."
        )
    provenance_path = path.with_suffix(".provenance.json")
    if not provenance_path.is_file():
        raise TrainingBlockedError(f"Dataset provenance record is missing: {provenance_path}.")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as archive:
        patches = np.asarray(archive["patches"], dtype=np.float32)
        valid_masks = np.asarray(archive["valid_masks"], dtype=bool)
        labels = np.asarray(archive["labels"], dtype=np.int64)
        band_names = tuple(str(name) for name in archive["band_names"].tolist())
    if patches.ndim != 4 or valid_masks.shape != patches.shape[:3]:
        raise Sentinel2DataError("Prepared patch or valid-mask dimensions are inconsistent.")
    if len(labels) != len(patches) or len(provenance.get("records", [])) != len(labels):
        raise Sentinel2DataError("Prepared labels/provenance do not match the sample count.")
    if set(np.unique(labels).tolist()) != {0, 1, 2}:
        raise Sentinel2DataError("Training requires all three class IDs (0, 1, 2).")
    return patches, valid_masks, labels, band_names, provenance


def _check_provenance(config: dict, provenance: dict) -> None:
    dataset_config = config["dataset"]
    scenes = provenance.get("scene_provenance", [])
    if not scenes:
        raise TrainingBlockedError("Prepared data does not record source-scene provenance.")
    assert_training_provenance(
        synthetic_data=bool(dataset_config.get("synthetic_data", False))
        or bool(provenance.get("synthetic_data", False)),
        ground_truth_verified=bool(dataset_config.get("ground_truth_verified", False))
        and bool(provenance.get("ground_truth_verified", False)),
        ground_truth_columns=provenance.get("ground_truth_columns", []),
    )
    for scene in scenes:
        assert_training_provenance(
            synthetic_data=False,
            ground_truth_verified=True,
            ground_truth_columns=provenance.get("ground_truth_columns", []),
            scene_tags=scene.get("tags", {}),
        )


def _validate_splits(splits: dict[str, np.ndarray], labels: np.ndarray) -> None:
    for name, indices in splits.items():
        present = set(np.unique(labels[indices]).tolist())
        if present != {0, 1, 2}:
            raise Sentinel2DataError(
                f"The {name} split has class IDs {sorted(present)}; all three classes are required. "
                "Adjust the spatial block size or collect more independent labeled regions."
            )


def _run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, use_amp=False):
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total_samples = 0.0, 0, 0
    all_targets, all_predictions = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.cuda.amp.autocast(enabled=bool(use_amp)):
                logits = model(images)
                loss = criterion(logits, targets)
            if training:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        predictions = logits.argmax(dim=1)
        total_loss += float(loss.item()) * len(targets)
        total_correct += int((predictions == targets).sum().item())
        total_samples += len(targets)
        all_targets.extend(targets.detach().cpu().tolist())
        all_predictions.extend(predictions.detach().cpu().tolist())
    return {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": total_correct / max(total_samples, 1),
        "targets": np.asarray(all_targets, dtype=np.int64),
        "predictions": np.asarray(all_predictions, dtype=np.int64),
    }


def _train_cnn(
    features: np.ndarray,
    labels: np.ndarray,
    splits: dict[str, np.ndarray],
    config: dict,
    checkpoint_path: Path,
    metadata: dict,
    plots_dir: Path,
) -> tuple[Sentinel2CNN2D, dict[str, list[float]], dict[str, np.ndarray]]:
    cfg = config["models"]["cnn2d"]
    seed_everything(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Sentinel2PatchDataset(features, labels)
    train_loader = DataLoader(
        Subset(dataset, splits["train"].tolist()),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        Subset(dataset, splits["validation"].tolist()),
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    model_config = {
        "input_channels": int(features.shape[-1]),
        "channels": tuple(int(value) for value in cfg["channels"]),
        "num_classes": 3,
        "dropout": float(cfg["dropout"]),
    }
    model = Sentinel2CNN2D(**model_config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    history = {
        "train_loss": [],
        "validation_loss": [],
        "train_accuracy": [],
        "validation_accuracy": [],
        "validation_macro_f1": [],
    }
    best_f1, stale_epochs, best_state = -1.0, 0, None
    for _epoch in range(int(cfg["epochs"])):
        train_result = _run_epoch(
            model, train_loader, criterion, device, optimizer, scaler, use_amp
        )
        validation_result = _run_epoch(model, validation_loader, criterion, device)
        validation_f1 = classification_metrics(
            validation_result["targets"], validation_result["predictions"]
        )["macro_f1"]
        scheduler.step(validation_result["loss"])
        history["train_loss"].append(train_result["loss"])
        history["validation_loss"].append(validation_result["loss"])
        history["train_accuracy"].append(train_result["accuracy"])
        history["validation_accuracy"].append(validation_result["accuracy"])
        history["validation_macro_f1"].append(validation_f1)
        if validation_f1 > best_f1:
            best_f1, stale_epochs = validation_f1, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale_epochs += 1
            if stale_epochs >= int(cfg["patience"]):
                break
    if best_state is None:
        raise RuntimeError("CNN training finished without a validation checkpoint.")
    model.load_state_dict(best_state)
    metadata = dict(metadata)
    metadata["architecture"] = model_config
    metadata["best_validation_macro_f1"] = float(best_f1)
    save_cnn(checkpoint_path, model, metadata)
    save_learning_curves(
        {
            "train_loss": history["train_loss"],
            "validation_loss": history["validation_loss"],
            "train_accuracy": history["train_accuracy"],
            "validation_accuracy": history["validation_accuracy"],
        },
        plots_dir,
    )
    model.eval()
    return model, history, {"device": str(device)}


def train_all(config: dict, repository_root: str | Path) -> dict[str, Any]:
    root = Path(repository_root).resolve()
    seed_everything(int(config["seed"]))
    dataset_config = config["dataset"]
    if bool(dataset_config.get("synthetic_data", False)):
        raise TrainingBlockedError(
            "Training is disabled: config marks the available Sentinel-2 data synthetic."
        )
    if not bool(dataset_config.get("ground_truth_verified", False)):
        raise TrainingBlockedError(
            "Training is disabled: independently verified scene/date-matched ground truth is required."
        )
    prepared_path = _resolve(root, dataset_config["prepared_dataset"])
    patches, valid_masks, labels, input_bands, provenance = _load_prepared_dataset(prepared_path)
    _check_provenance(config, provenance)
    expected_bands = tuple(config["bands"]["selected"])
    if input_bands != expected_bands:
        raise Sentinel2DataError(
            f"Prepared band order {input_bands} differs from config {expected_bands}."
        )

    features, feature_names = build_feature_cube(
        patches,
        input_bands,
        selected_bands=expected_bands,
        include_indices=bool(config["features"]["include_vegetation_indices"]),
        index_names=tuple(config["features"]["vegetation_indices"]),
    )
    metadata_frame = __import__("pandas").DataFrame(provenance["records"])
    from rasterio.crs import CRS

    splits_cfg = config["splits"]
    splits = make_spatial_splits(
        metadata_frame,
        labels,
        group_column=str(splits_cfg["group_column"]),
        train_fraction=float(splits_cfg["train"]),
        validation_fraction=float(splits_cfg["validation"]),
        test_fraction=float(splits_cfg["test"]),
        seed=int(config["seed"]),
        scene_crs=CRS.from_epsg(3857),
        spatial_block_size_m=float(splits_cfg["spatial_block_size_m"]),
    )
    _validate_splits(splits, labels)

    output_root = _resolve(root, config["outputs"]["root"])
    checkpoints_dir = output_root / "checkpoints"
    metrics_dir = output_root / "metrics"
    plots_dir = output_root / "plots"
    predictions_dir = output_root / "predictions"
    preprocessing_dir = output_root / "preprocessing"
    for directory in (checkpoints_dir, metrics_dir, plots_dir, predictions_dir, preprocessing_dir):
        directory.mkdir(parents=True, exist_ok=True)

    save_splits(splits, output_root / "splits.npz", int(config["seed"]))
    standardizer = PerBandStandardizer().fit(features, splits["train"], valid_masks)
    normalized = standardizer.transform(features, valid_masks)
    normalization_path = preprocessing_dir / "normalization_stats.npz"
    standardizer.save(normalization_path, feature_names)
    metadata = {
        "class_mapping": config["dataset"]["class_mapping"],
        "input_bands": list(input_bands),
        "feature_names": list(feature_names),
        "patch_size": int(config["features"]["patch_size"]),
        "minimum_valid_fraction": float(config["features"]["minimum_valid_fraction"]),
        "normalization_artifact": str(
            Path("..") / "preprocessing" / normalization_path.name
        ),
        "training_config": config,
        "dataset_provenance": {
            "scene_provenance": provenance["scene_provenance"],
            "patch_count": provenance["patch_count"],
        },
        "split_artifact": str(output_root / "splits.npz"),
    }

    vectors = summarize_patches(normalized, valid_masks)
    results: dict[str, Any] = {}
    predictions_by_model = {}
    for model_name, builder, filename in (
        (
            "random_forest",
            lambda: build_random_forest(
                **config["models"]["random_forest"], seed=int(config["seed"])
            ),
            "random_forest.joblib",
        ),
        (
            "xgboost",
            lambda: build_xgboost(
                **config["models"]["xgboost"], seed=int(config["seed"])
            ),
            "xgboost.joblib",
        ),
    ):
        model = builder()
        model.fit(vectors[splits["train"]], labels[splits["train"]])
        validation_predictions = model.predict(vectors[splits["validation"]])
        test_predictions = model.predict(vectors[splits["test"]])
        predictions_by_model[model_name] = test_predictions
        results[model_name] = {
            "validation": classification_metrics(
                labels[splits["validation"]], validation_predictions
            ),
            "test": classification_metrics(labels[splits["test"]], test_predictions),
        }
        save_estimator(checkpoints_dir / filename, model, metadata)

    cnn, history, runtime = _train_cnn(
        normalized,
        labels,
        splits,
        config,
        checkpoints_dir / "cnn2d.pth",
        metadata,
        plots_dir / "cnn2d",
    )
    device = torch.device(runtime["device"])
    test_dataset = Sentinel2PatchDataset(normalized, labels)
    test_loader = DataLoader(
        Subset(test_dataset, splits["test"].tolist()),
        batch_size=int(config["models"]["cnn2d"]["batch_size"]),
        shuffle=False,
    )
    cnn_test = _run_epoch(cnn, test_loader, nn.CrossEntropyLoss(), device)
    predictions_by_model["cnn2d"] = cnn_test["predictions"]
    results["cnn2d"] = {
        "validation": {
            "best_macro_f1": float(max(history["validation_macro_f1"])),
            "epochs_trained": len(history["train_loss"]),
        },
        "test": classification_metrics(cnn_test["targets"], cnn_test["predictions"]),
    }

    for model_name, model_result in results.items():
        model_plot_dir = plots_dir / model_name
        model_plot_dir.mkdir(parents=True, exist_ok=True)
        report = model_result["test"]["classification_report"]
        save_confusion_matrix(
            model_result["test"]["confusion_matrix"],
            model_plot_dir / "confusion_matrix.png",
        )
        save_per_class_f1(report, model_plot_dir / "per_class_f1.png")
        (metrics_dir / f"{model_name}_classification_report.txt").write_text(
            _format_report(report), encoding="utf-8"
        )

    predictions_path = predictions_dir / "test_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["sample_id", "field_id", "true_class", *predictions_by_model.keys()])
        records = provenance["records"]
        for test_position, index in enumerate(splits["test"]):
            record = records[int(index)]
            writer.writerow([
                record.get("sample_id", ""),
                record.get("field_id", ""),
                int(labels[index]),
                *[int(predictions_by_model[name][test_position]) for name in predictions_by_model],
            ])
    evaluation = {
        "models": results,
        "class_mapping": config["dataset"]["class_mapping"],
        "split_sizes": {name: int(len(indices)) for name, indices in splits.items()},
        "dataset_provenance": provenance,
        "test_predictions": str(predictions_path),
    }
    (metrics_dir / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return evaluation


def _format_report(report: dict) -> str:
    lines = ["class precision recall f1-score support"]
    for name in CLASS_NAMES:
        metrics = report[name]
        lines.append(
            f"{name:>5} {metrics['precision']:.4f} {metrics['recall']:.4f} "
            f"{metrics['f1-score']:.4f} {int(metrics['support'])}"
        )
    lines.append(f"accuracy {report['accuracy']:.4f}")
    lines.append(f"macro avg f1 {report['macro avg']['f1-score']:.4f}")
    lines.append(f"weighted avg f1 {report['weighted avg']['f1-score']:.4f}")
    return "\n".join(lines) + "\n"
