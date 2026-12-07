from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def write_evaluation_plots(
    results: dict[str, Any], histories: dict[str, dict[str, list[float]]], output_dir: Path
) -> None:
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
    except ImportError as exc:
        raise ImportError("Matplotlib and scikit-learn are required for evaluation plots.") from exc
    output_dir.mkdir(parents=True, exist_ok=True)
    hybrid = results["models"]["hybrid"]
    names = results["class_names"]
    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(hybrid["confusion_matrix"]), display_labels=names
    ).plot(ax=axis, colorbar=False)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4))
    x = range(len(names))
    width = 0.25
    for offset, metric in enumerate(("precision", "recall", "f1_score")):
        axis.bar(
            [value + (offset - 1) * width for value in x],
            [hybrid["per_class"][name][metric] for name in names],
            width,
            label=metric,
        )
    axis.set_xticks(list(x), names)
    axis.set_ylim(0, 1)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "class_performance.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    model_names = list(results["models"])
    axis.bar(
        model_names,
        [results["models"][name]["macro_f1"] for name in model_names],
        color=["#5b8ff9", "#61dDAa"],
    )
    axis.set_ylabel("Test macro-F1")
    axis.set_ylim(0, 1)
    axis.set_title("3D-CNN baseline vs. 3D-CNN + ViT")
    figure.tight_layout()
    figure.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close(figure)

    for model_name, history in histories.items():
        epochs = range(1, len(history["train_loss"]) + 1)
        if model_name == "hybrid":
            for key, title, filename in (
                ("train_loss", "Training loss", "training_loss.png"),
                ("validation_loss", "Validation loss", "validation_loss.png"),
                ("train_accuracy", "Training accuracy", "training_accuracy.png"),
                ("validation_accuracy", "Validation accuracy", "validation_accuracy.png"),
            ):
                figure, axis = plt.subplots(figsize=(6, 4))
                axis.plot(epochs, history[key])
                axis.set_xlabel("Epoch")
                axis.set_title(title)
                figure.tight_layout()
                figure.savefig(output_dir / filename, dpi=150)
                plt.close(figure)
        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(epochs, history["train_loss"], label="Train")
        axes[0].plot(epochs, history["validation_loss"], label="Validation")
        axes[0].set_title("Loss")
        axes[0].legend()
        axes[1].plot(epochs, history["train_accuracy"], label="Train")
        axes[1].plot(epochs, history["validation_accuracy"], label="Validation")
        axes[1].set_title("Accuracy")
        axes[1].legend()
        figure.suptitle(model_name)
        figure.tight_layout()
        figure.savefig(output_dir / f"{model_name}_training.png", dpi=150)
        plt.close(figure)


def write_scene_visualizations(
    cube: np.ndarray,
    wavelengths_nm: list[float],
    valid_pixels: np.ndarray,
    output_dir: str | Path,
    ground_truth: np.ndarray | None = None,
    prediction: np.ndarray | None = None,
    confidence: np.ndarray | None = None,
) -> list[Path]:
    """Write spectral quicklooks and optional maps; RGB bands use nearest wavelengths."""
    import matplotlib.pyplot as plt

    if cube.ndim != 3 or len(wavelengths_nm) != cube.shape[-1]:
        raise ValueError("Cube shape and wavelength metadata do not agree.")
    if valid_pixels.shape != cube.shape[:2]:
        raise ValueError("valid_pixels must match the cube's spatial dimensions.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    wavelengths = np.asarray(wavelengths_nm, dtype=np.float64)
    selected = [int(np.argmin(np.abs(wavelengths - target))) for target in (650, 550, 450)]
    rgb_channels = []
    for band in selected:
        image = np.asarray(cube[..., band], dtype=np.float32)
        finite = image[valid_pixels & np.isfinite(image)]
        if not len(finite):
            raise ValueError(f"No valid pixels for RGB band {band}.")
        low, high = np.percentile(finite, [2, 98])
        rgb_channels.append(np.clip((image - low) / max(float(high - low), 1e-8), 0, 1))
    rgb = np.stack(rgb_channels, axis=-1)
    rgb[~valid_pixels] = 0
    written: list[Path] = []
    path = output_dir / "rgb_composite.png"
    plt.imsave(path, rgb)
    written.append(path)

    means = np.nanmean(np.where(valid_pixels[..., None], cube, np.nan), axis=(0, 1))
    path = output_dir / "spectral_bands.png"
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.plot(wavelengths, means)
    axis.set_xlabel("Wavelength (nm)")
    axis.set_ylabel("Mean input value")
    axis.set_title("Hyperion spectral signature")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    written.append(path)

    for array, title, filename, cmap in (
        (ground_truth, "Ground truth", "ground_truth_map.png", "tab10"),
        (prediction, "Predicted class", "predicted_class_map.png", "tab10"),
        (confidence, "Prediction confidence", "confidence_map.png", "viridis"),
    ):
        if array is None:
            continue
        if array.shape != cube.shape[:2]:
            raise ValueError(f"{title} shape does not match the scene.")
        path = output_dir / filename
        figure, axis = plt.subplots(figsize=(7, 6))
        image = axis.imshow(np.ma.masked_where(~valid_pixels, array), cmap=cmap)
        axis.set_title(title)
        axis.axis("off")
        figure.colorbar(image, ax=axis, fraction=0.046)
        figure.tight_layout()
        figure.savefig(path, dpi=150)
        plt.close(figure)
        written.append(path)
    return written
