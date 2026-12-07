from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..training.evaluate import CLASS_NAMES


def save_confusion_matrix(matrix, path: str | Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(np.asarray(matrix), cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(xticks=range(3), yticks=range(3), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    for row in range(3):
        for column in range(3):
            axis.text(column, row, str(matrix[row][column]), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_per_class_f1(report: dict, path: str | Path) -> None:
    scores = [report[name]["f1-score"] for name in CLASS_NAMES]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.bar(CLASS_NAMES, scores, color="#4c78a8")
    axis.set_ylim(0, 1)
    axis.set_ylabel("F1 score")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_learning_curves(history: dict[str, list[float]], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric, filename, ylabel in (
        ("loss", "loss_curve.png", "Loss"),
        ("accuracy", "accuracy_curve.png", "Accuracy"),
    ):
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(history.get(f"train_{metric}", []), label="Train")
        axis.plot(history.get(f"validation_{metric}", []), label="Validation")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=160)
        plt.close(figure)
