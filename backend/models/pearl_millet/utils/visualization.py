import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_training_plots(history, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for key, title, filename, ylabel in (
        ("loss", "Training and validation loss", "loss_curve.png", "Loss"),
        ("accuracy", "Training and validation accuracy", "accuracy_curve.png", "Accuracy"),
    ):
        fig, axis = plt.subplots(figsize=(7, 4))
        axis.plot(history[f"train_{key}"], label="Train")
        axis.plot(history[f"validation_{key}"], label="Validation")
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
        axis.legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)


def save_evaluation_plots(metrics, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    names = list(metrics["per_class"])
    matrix = np.asarray(metrics["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names)
    axis.set(xlabel="Predicted class", ylabel="True class", title="Test confusion matrix")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            axis.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4))
    axis.bar(names, [metrics["per_class"][name]["f1_score"] for name in names])
    axis.set(ylim=(0, 1), ylabel="F1-score", title="Test per-class F1")
    fig.tight_layout()
    fig.savefig(output_dir / "per_class_performance.png", dpi=150)
    plt.close(fig)
