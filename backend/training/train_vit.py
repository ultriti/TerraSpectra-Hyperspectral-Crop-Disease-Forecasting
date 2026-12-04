"""
TerraSpectra – Vision Transformer Training Script
=================================================
Trains the HyperspectralViT model on crop-health patches.
Uses spatial train/test splitting to prevent spatial data leakage.

Usage:
    python backend/training/train_vit.py
"""

import json
import time
from pathlib import Path
import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

HERE = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(HERE))

from models.vit_model import HyperspectralViT
from data_pipeline.dataset import extract_patches_numpy
from data_pipeline.splitter import spatial_split


def train_vit(
    npz_path: str = None,
    output_dir: str = None,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    patch_size: int = 3,
):
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for training ViT.")

    if npz_path is None:
        npz_path = HERE / "data" / "TerraSpectra_Synthetic_Demo_Dataset" / "synthetic_hsi_demo.npz"
        if not npz_path.exists():
            npz_path = HERE / "data" / "processed" / "hsi_training_data.npz"

    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Dataset not found at {npz_path}")

    if output_dir is None:
        output_dir = HERE / "artifacts"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_dir = HERE / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading HSI dataset from: {npz_path}")
    data = np.load(npz_path)
    cube = data["cube"].astype(np.float32)
    labels = data["labels"].astype(np.int64)

    H, W, B = cube.shape
    print(f"Cube shape: {cube.shape}, Bands: {B}")

    # Spatial split: train on top, test on bottom
    train_idx, test_idx, _ = spatial_split(cube, labels, test_rows_start=int(H * 0.7), buffer=2)

    # Extract patches
    X_all, y_all = extract_patches_numpy(cube, labels, patch_size=patch_size)

    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_test, y_test = X_all[test_idx], y_all[test_idx]

    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")

    model = HyperspectralViT(
        in_features=B,
        embed_dim=64,
        num_tokens=patch_size * patch_size,
        num_layers=2,
        num_heads=4,
        dim_feedforward=128,
        num_classes=2,
        dropout=0.1,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long())
    test_ds = TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).long())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    history = {"train_loss": [], "train_acc": [], "val_acc": []}

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(yb)
            preds = logits.argmax(1)
            correct += (preds == yb).sum().item()
            total += len(yb)

        train_acc = correct / max(total, 1)
        epoch_loss = total_loss / max(total, 1)

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb).argmax(1)
                val_correct += (preds == yb).sum().item()
                val_total += len(yb)

        val_acc = val_correct / max(val_total, 1)

        history["train_loss"].append(round(epoch_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(round(val_acc, 4))

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:02d}/{epochs:02d} - Loss: {epoch_loss:.4f} - Train Acc: {train_acc:.4f} - Val Acc: {val_acc:.4f}")

    total_time = time.time() - t0
    print(f"Training completed in {total_time:.2f}s")

    # Save model checkpoint
    model_save_path = output_dir / "vit_model.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"✔ ViT model saved to {model_save_path}")

    # Save training history
    history_path = eval_dir / "vit_training_history.json"
    with open(history_path, "w") as f:
        json.dump({
            "model": "HyperspectralViT",
            "epochs": epochs,
            "training_time_s": round(total_time, 2),
            "final_train_acc": history["train_acc"][-1],
            "final_val_acc": history["val_acc"][-1],
            "history": history,
        }, f, indent=2)

    return model_save_path


if __name__ == "__main__":
    train_vit(epochs=5)
