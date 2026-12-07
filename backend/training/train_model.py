"""
TerraSpectra – Unified Model Training Orchestrator
===================================================
Provides reproducible training functions for all four model architectures:
1. Random Forest (baseline)
2. 3D-CNN (spatial-spectral)
3. Vision Transformer (ViT)
4. CNN-Transformer (Hybrid)

Ensures consistent spatial splitting and saves checkpoints to backend/artifacts/.
"""

import json
import time
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import joblib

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

from data_pipeline.dataset import extract_patches_numpy
from data_pipeline.splitter import spatial_split


def _load_data(npz_path: Optional[str] = None):
    if npz_path is None:
        npz_path = HERE / "data" / "processed" / "hsi_training_data.npz"
        if not npz_path.exists():
            npz_path = HERE / "data" / "TerraSpectra_Synthetic_Demo_Dataset" / "synthetic_hsi_demo.npz"

    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Dataset not found at {npz_path}")

    data = np.load(npz_path)
    cube = data["cube"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    return cube, labels


def train_random_forest(
    npz_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    n_estimators: int = 100,
) -> Dict[str, Any]:
    """Train Random Forest classifier on pixel spectra."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score

    cube, labels = _load_data(npz_path)
    H, W, B = cube.shape

    train_idx, test_idx, _ = spatial_split(cube, labels, test_rows_start=int(H * 0.7), buffer=2)

    X_flat = cube.reshape(-1, B)
    y_flat = labels.flatten()
    X_train = X_flat[train_idx]
    y_train = y_flat[train_idx]
    X_test  = X_flat[test_idx]
    y_test  = y_flat[test_idx]

    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    preds = clf.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, zero_division=0))

    out = Path(output_dir) if output_dir else HERE / "artifacts"
    out.mkdir(parents=True, exist_ok=True)
    save_path = out / "random_forest_baseline.joblib"
    joblib.dump(clf, save_path)

    return {
        "model": "Random Forest",
        "accuracy": round(acc, 4),
        "f1_score": round(f1, 4),
        "training_time_s": round(train_time, 2),
        "save_path": str(save_path),
    }


def train_cnn3d(
    npz_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    patch_size: int = 5,
) -> Dict[str, Any]:
    """Train 3D-CNN on spatial-spectral patches."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch required for 3D-CNN training.")

    from models.cnn3d import CropHealth3DCNN

    cube, labels = _load_data(npz_path)
    H, W, B = cube.shape

    train_idx, test_idx, _ = spatial_split(cube, labels, test_rows_start=int(H * 0.7), buffer=2)

    X_all, y_all = extract_patches_numpy(cube, labels, patch_size=patch_size)
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_test, y_test = X_all[test_idx], y_all[test_idx]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CropHealth3DCNN(n_bands=B, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long())
    test_ds = TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).long())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    train_time = time.time() - t0

    # Evaluate
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(1)
            correct += (preds == yb).sum().item()
            total += len(yb)

    acc = correct / max(total, 1)

    out = Path(output_dir) if output_dir else HERE / "artifacts"
    out.mkdir(parents=True, exist_ok=True)
    save_path = out / "terraspectra_cnn.pth"
    torch.save(model.state_dict(), save_path)

    return {
        "model": "3D-CNN",
        "accuracy": round(acc, 4),
        "training_time_s": round(train_time, 2),
        "save_path": str(save_path),
    }


def train_cnn_transformer(
    npz_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    patch_size: int = 3,
) -> Dict[str, Any]:
    """Train CNN-Transformer hybrid on patches."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch required for CNN-Transformer training.")

    from models.cnn_transformer import CNNTransformerHSI

    cube, labels = _load_data(npz_path)
    H, W, B = cube.shape

    train_idx, test_idx, _ = spatial_split(cube, labels, test_rows_start=int(H * 0.7), buffer=2)

    X_all, y_all = extract_patches_numpy(cube, labels, patch_size=patch_size)
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_test, y_test = X_all[test_idx], y_all[test_idx]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CNNTransformerHSI(
        num_tokens=patch_size * patch_size,
        embed_dim=64,
        num_layers=2,
        num_heads=4,
        dim_feedforward=128,
        num_classes=2,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long())
    test_ds = TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).long())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    train_time = time.time() - t0

    # Evaluate
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(1)
            correct += (preds == yb).sum().item()
            total += len(yb)

    acc = correct / max(total, 1)

    out = Path(output_dir) if output_dir else HERE / "artifacts"
    out.mkdir(parents=True, exist_ok=True)
    save_path = out / "cnn_transformer_model.pth"
    torch.save(model.state_dict(), save_path)

    return {
        "model": "CNN-Transformer",
        "accuracy": round(acc, 4),
        "training_time_s": round(train_time, 2),
        "save_path": str(save_path),
    }
