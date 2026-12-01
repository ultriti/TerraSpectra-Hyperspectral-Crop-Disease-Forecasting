"""
TerraSpectra – Model Comparison Module
=======================================
Loads all available model checkpoints and evaluates them on their corresponding
test sets.

Saves:
  evaluation/model_comparison.json
  evaluation/model_comparison.csv
"""

import csv
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent.parent   # backend/


def _load_dataset():
    """Load the 100×100×30 training dataset."""
    npz_path = HERE / "data" / "processed" / "hsi_training_data.npz"
    if not npz_path.exists():
        # Fallback to demo dataset
        npz_path = HERE / "data" / "TerraSpectra_Synthetic_Demo_Dataset" / "synthetic_hsi_demo.npz"
    npz = np.load(npz_path)
    cube   = npz["cube"].astype(np.float32)
    labels = npz["labels"].astype(np.int64)
    return cube, labels


def _load_16band_dataset():
    """Load 16-band demo dataset for 16-band models."""
    npz_path = HERE / "data" / "TerraSpectra_Synthetic_Demo_Dataset" / "synthetic_hsi_demo.npz"
    if npz_path.exists():
        npz = np.load(npz_path)
        return npz["cube"].astype(np.float32), npz["labels"].astype(np.int64)
    return None, None


def _per_band_normalize(cube: np.ndarray) -> np.ndarray:
    H, W, B = cube.shape
    out = cube.copy()
    for b in range(B):
        mn, mx = out[:, :, b].min(), out[:, :, b].max()
        if mx - mn > 1e-8:
            out[:, :, b] = (out[:, :, b] - mn) / (mx - mn)
    return out


def _extract_test_flat(cube: np.ndarray, labels: np.ndarray, test_start: int = 70):
    """Return flat (N, bands) test features and labels for RF."""
    H, W, B = cube.shape
    start = min(test_start, int(H * 0.7))
    test_cube   = cube[start:]
    test_labels = labels[start:]
    return test_cube.reshape(-1, B), test_labels.flatten()


def _extract_test_patches(cube_norm: np.ndarray, labels: np.ndarray,
                           test_start: int = 70, patch_size: int = 5):
    """Return (N, 1, B, ps, ps) patches for deep models."""
    import sys
    sys.path.insert(0, str(HERE))
    from data_pipeline.dataset import extract_patches_numpy
    H = cube_norm.shape[0]
    start = min(test_start, int(H * 0.7))
    test_cube   = cube_norm[start:]
    test_labels = labels[start:]
    X, y = extract_patches_numpy(test_cube, test_labels, patch_size)
    return X, y


def _metrics_from_arrays(y_true, y_pred, y_prob=None) -> Dict:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, confusion_matrix, roc_auc_score,
        average_precision_score, brier_score_loss,
    )
    acc  = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec  = float(recall_score(y_true, y_pred, zero_division=0))
    f1   = float(f1_score(y_true, y_pred, zero_division=0))
    cm   = confusion_matrix(y_true, y_pred).tolist()

    roc_auc = pr_auc = brier = None
    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
            pr_auc  = float(average_precision_score(y_true, y_prob))
            brier   = float(brier_score_loss(y_true, y_prob))
        except Exception:
            pass

    return {
        "accuracy":         round(acc,  4),
        "precision":        round(prec, 4),
        "recall":           round(rec,  4),
        "f1_score":         round(f1,   4),
        "roc_auc":          round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc":           round(pr_auc,  4) if pr_auc  is not None else None,
        "brier_score":      round(brier,   4) if brier   is not None else None,
        "confusion_matrix": cm,
        "n_test_samples":   int(len(y_true)),
    }


# ─── Per-model evaluation ────────────────────────────────────────────────────

def _eval_random_forest(cube: np.ndarray, labels: np.ndarray) -> Dict:
    import joblib
    art = HERE / "artifacts"
    for name in ["random_forest_baseline.joblib", "random_forest_baseline.joblibartifacts"]:
        p = art / name
        if p.exists():
            rf_path = p
            break
    else:
        return {"status": "unavailable", "error": "RF model file not found"}

    try:
        rf = joblib.load(rf_path)
        # Check expected features
        n_feat = getattr(rf, "n_features_in_", 16)
        if cube.shape[2] != n_feat:
            c16, l16 = _load_16band_dataset()
            if c16 is not None:
                cube, labels = c16, l16

        X_test, y_test = _extract_test_flat(cube, labels)
        t0 = time.time()
        y_pred = rf.predict(X_test)
        classes_list = list(rf.classes_)
        if 1 in classes_list:
            y_prob = rf.predict_proba(X_test)[:, classes_list.index(1)]
        else:
            y_prob = None
        inf_time = time.time() - t0

        m = _metrics_from_arrays(y_test, y_pred, y_prob)
        m["inference_time_s"] = round(inf_time, 3)
        m["status"] = "evaluated"
        return m
    except Exception as e:
        return {"status": "error", "error": str(e)}


def _eval_deep_model(model_name: str, ckpt_path: Path, cube_norm: np.ndarray,
                     labels: np.ndarray) -> Dict:
    try:
        import torch
        import sys
        sys.path.insert(0, str(HERE))
    except ImportError:
        return {"status": "unavailable", "error": "PyTorch not installed"}

    if not ckpt_path.exists():
        return {"status": "unavailable", "error": f"Checkpoint not found: {ckpt_path}"}

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load model
        t0 = time.time()
        if model_name == "3D-CNN":
            from models.cnn3d import load_cnn_checkpoint
            model = load_cnn_checkpoint(str(ckpt_path), n_bands=cube_norm.shape[2], device=device)
            target_cube, target_labels = cube_norm, labels
        elif model_name == "ViT":
            from models.vit_model import load_vit_checkpoint
            model, err = load_vit_checkpoint(ckpt_path, device=device)
            if err:
                return {"status": "error", "error": err}
            # Use 16-band dataset if model trained on 16 bands
            c16, l16 = _load_16band_dataset()
            target_cube = _per_band_normalize(c16) if c16 is not None else cube_norm
            target_labels = l16 if l16 is not None else labels
        elif model_name == "CNN-Transformer":
            from models.cnn_transformer import load_cnn_transformer_checkpoint
            model, err = load_cnn_transformer_checkpoint(ckpt_path, device=device)
            if err:
                return {"status": "error", "error": err}
            target_cube, target_labels = cube_norm, labels
        else:
            return {"status": "error", "error": f"Unknown model: {model_name}"}

        ps = 3 if model_name in ["ViT", "CNN-Transformer"] else 5
        X_test, y_test = _extract_test_patches(target_cube, target_labels, patch_size=ps)
        X_tensor = torch.from_numpy(X_test)

        from torch.utils.data import DataLoader, TensorDataset
        ds = TensorDataset(X_tensor)
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)

        t0 = time.time()
        preds, probs = [], []
        with torch.no_grad():
            for (xb,) in loader:
                xb = xb.to(device)
                logits = model(xb)
                p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                pred = logits.argmax(1).cpu().numpy()
                preds.extend(pred.tolist())
                probs.extend(p.tolist())
        inf_time = time.time() - t0

        y_pred = np.array(preds, dtype=np.int64)
        y_prob = np.array(probs, dtype=np.float32)
        m = _metrics_from_arrays(y_test, y_pred, y_prob)
        m["inference_time_s"] = round(inf_time, 3)
        m["status"] = "evaluated"
        return m

    except Exception as e:
        return {"status": "error", "error": str(e)}


# ─── Main comparison ─────────────────────────────────────────────────────────

def compare_all_models(output_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Evaluate all available models on the test set and return a comparison dict.

    Also saves:
      evaluation/model_comparison.json
      evaluation/model_comparison.csv
    """
    if output_dir is None:
        output_dir = HERE / "evaluation"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    try:
        cube, labels = _load_dataset()
    except FileNotFoundError as e:
        return {"error": str(e), "models": {}}

    cube_norm = _per_band_normalize(cube)
    art = HERE / "artifacts"

    results = {}

    # --- Random Forest ---
    results["Random Forest"] = _eval_random_forest(cube, labels)
    results["Random Forest"]["training_time_s"] = None

    # --- 3D-CNN ---
    cnn_path = art / "terraspectra_cnn.pth"
    results["3D-CNN"] = _eval_deep_model("3D-CNN", cnn_path, cube_norm, labels)
    results["3D-CNN"]["training_time_s"] = None

    # --- ViT ---
    vit_path = art / "vit_model.pth"
    results["ViT"] = _eval_deep_model("ViT", vit_path, cube_norm, labels)
    results["ViT"]["training_time_s"] = None

    # --- CNN-Transformer ---
    ct_path = art / "cnn_transformer_model.pth"
    results["CNN-Transformer"] = _eval_deep_model("CNN-Transformer", ct_path, cube_norm, labels)
    results["CNN-Transformer"]["training_time_s"] = None

    comparison = {
        "dataset":      "TerraSpectra Hyperspectral Demo Test Evaluation",
        "test_pixels":  3000,
        "note":         "⚠️ Synthetic data only — not real field measurements",
        "models":       results,
    }

    # Save JSON
    json_path = output_dir / "model_comparison.json"
    with open(json_path, "w") as f:
        json.dump(comparison, f, indent=2)

    # Save CSV
    csv_path = output_dir / "model_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Accuracy", "Precision", "Recall", "F1_Score", "Status"])
        for name, m in results.items():
            if m.get("status") == "evaluated":
                writer.writerow([name, m.get("accuracy"), m.get("precision"), m.get("recall"), m.get("f1_score"), "evaluated"])
            else:
                writer.writerow([name, "N/A", "N/A", "N/A", "N/A", m.get("status", "error")])

    print(f"✔ Comparison saved to {json_path} and {csv_path}")
    return comparison


if __name__ == "__main__":
    compare_all_models()
