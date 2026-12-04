"""
TerraSpectra – Hyperspectral Preprocessor
==========================================
Reusable preprocessing functions for HSI cubes.
Supports NPZ, numpy arrays, and (via raster_loader) GeoTIFF files.
"""

from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import numpy as np

try:
    from geospatial.raster_loader import geotiff_to_hsi_cube
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False


# ─── Loading ─────────────────────────────────────────────────────────────────

def load_npz(path: str) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Load an NPZ hyperspectral dataset.

    Returns
    -------
    cube        : (H, W, bands)  float32
    labels      : (H, W)        int   or None
    wavelengths : (bands,)       float or None
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"NPZ file not found: {path}")

    npz = np.load(path)

    if "cube" not in npz:
        raise ValueError(f"NPZ missing 'cube' key. Found: {list(npz.keys())}")

    cube = npz["cube"].astype(np.float32)

    labels = None
    if "labels" in npz:
        labels = npz["labels"].astype(np.int64)

    wavelengths = None
    if "wavelengths_nm" in npz:
        wavelengths = npz["wavelengths_nm"].astype(np.float32)
    elif "wavelengths" in npz:
        wavelengths = npz["wavelengths"].astype(np.float32)

    return cube, labels, wavelengths


# ─── Validation ──────────────────────────────────────────────────────────────

def validate_cube(
    cube: np.ndarray,
    labels: Optional[np.ndarray] = None,
    wavelengths: Optional[np.ndarray] = None,
) -> Tuple[bool, List[str]]:
    """
    Validate a hyperspectral cube and its associated arrays.

    Returns
    -------
    (is_valid, list_of_issues)
    """
    issues = []

    # --- Cube checks ---
    if cube.ndim != 3:
        issues.append(f"Cube must be 3-D (H, W, bands), got shape {cube.shape}")
        return False, issues

    H, W, B = cube.shape
    if H < 1 or W < 1 or B < 1:
        issues.append(f"Degenerate cube dimensions: {H}×{W}×{B}")

    if np.isnan(cube).any():
        nan_count = int(np.isnan(cube).sum())
        issues.append(f"Cube contains {nan_count} NaN values")

    if np.isinf(cube).any():
        issues.append("Cube contains infinite values")

    if cube.max() - cube.min() < 1e-8:
        issues.append("Cube is constant (all pixels identical) – possible data error")

    # --- Labels checks ---
    if labels is not None:
        if labels.shape != (H, W):
            issues.append(
                f"Labels shape {labels.shape} does not match cube spatial dims ({H}, {W})"
            )
        unique = np.unique(labels)
        if len(unique) < 2:
            issues.append(f"Labels contain only one class: {unique.tolist()}")
        if np.isnan(labels.astype(float)).any():
            issues.append("Labels contain NaN values")

    # --- Wavelengths checks ---
    if wavelengths is not None:
        if len(wavelengths) != B:
            issues.append(
                f"Wavelengths length {len(wavelengths)} does not match band count {B}"
            )
        if not np.all(np.diff(wavelengths) > 0):
            issues.append("Wavelengths are not strictly monotonically increasing")

    is_valid = len(issues) == 0
    return is_valid, issues


# ─── Preprocessing ───────────────────────────────────────────────────────────

def handle_nodata(
    cube: np.ndarray,
    nodata_val: Optional[float] = None,
    fill_value: float = 0.0,
) -> np.ndarray:
    """
    Replace NoData / NaN pixels with fill_value.
    If nodata_val is provided, pixels matching it are also replaced.
    """
    cube = cube.copy()

    # Replace explicit nodata
    if nodata_val is not None:
        cube[cube == nodata_val] = fill_value

    # Replace NaN / Inf
    cube = np.nan_to_num(cube, nan=fill_value, posinf=fill_value, neginf=fill_value)
    return cube


def normalize_cube(cube: np.ndarray, method: str = "minmax") -> np.ndarray:
    """
    Normalize a hyperspectral cube.

    Parameters
    ----------
    cube   : (H, W, bands) float32
    method : 'minmax'    – per-band [0, 1]
             'global'    – single global [0, 1]
             'zscore'    – per-band z-score
             'percentile'– per-band 2nd–98th percentile clipping

    Returns
    -------
    Normalized cube, same shape as input.
    """
    H, W, B = cube.shape
    out = cube.copy().astype(np.float32)

    if method == "minmax":
        for b in range(B):
            mn, mx = out[:, :, b].min(), out[:, :, b].max()
            if mx - mn > 1e-8:
                out[:, :, b] = (out[:, :, b] - mn) / (mx - mn)
            else:
                out[:, :, b] = 0.0

    elif method == "global":
        mn, mx = out.min(), out.max()
        if mx - mn > 1e-8:
            out = (out - mn) / (mx - mn)

    elif method == "zscore":
        flat = out.reshape(-1, B)
        mean = flat.mean(axis=0)
        std  = flat.std(axis=0)
        std[std < 1e-8] = 1.0
        out = ((out - mean) / std)

    elif method == "percentile":
        for b in range(B):
            band = out[:, :, b]
            p2, p98 = np.percentile(band, [2, 98])
            if p98 - p2 > 1e-8:
                out[:, :, b] = np.clip((band - p2) / (p98 - p2), 0, 1)
            else:
                out[:, :, b] = 0.0

    else:
        raise ValueError(f"Unknown normalization method: {method}")

    return out


def standardize_cube(cube: np.ndarray) -> Tuple[np.ndarray, dict]:
    """
    Z-score standardization (per-band). Returns (standardized_cube, scaler_params).
    Scaler params can be saved and reused for inference.
    """
    H, W, B = cube.shape
    flat = cube.reshape(-1, B).astype(np.float64)
    mean = flat.mean(axis=0)
    std  = flat.std(axis=0)
    std[std < 1e-8] = 1.0
    flat_std = (flat - mean) / std
    return flat_std.reshape(H, W, B).astype(np.float32), {"mean": mean.tolist(), "std": std.tolist()}


# ─── Full pipeline ────────────────────────────────────────────────────────────

def preprocess_pipeline(npz_path: str, normalize: str = "minmax") -> Dict[str, Any]:
    """
    One-stop preprocessing for a .npz hyperspectral dataset.

    Returns a dict with:
        cube, labels, wavelengths,
        cube_normalized, stats, issues, is_valid
    """
    cube, labels, wavelengths = load_npz(npz_path)

    # Validate raw
    is_valid, issues = validate_cube(cube, labels, wavelengths)

    # Handle nodata
    cube = handle_nodata(cube)

    # Normalize
    cube_norm = normalize_cube(cube, method=normalize)

    H, W, B = cube.shape
    flat = cube.reshape(-1, B)

    stats = {
        "shape":       [H, W, B],
        "total_pixels": H * W,
        "bands":        B,
        "wavelength_min": float(wavelengths.min()) if wavelengths is not None else None,
        "wavelength_max": float(wavelengths.max()) if wavelengths is not None else None,
        "data_min":    float(cube.min()),
        "data_max":    float(cube.max()),
        "data_mean":   float(cube.mean()),
        "data_std":    float(cube.std()),
        "nan_count":   int(np.isnan(cube).sum()),
        "normalization": normalize,
    }

    if labels is not None:
        stats["label_distribution"] = {
            "healthy":  int(np.sum(labels == 0)),
            "stressed": int(np.sum(labels == 1)),
        }
        stats["class_balance"] = round(
            float(np.sum(labels == 0)) / max(1, labels.size), 4
        )

    return {
        "cube":            cube,
        "cube_normalized": cube_norm,
        "labels":          labels,
        "wavelengths":     wavelengths,
        "stats":           stats,
        "is_valid":        is_valid,
        "issues":          issues,
    }


if __name__ == "__main__":
    import sys
    HERE = Path(__file__).resolve().parent.parent
    demo_path = HERE / "data" / "TerraSpectra_Synthetic_Demo_Dataset" / "synthetic_hsi_demo.npz"
    result = preprocess_pipeline(str(demo_path))
    print("Dataset valid:", result["is_valid"])
    print("Stats:", result["stats"])
    if result["issues"]:
        print("Issues:", result["issues"])
