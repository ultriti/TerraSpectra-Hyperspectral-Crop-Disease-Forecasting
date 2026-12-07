"""
TerraSpectra – Spatial Train/Test Splitter
==========================================
Preserves spatial separation to prevent data leakage.
"""

import json
from pathlib import Path
from typing import Tuple, Optional
import numpy as np


def spatial_split(
    cube: np.ndarray,
    labels: np.ndarray,
    test_rows_start: int = 70,
    buffer: int = 2,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Split a hyperspectral cube spatially into train/test sets.

    Strategy: rows [0, test_rows_start - buffer) → train
              rows [test_rows_start, H)            → test
              rows in between                      → buffer (excluded)

    Parameters
    ----------
    cube            : (H, W, bands)
    labels          : (H, W)
    test_rows_start : first row of the test region (default 70 for 100-row cube)
    buffer          : number of rows to exclude between train and test

    Returns
    -------
    train_indices : flat pixel indices into the (H*W) label array
    test_indices  : flat pixel indices
    metadata      : dict describing the split
    """
    H, W, B = cube.shape

    # Row masks
    all_rows = np.arange(H)
    test_rows = all_rows[test_rows_start:]
    buffer_rows = all_rows[max(0, test_rows_start - buffer): test_rows_start]
    train_rows = all_rows[: max(0, test_rows_start - buffer)]

    # Flat indices for each region
    def rows_to_indices(rows):
        idx = []
        for r in rows:
            for c in range(W):
                idx.append(r * W + c)
        return np.array(idx, dtype=np.int64)

    train_indices = rows_to_indices(train_rows)
    test_indices  = rows_to_indices(test_rows)

    # Label distribution
    y_all = labels.flatten()
    meta = {
        "H": H, "W": W, "bands": B,
        "test_rows_start":   int(test_rows_start),
        "buffer_rows":       int(buffer),
        "train_row_range":   [0, int(train_rows[-1]) if len(train_rows) else 0],
        "test_row_range":    [int(test_rows_start), H - 1],
        "n_train_pixels":    int(len(train_indices)),
        "n_test_pixels":     int(len(test_indices)),
        "train_healthy":     int(np.sum(y_all[train_indices] == 0)),
        "train_stressed":    int(np.sum(y_all[train_indices] == 1)),
        "test_healthy":      int(np.sum(y_all[test_indices] == 0)),
        "test_stressed":     int(np.sum(y_all[test_indices] == 1)),
    }

    return train_indices, test_indices, meta


def verify_no_leakage(
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    H: int,
    W: int,
    patch_size: int = 5,
) -> bool:
    """
    Verify that no training patch neighbourhood overlaps the test region.

    Returns True if safe (no leakage), False if overlap detected.
    """
    pad = patch_size // 2

    test_rows = set(int(idx // W) for idx in test_indices)
    test_row_min = min(test_rows)

    # A training pixel at row r has a patch covering rows [r-pad, r+pad]
    # Leakage occurs if r + pad >= test_row_min
    for idx in train_indices:
        r = int(idx) // W
        if r + pad >= test_row_min:
            return False   # overlap

    return True


def save_split(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    metadata: dict,
    output_dir: str,
) -> None:
    """Save split indices and metadata to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "train_indices.npy", train_idx)
    np.save(out / "test_indices.npy",  test_idx)

    with open(out / "split_info.json", "w") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    cube   = np.random.rand(100, 100, 30).astype(np.float32)
    labels = np.zeros((100, 100), dtype=np.int64)
    labels[60:, 60:] = 1

    train_idx, test_idx, meta = spatial_split(cube, labels, test_rows_start=70, buffer=2)
    print("Train pixels:", meta["n_train_pixels"])
    print("Test  pixels:", meta["n_test_pixels"])

    safe = verify_no_leakage(train_idx, test_idx, 100, 100, patch_size=5)
    print("No data leakage:", safe)
