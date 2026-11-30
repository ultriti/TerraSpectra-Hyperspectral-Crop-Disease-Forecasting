"""
TerraSpectra – PyTorch Hyperspectral Patch Dataset
===================================================
Extracts spatial patches from a hyperspectral cube for deep learning.
"""

from typing import Optional, Tuple
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def _require_torch():
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required: pip install torch")


def extract_patches_numpy(
    cube: np.ndarray,
    labels: Optional[np.ndarray] = None,
    patch_size: int = 5,
    indices: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Extract spatial patches from a hyperspectral cube using sliding window.

    Parameters
    ----------
    cube       : (H, W, bands)
    labels     : (H, W)  or None
    patch_size : spatial patch size (odd number recommended)
    indices    : flat pixel indices to extract; None → all pixels

    Returns
    -------
    X : (N, 1, bands, patch_size, patch_size)  float32
    y : (N,)  int64  or None
    """
    H, W, B = cube.shape
    pad = patch_size // 2

    padded = np.pad(cube, ((pad, pad), (pad, pad), (0, 0)), mode="constant")

    # sliding_window_view gives (H, W, patch_size, patch_size, B)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (patch_size, patch_size, B)
    )  # (H, W, ps, ps, B)

    # → (H*W, B, ps, ps)
    X_all = windows.reshape(H * W, patch_size, patch_size, B).transpose(0, 3, 1, 2)
    X_all = np.ascontiguousarray(X_all[:, np.newaxis], dtype=np.float32)

    if indices is not None:
        X = X_all[indices]
        y = labels.flatten().astype(np.int64)[indices] if labels is not None else None
    else:
        X = X_all
        y = labels.flatten().astype(np.int64) if labels is not None else None

    return X, y


if TORCH_AVAILABLE:
    class HyperspectralPatchDataset(Dataset):
        """
        PyTorch Dataset for hyperspectral spatial patches.

        Each item: (patch_tensor, label)
            patch_tensor : (1, bands, patch_size, patch_size)  float32
            label        : int64

        Parameters
        ----------
        cube       : (H, W, bands)  float32
        labels     : (H, W)         int64
        patch_size : spatial patch size (5 by default)
        indices    : optional flat indices to restrict the dataset
        normalize  : apply per-band min-max normalization before patch extraction
        """

        def __init__(
            self,
            cube: np.ndarray,
            labels: np.ndarray,
            patch_size: int = 5,
            indices: Optional[np.ndarray] = None,
            normalize: bool = True,
        ):
            self.patch_size = patch_size
            H, W, B = cube.shape

            # Normalize
            if normalize:
                cube_proc = cube.copy().astype(np.float32)
                for b in range(B):
                    mn, mx = cube_proc[:, :, b].min(), cube_proc[:, :, b].max()
                    if mx - mn > 1e-8:
                        cube_proc[:, :, b] = (cube_proc[:, :, b] - mn) / (mx - mn)
            else:
                cube_proc = cube.astype(np.float32)

            # Extract all patches
            X_all, y_all = extract_patches_numpy(cube_proc, labels, patch_size)

            if indices is not None:
                self.X = X_all[indices]
                self.y = y_all[indices] if y_all is not None else None
            else:
                self.X = X_all
                self.y = y_all

        def __len__(self) -> int:
            return len(self.X)

        def __getitem__(self, idx: int):
            x = torch.from_numpy(self.X[idx])
            if self.y is not None:
                y = torch.tensor(self.y[idx], dtype=torch.long)
                return x, y
            return x

else:
    # Stub so imports don't fail
    class HyperspectralPatchDataset:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for HyperspectralPatchDataset")


if __name__ == "__main__":
    cube = np.random.rand(100, 100, 30).astype(np.float32)
    labels = np.zeros((100, 100), dtype=np.int64)
    labels[60:, 60:] = 1

    if TORCH_AVAILABLE:
        ds = HyperspectralPatchDataset(cube, labels, patch_size=5)
        print(f"Dataset size: {len(ds)}")
        x, y = ds[0]
        print(f"  x shape: {x.shape}  y: {y.item()}")
        print("HyperspectralPatchDataset OK")
    else:
        X, y = extract_patches_numpy(cube, labels)
        print(f"Patches shape: {X.shape}")
        print("extract_patches_numpy OK (torch not available)")
