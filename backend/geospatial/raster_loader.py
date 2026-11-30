"""
TerraSpectra – Rasterio-based Geospatial Raster Loader
=======================================================
Provides reusable functions for loading, validating, and
preprocessing GeoTIFF raster data.

Gracefully handles missing rasterio installation.
"""

from pathlib import Path
from typing import Optional, Tuple, List
import numpy as np

try:
    import rasterio
    from rasterio.enums import Resampling
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False


def _require_rasterio():
    if not RASTERIO_AVAILABLE:
        raise ImportError(
            "rasterio is not installed. Install it with: pip install rasterio\n"
            "On Windows, the easiest way is: conda install -c conda-forge rasterio"
        )


def load_raster(path: str) -> dict:
    """
    Load a GeoTIFF raster file and return data + metadata.

    Returns
    -------
    dict with keys:
        data        : np.ndarray  shape (bands, H, W) or (H, W) for single-band
        metadata    : dict        (see get_raster_metadata)
        profile     : dict        raw rasterio profile
    """
    _require_rasterio()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raster file not found: {path}")

    with rasterio.open(path) as src:
        data = src.read()          # shape: (bands, H, W)
        profile = dict(src.profile)
        meta = _extract_metadata(src)

    # Squeeze single-band to (H, W)
    if data.shape[0] == 1:
        data = data[0]

    return {"data": data, "metadata": meta, "profile": profile}


def get_raster_metadata(path: str) -> dict:
    """
    Extract metadata from a raster file without loading pixel data.
    """
    _require_rasterio()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raster file not found: {path}")

    with rasterio.open(path) as src:
        return _extract_metadata(src)


def _extract_metadata(src) -> dict:
    """Internal: build metadata dict from an open rasterio dataset."""
    bounds = src.bounds
    res = src.res
    return {
        "width":      src.width,
        "height":     src.height,
        "bands":      src.count,
        "shape":      (src.count, src.height, src.width),
        "dtype":      str(src.dtypes[0]),
        "crs":        str(src.crs) if src.crs else None,
        "transform":  list(src.transform),
        "bounds":     {"left": bounds.left, "bottom": bounds.bottom,
                       "right": bounds.right, "top": bounds.top},
        "resolution": {"x": res[0], "y": res[1]},
        "nodata":     src.nodata,
        "driver":     src.driver,
    }


def extract_bands(path: str, band_indices: Optional[List[int]] = None) -> np.ndarray:
    """
    Extract specific spectral bands from a raster.

    Parameters
    ----------
    path         : path to raster file
    band_indices : 1-based band indices to extract. None → all bands.

    Returns
    -------
    np.ndarray  shape (n_bands, H, W)
    """
    _require_rasterio()
    path = Path(path)
    with rasterio.open(path) as src:
        if band_indices is None:
            return src.read()
        return src.read(band_indices)


def validate_raster(path: str) -> Tuple[bool, str]:
    """
    Validate a raster file.

    Returns
    -------
    (True, "OK") on success, (False, error_message) on failure.
    """
    if not RASTERIO_AVAILABLE:
        return False, "rasterio not installed"

    path = Path(path)
    if not path.exists():
        return False, f"File not found: {path}"

    try:
        with rasterio.open(path) as src:
            if src.count == 0:
                return False, "Raster has 0 bands"
            if src.width == 0 or src.height == 0:
                return False, f"Invalid raster dimensions: {src.width}×{src.height}"

            # Try reading a small tile to confirm data is accessible
            window = rasterio.windows.Window(0, 0,
                                             min(10, src.width),
                                             min(10, src.height))
            data = src.read(1, window=window)
            if data is None:
                return False, "Could not read raster data"

            # Check for all-NaN or all-zero (suspicious)
            if np.all(np.isnan(data.astype(float))):
                return False, "Raster band 1 is entirely NaN"

        return True, "OK"
    except Exception as e:
        return False, str(e)


def normalize_raster(array: np.ndarray, method: str = "minmax") -> np.ndarray:
    """
    Normalize a raster array.

    Parameters
    ----------
    array  : np.ndarray  (bands, H, W) or (H, W)
    method : 'minmax' | 'zscore' | 'percentile'
    """
    array = array.astype(np.float32)

    if method == "minmax":
        mn, mx = array.min(), array.max()
        if mx - mn < 1e-8:
            return np.zeros_like(array)
        return (array - mn) / (mx - mn)

    elif method == "zscore":
        mean, std = array.mean(), array.std()
        if std < 1e-8:
            return np.zeros_like(array)
        return (array - mean) / std

    elif method == "percentile":
        p2, p98 = np.percentile(array, [2, 98])
        if p98 - p2 < 1e-8:
            return np.zeros_like(array)
        return np.clip((array - p2) / (p98 - p2), 0, 1)

    else:
        raise ValueError(f"Unknown normalization method: {method}")


# ---------------------------------------------------------------------------
# Convenience: load a GeoTIFF as a hyperspectral cube (H, W, bands)
# ---------------------------------------------------------------------------
def geotiff_to_hsi_cube(path: str) -> Tuple[np.ndarray, dict]:
    """
    Load a multiband GeoTIFF and convert to HSI cube format (H, W, bands).

    Returns
    -------
    cube     : np.ndarray  (H, W, bands)  float32
    metadata : dict
    """
    result = load_raster(path)
    data = result["data"].astype(np.float32)

    # Rasterio returns (bands, H, W) → transpose to (H, W, bands)
    if data.ndim == 3:
        cube = np.transpose(data, (1, 2, 0))
    elif data.ndim == 2:
        cube = data[:, :, np.newaxis]
    else:
        raise ValueError(f"Unexpected raster shape: {data.shape}")

    return cube, result["metadata"]


if __name__ == "__main__":
    print("rasterio available:", RASTERIO_AVAILABLE)
    print("raster_loader.py ready")
