"""
geospatial/gdal_processor.py
=============================
GDAL-based raster processing with graceful fallback when GDAL is not installed.

Standalone usage:
    python backend/geospatial/gdal_processor.py <src_path>
"""

from pathlib import Path
from typing import Dict, Any, Optional

try:
    from osgeo import gdal, osr
    gdal.UseExceptions()
    GDAL_AVAILABLE = True
except ImportError:
    GDAL_AVAILABLE = False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def open_raster(path: str) -> Dict[str, Any]:
    """
    Open a raster with GDAL and return an info dict.

    Returns:
        {
            "driver": str,
            "width": int,
            "height": int,
            "bands": int,
            "projection": str,
            "geotransform": list[float],
            "metadata": dict,
        }
    Raises:
        ImportError if GDAL is not available.
        FileNotFoundError if file does not exist.
        RuntimeError if GDAL cannot open the file.
    """
    _require_gdal()
    path = Path(path)
    _check_exists(path)

    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"GDAL could not open: {path}")

    try:
        info = {
            "driver": ds.GetDriver().ShortName if ds.GetDriver() else "unknown",
            "width": ds.RasterXSize,
            "height": ds.RasterYSize,
            "bands": ds.RasterCount,
            "projection": ds.GetProjection(),
            "geotransform": list(ds.GetGeoTransform()),
            "metadata": dict(ds.GetMetadata() or {}),
        }
    finally:
        ds = None  # close dataset

    return info


def reproject_raster(src_path: str, dst_path: str, target_crs: str) -> bool:
    """
    Reproject a raster to a new CRS.

    Args:
        src_path: Input raster path.
        dst_path:  Output raster path (GeoTIFF).
        target_crs: EPSG string like "EPSG:4326" or WKT.

    Returns:
        True on success, False on failure.
    """
    if not GDAL_AVAILABLE:
        print("GDAL not available; cannot reproject raster.")
        return False

    try:
        src_ds = gdal.Open(str(src_path), gdal.GA_ReadOnly)
        if src_ds is None:
            print(f"Cannot open source: {src_path}")
            return False

        warp_opts = gdal.WarpOptions(
            dstSRS=target_crs,
            resampleAlg=gdal.GRA_Bilinear,
            format="GTiff",
        )
        out_ds = gdal.Warp(str(dst_path), src_ds, options=warp_opts)
        src_ds = None
        out_ds = None
        return True
    except Exception as exc:
        print(f"Reproject failed: {exc}")
        return False


def convert_to_geotiff(src_path: str, dst_path: str) -> bool:
    """
    Convert any GDAL-supported raster format to GeoTIFF.

    Returns:
        True on success, False on failure.
    """
    if not GDAL_AVAILABLE:
        print("GDAL not available; cannot convert to GeoTIFF.")
        return False

    try:
        src_ds = gdal.Open(str(src_path), gdal.GA_ReadOnly)
        if src_ds is None:
            print(f"Cannot open source: {src_path}")
            return False

        driver = gdal.GetDriverByName("GTiff")
        out_ds = driver.CreateCopy(str(dst_path), src_ds, strict=0)
        src_ds = None
        out_ds = None
        return True
    except Exception as exc:
        print(f"Conversion failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_gdal() -> None:
    if not GDAL_AVAILABLE:
        raise ImportError(
            "GDAL (osgeo) is required. Install it via conda: "
            "conda install -c conda-forge gdal"
        )


def _check_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    if not GDAL_AVAILABLE:
        print("GDAL is not installed. Install via: conda install -c conda-forge gdal")
        sys.exit(0)

    if len(sys.argv) < 2:
        print("Usage: python gdal_processor.py <path_to_raster>")
        sys.exit(1)

    info = open_raster(sys.argv[1])
    print("Raster info:")
    for k, v in info.items():
        print(f"  {k}: {v}")
