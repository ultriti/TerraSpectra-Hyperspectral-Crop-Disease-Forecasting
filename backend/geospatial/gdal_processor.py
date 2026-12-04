"""
TerraSpectra – GDAL Geospatial Processor Module
================================================
Provides GDAL-based operations for raster datasets:
- Open raster datasets and inspect metadata
- Check CRS, geotransform, bounds, resolution
- Reproject rasters to target CRS
- Convert raster formats to GeoTIFF
- Handle NoData masking and multi-band extraction

Gracefully falls back with informative errors if GDAL/osgeo is not installed.
"""

from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List
import numpy as np

try:
    from osgeo import gdal, osr
    GDAL_AVAILABLE = True
    gdal.UseExceptions()
except ImportError:
    GDAL_AVAILABLE = False


def is_gdal_available() -> bool:
    """Return True if GDAL (osgeo.gdal) is installed and available."""
    return GDAL_AVAILABLE


def _require_gdal():
    if not GDAL_AVAILABLE:
        raise ImportError(
            "GDAL Python bindings are not installed. "
            "Install via conda: `conda install -c conda-forge gdal` "
            "or use pre-built wheels for Windows."
        )


def inspect_raster_gdal(file_path: str) -> Dict[str, Any]:
    """
    Open a raster dataset using GDAL and extract complete geospatial metadata.
    """
    _require_gdal()
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Raster file not found: {file_path}")

    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise ValueError(f"GDAL could not open file: {file_path}")

    geotransform = ds.GetGeoTransform()
    projection = ds.GetProjection()

    # Extract spatial reference
    srs = osr.SpatialReference()
    srs.ImportFromWkt(projection)
    crs_name = srs.GetName() if srs else "Unknown"

    width = ds.RasterXSize
    height = ds.RasterYSize
    bands = ds.RasterCount

    band_info = []
    for b in range(1, bands + 1):
        band = ds.GetRasterBand(b)
        band_info.append({
            "band_index": b,
            "data_type": gdal.GetDataTypeName(band.DataType),
            "nodata_value": band.GetNoDataValue(),
            "min": band.GetMinimum(),
            "max": band.GetMaximum(),
        })

    # Pixel resolution and bounding box
    res_x = geotransform[1]
    res_y = abs(geotransform[5])
    min_x = geotransform[0]
    max_y = geotransform[3]
    max_x = min_x + (width * res_x)
    min_y = max_y - (height * res_y)

    ds = None  # close dataset

    return {
        "file_path": str(path),
        "driver": "GDAL",
        "width": width,
        "height": height,
        "bands": bands,
        "crs": projection,
        "crs_name": crs_name,
        "resolution": (res_x, res_y),
        "bounds": {
            "min_x": min_x,
            "min_y": min_y,
            "max_x": max_x,
            "max_y": max_y,
        },
        "geotransform": geotransform,
        "band_details": band_info,
    }


def reproject_raster_gdal(
    input_path: str,
    output_path: str,
    target_crs: str = "EPSG:4326",
    resample_alg: str = "bilinear",
) -> str:
    """
    Reproject a raster dataset to a target CRS using gdal.Warp.
    """
    _require_gdal()
    in_p = Path(input_path)
    if not in_p.exists():
        raise FileNotFoundError(f"Input raster not found: {input_path}")

    alg_map = {
        "near": gdal.GRA_NearestNeighbour,
        "bilinear": gdal.GRA_Bilinear,
        "cubic": gdal.GRA_Cubic,
    }
    alg = alg_map.get(resample_alg.lower(), gdal.GRA_Bilinear)

    warp_options = gdal.WarpOptions(
        dstSRS=target_crs,
        resampleAlg=alg,
        format="GTiff",
    )

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    ds = gdal.Warp(str(out_p), str(in_p), options=warp_options)
    if ds is None:
        raise RuntimeError(f"GDAL Warp failed to reproject {input_path} to {target_crs}")
    ds = None
    return str(out_p)


def convert_to_geotiff(
    input_path: str,
    output_path: str,
) -> str:
    """
    Convert any GDAL-supported raster to a standard GeoTIFF format.
    """
    _require_gdal()
    in_p = Path(input_path)
    if not in_p.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    ds = gdal.Open(str(in_p), gdal.GA_ReadOnly)
    if ds is None:
        raise ValueError(f"Cannot open raster: {input_path}")

    driver = gdal.GetDriverByName("GTiff")
    out_ds = driver.CreateCopy(str(out_p), ds, 0)
    out_ds = None
    ds = None
    return str(out_p)
