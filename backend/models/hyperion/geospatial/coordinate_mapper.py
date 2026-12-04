from __future__ import annotations

from typing import Any


def map_lonlat_to_pixel(longitude: float, latitude: float, transform: Any, crs: Any) -> tuple[int, int]:
    try:
        from rasterio.transform import rowcol
        from rasterio.warp import transform as warp_transform
    except ImportError as exc:
        raise ImportError("Rasterio is required for coordinate mapping.") from exc
    if crs is None:
        raise ValueError("A scene CRS is required to map geographic coordinates.")
    xs, ys = warp_transform("EPSG:4326", crs, [float(longitude)], [float(latitude)])
    row, col = rowcol(transform, xs[0], ys[0])
    return int(row), int(col)
