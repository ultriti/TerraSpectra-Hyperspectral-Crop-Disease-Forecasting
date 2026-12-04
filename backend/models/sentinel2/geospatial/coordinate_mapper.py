from __future__ import annotations

import numpy as np

from ..utils.errors import Sentinel2DataError

try:
    from rasterio.transform import rowcol
    from rasterio.warp import transform as transform_coordinates
except ImportError as exc:  # pragma: no cover
    rowcol = None
    transform_coordinates = None
    _RASTERIO_IMPORT_ERROR = exc
else:
    _RASTERIO_IMPORT_ERROR = None


def lonlat_to_rowcol(longitude: float, latitude: float, crs, affine) -> tuple[int, int]:
    if transform_coordinates is None:
        raise RuntimeError("Coordinate mapping requires Rasterio.") from _RASTERIO_IMPORT_ERROR
    if not np.isfinite(longitude) or not np.isfinite(latitude):
        raise Sentinel2DataError("Longitude and latitude must be finite.")
    xs, ys = transform_coordinates("EPSG:4326", crs, [float(longitude)], [float(latitude)])
    row, col = rowcol(affine, xs[0], ys[0])
    return int(row), int(col)
