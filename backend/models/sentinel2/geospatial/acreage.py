from __future__ import annotations

import numpy as np

from ..utils.errors import Sentinel2DataError


def class_acres(prediction_map: np.ndarray, transform, crs, class_ids=(0, 1, 2)) -> dict[int, float]:
    """Calculate class acreage for projected metre grids only (no degree-based area guesses)."""
    if prediction_map.ndim != 2:
        raise Sentinel2DataError("Prediction map must be two-dimensional.")
    if crs is None or not getattr(crs, "is_projected", False):
        raise Sentinel2DataError("A projected CRS is required for area calculation.")
    units = str(getattr(crs, "linear_units", "")).lower()
    if units not in {"metre", "meter", "metres", "meters"}:
        raise Sentinel2DataError(f"Area calculation requires metre units; CRS units are {units!r}.")
    pixel_area_m2 = abs(float(transform.a * transform.e - transform.b * transform.d))
    if not np.isfinite(pixel_area_m2) or pixel_area_m2 <= 0:
        raise Sentinel2DataError("Raster transform has invalid pixel area.")
    return {
        int(class_id): float(np.count_nonzero(prediction_map == class_id) * pixel_area_m2 / 4046.8564224)
        for class_id in class_ids
    }
