from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..utils.errors import Sentinel2DataError


SCL_CLOUD_CLASSES = frozenset({0, 1, 3, 8, 9, 10, 11})


def scl_clear_mask(scl: np.ndarray) -> np.ndarray:
    """Return clear SCL pixels, excluding no-data, shadow, cloud, cirrus and snow."""
    values = np.asarray(scl)
    if values.ndim != 2:
        raise Sentinel2DataError("SCL must be a two-dimensional array.")
    return ~np.isin(values, tuple(SCL_CLOUD_CLASSES))


def qa60_clear_mask(qa60: np.ndarray) -> np.ndarray:
    """Return QA60 pixels without opaque-cloud (bit 10) or cirrus (bit 11) flags."""
    values = np.asarray(qa60)
    if values.ndim != 2:
        raise Sentinel2DataError("QA60 must be a two-dimensional array.")
    cloudy = ((values.astype(np.uint16) & (1 << 10)) != 0) | (
        (values.astype(np.uint16) & (1 << 11)) != 0
    )
    return ~cloudy


def combine_valid_masks(
    reflectance: np.ndarray,
    *,
    nodata_mask: np.ndarray | None = None,
    cloud_mask: np.ndarray | None = None,
    minimum_valid_bands: int | None = None,
) -> np.ndarray:
    """Combine finite/nodata/cloud checks into a per-pixel validity mask."""
    if reflectance.ndim != 3:
        raise Sentinel2DataError("Reflectance must have shape (height, width, bands).")
    valid_bands = np.isfinite(reflectance)
    threshold = minimum_valid_bands or reflectance.shape[-1]
    if not 1 <= threshold <= reflectance.shape[-1]:
        raise Sentinel2DataError("minimum_valid_bands is outside the available band count.")
    valid = valid_bands.sum(axis=-1) >= threshold
    expected_shape = reflectance.shape[:2]
    for mask, label in ((nodata_mask, "nodata"), (cloud_mask, "cloud")):
        if mask is not None:
            if mask.shape != expected_shape:
                raise Sentinel2DataError(f"{label} mask shape must be {expected_shape}.")
            valid &= np.asarray(mask, dtype=bool)
    return valid


def clear_mask_from_scl_classes(
    scl: np.ndarray, excluded_classes: Iterable[int] = SCL_CLOUD_CLASSES
) -> np.ndarray:
    values = np.asarray(scl)
    if values.ndim != 2:
        raise Sentinel2DataError("SCL must be a two-dimensional array.")
    return ~np.isin(values, tuple(excluded_classes))
