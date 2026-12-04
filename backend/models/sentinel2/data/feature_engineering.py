from __future__ import annotations

import numpy as np

from .band_processor import DEFAULT_MODEL_BANDS, select_bands
from .indices import vegetation_indices


def build_feature_cube(
    cube: np.ndarray,
    band_names: tuple[str, ...],
    *,
    selected_bands: tuple[str, ...] = DEFAULT_MODEL_BANDS,
    include_indices: bool = True,
    index_names: tuple[str, ...] = ("NDVI", "NDWI", "NDRE", "EVI"),
) -> tuple[np.ndarray, tuple[str, ...]]:
    reflectance = select_bands(cube, band_names, selected_bands).astype(np.float32, copy=False)
    feature_names = tuple(selected_bands)
    if not include_indices:
        return reflectance, feature_names
    indices, names = vegetation_indices(cube, band_names, index_names)
    return np.concatenate((reflectance, indices), axis=-1), feature_names + names
