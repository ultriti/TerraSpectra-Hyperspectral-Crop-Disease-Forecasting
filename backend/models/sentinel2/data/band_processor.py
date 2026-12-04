from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..utils.errors import Sentinel2DataError


SENTINEL2_INPUT_BANDS = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B10", "B11", "B12",
)
DEFAULT_MODEL_BANDS = tuple(band for band in SENTINEL2_INPUT_BANDS if band != "B10")


def validate_band_order(
    actual: Sequence[str], expected: Sequence[str] = SENTINEL2_INPUT_BANDS
) -> None:
    normalized = tuple(str(band).upper().strip() for band in actual)
    expected_normalized = tuple(str(band).upper().strip() for band in expected)
    if normalized != expected_normalized:
        raise Sentinel2DataError(
            f"Band order mismatch: expected {expected_normalized}, received {normalized}."
        )


def select_bands(
    cube: np.ndarray,
    band_names: Sequence[str],
    selected_bands: Sequence[str] = DEFAULT_MODEL_BANDS,
) -> np.ndarray:
    if cube.ndim < 3 or cube.shape[-1] != len(band_names):
        raise Sentinel2DataError(
            f"Cube's last dimension ({cube.shape[-1] if cube.ndim else 0}) must match "
            f"the {len(band_names)} supplied band names."
        )
    names = tuple(str(name).upper().strip() for name in band_names)
    if len(set(names)) != len(names):
        raise Sentinel2DataError("Band names must be unique.")
    wanted = tuple(str(name).upper().strip() for name in selected_bands)
    missing = [name for name in wanted if name not in names]
    if missing:
        raise Sentinel2DataError(f"Required Sentinel-2 bands are missing: {missing}.")
    return np.take(cube, [names.index(name) for name in wanted], axis=-1)
