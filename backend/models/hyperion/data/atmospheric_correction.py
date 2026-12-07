from __future__ import annotations

import numpy as np


def prepare_reflectance(
    cube: np.ndarray,
    *,
    already_surface_reflectance: bool,
    calibration_metadata: dict | None = None,
) -> tuple[np.ndarray, str]:
    """Pass through documented reflectance, otherwise refuse unsupported correction."""
    if cube.ndim != 3:
        raise ValueError("Expected an H,W,B spectral cube.")
    if not np.isfinite(cube).any():
        raise ValueError("Cube contains no finite observations.")
    if already_surface_reflectance:
        return np.asarray(cube, dtype=np.float32), "input marked as surface reflectance; no correction applied"
    if not calibration_metadata:
        raise ValueError(
            "Atmospheric correction was not applied: sensor calibration and atmospheric "
            "parameters are required."
        )
    raise NotImplementedError(
        "No validated Hyperion atmospheric-correction algorithm is configured. "
        "Pre-correct the scene with a documented remote-sensing workflow."
    )
