from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils.errors import Sentinel2DataError


def write_prediction_rasters(
    class_map: np.ndarray,
    probability_cube: np.ndarray,
    *,
    reference_scene,
    class_path: str | Path,
    probability_path: str | Path,
) -> None:
    try:
        import rasterio
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Writing geospatial outputs requires Rasterio.") from exc
    if class_map.ndim != 2 or probability_cube.shape != class_map.shape + (3,):
        raise Sentinel2DataError("Prediction arrays must be HxW classes and HxWx3 probabilities.")
    if reference_scene.crs is None:
        raise Sentinel2DataError("Reference scene must have a CRS.")
    class_path = Path(class_path)
    probability_path = Path(probability_path)
    class_path.parent.mkdir(parents=True, exist_ok=True)
    probability_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": class_map.shape[0],
        "width": class_map.shape[1],
        "crs": reference_scene.crs,
        "transform": reference_scene.transform,
        "compress": "deflate",
    }
    with rasterio.open(
        class_path,
        "w",
        **profile,
        count=1,
        dtype="uint8",
        nodata=255,
    ) as destination:
        destination.write(class_map.astype(np.uint8, copy=False), 1)
        destination.set_band_description(1, "predicted_stress_class")
    with rasterio.open(
        probability_path,
        "w",
        **profile,
        count=3,
        dtype="float32",
        nodata=np.nan,
    ) as destination:
        destination.write(probability_cube.transpose(2, 0, 1).astype(np.float32, copy=False))
        for index, name in enumerate(("WW_probability", "WS1_probability", "WS2_probability"), 1):
            destination.set_band_description(index, name)
