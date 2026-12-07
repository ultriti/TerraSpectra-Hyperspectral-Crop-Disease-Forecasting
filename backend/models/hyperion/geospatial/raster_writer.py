from __future__ import annotations

from pathlib import Path

import numpy as np


def write_prediction_rasters(
    class_map: np.ndarray,
    probability_map: np.ndarray,
    profile: dict,
    class_path: str | Path,
    probability_path: str | Path,
    nodata: int = 255,
    tags: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError("Rasterio is required to write georeferenced predictions.") from exc
    if class_map.ndim != 2 or probability_map.ndim != 3:
        raise ValueError("Expected class_map H,W and probability_map classes,H,W.")
    if probability_map.shape[1:] != class_map.shape:
        raise ValueError("Class and probability raster dimensions differ.")
    class_path, probability_path = Path(class_path), Path(probability_path)
    class_path.parent.mkdir(parents=True, exist_ok=True)
    probability_path.parent.mkdir(parents=True, exist_ok=True)
    output_profile = {
        **profile,
        "driver": "GTiff",
        "height": class_map.shape[0],
        "width": class_map.shape[1],
        "count": 1,
        "dtype": "uint8",
        "nodata": nodata,
        "compress": "deflate",
    }
    with rasterio.open(class_path, "w", **output_profile) as target:
        target.write(class_map.astype(np.uint8, copy=False), 1)
        if tags:
            target.update_tags(**tags)
    probability_profile = {**output_profile, "count": probability_map.shape[0], "dtype": "float32", "nodata": np.nan}
    with rasterio.open(probability_path, "w", **probability_profile) as target:
        target.write(probability_map.astype(np.float32, copy=False))
        if tags:
            target.update_tags(**tags)
    return class_path, probability_path
