from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..utils.errors import Sentinel2DataError


def vegetation_indices(
    cube: np.ndarray,
    band_names: Sequence[str],
    names: Sequence[str] = ("NDVI", "NDWI", "NDRE", "EVI"),
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Append four standard indices; zero denominators become NaN, not fabricated zeros."""
    if cube.ndim < 3 or cube.shape[-1] != len(band_names):
        raise Sentinel2DataError("Cube channels do not match the supplied band names.")
    bands = {str(name).upper(): cube[..., i] for i, name in enumerate(band_names)}
    required = {
        "NDVI": ("B08", "B04"),
        "NDWI": ("B03", "B08"),
        "NDRE": ("B8A", "B05"),
        "EVI": ("B08", "B04", "B02"),
    }
    indices = []
    output_names = []
    for raw_name in names:
        name = str(raw_name).upper()
        if name not in required:
            raise Sentinel2DataError(f"Unsupported vegetation index: {raw_name}.")
        missing = [band for band in required[name] if band not in bands]
        if missing:
            raise Sentinel2DataError(f"{name} requires bands not present: {missing}.")
        with np.errstate(divide="ignore", invalid="ignore"):
            if name == "NDVI":
                nir, red = bands["B08"], bands["B04"]
                result = (nir - red) / (nir + red)
            elif name == "NDWI":
                green, nir = bands["B03"], bands["B08"]
                result = (green - nir) / (green + nir)
            elif name == "NDRE":
                nir_narrow, red_edge = bands["B8A"], bands["B05"]
                result = (nir_narrow - red_edge) / (nir_narrow + red_edge)
            else:
                nir, red, blue = bands["B08"], bands["B04"], bands["B02"]
                denominator = nir + 6.0 * red - 7.5 * blue + 1.0
                result = 2.5 * (nir - red) / denominator
        indices.append(result.astype(np.float32, copy=False))
        output_names.append(name)
    if not indices:
        return np.empty(cube.shape[:-1] + (0,), dtype=np.float32), ()
    return np.stack(indices, axis=-1), tuple(output_names)
