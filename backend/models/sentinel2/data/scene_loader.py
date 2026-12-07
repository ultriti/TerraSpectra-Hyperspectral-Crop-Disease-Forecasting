from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping, Sequence

import numpy as np

from .band_processor import DEFAULT_MODEL_BANDS, SENTINEL2_INPUT_BANDS
from .cloud_masking import combine_valid_masks, qa60_clear_mask, scl_clear_mask
from ..utils.errors import Sentinel2DataError

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
except ImportError as exc:  # pragma: no cover - exercised on installations without rasterio
    rasterio = None
    Resampling = None
    reproject = None
    _RASTERIO_IMPORT_ERROR = exc
else:
    _RASTERIO_IMPORT_ERROR = None


@dataclass(frozen=True)
class Sentinel2Scene:
    reflectance: np.ndarray
    valid_mask: np.ndarray
    band_names: tuple[str, ...]
    crs: object
    transform: object
    tags: dict[str, str]
    resolution: tuple[float, float]
    cloud_mask_applied: bool = False


def _require_rasterio() -> None:
    if rasterio is None:
        raise RuntimeError("Scene ingestion requires Rasterio; install backend requirements.") from _RASTERIO_IMPORT_ERROR


def _resampling(name: str):
    normalized = name.strip().lower()
    options = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }
    if normalized not in options:
        raise Sentinel2DataError(f"Unsupported resampling method: {name}.")
    return options[normalized]


def _validate_target_resolution(crs, resolution: tuple[float, float], target_resolution_m):
    if target_resolution_m is None:
        return
    if not getattr(crs, "is_projected", False):
        raise Sentinel2DataError("A projected CRS is required for metre-based target resolution.")
    units = str(getattr(crs, "linear_units", "")).lower()
    if units not in {"metre", "meter", "metres", "meters"}:
        raise Sentinel2DataError(
            f"Target resolution is specified in metres but the scene CRS uses {units!r}."
        )
    tolerance = max(0.1, float(target_resolution_m) * 0.01)
    if any(abs(value - float(target_resolution_m)) > tolerance for value in resolution):
        raise Sentinel2DataError(
            f"Scene grid resolution {resolution} differs from configured "
            f"{target_resolution_m} m; align the scene before loading."
        )


def _band_key(description: str | None) -> str:
    value = str(description or "").strip().upper()
    for band in SENTINEL2_INPUT_BANDS:
        if value == band or value.startswith(band + " ") or value.startswith(band + "_"):
            return band
    return value


def _masked_float_values(data) -> np.ndarray:
    values = np.asarray(data.data, dtype=np.float32).copy()
    values[np.ma.getmaskarray(data)] = np.nan
    return values


def _cloud_valid_mask(
    path: str | Path | None,
    cloud_type: str | None,
    reference,
) -> np.ndarray | None:
    if path is None:
        return None
    if cloud_type not in {"SCL", "QA60"}:
        raise Sentinel2DataError("cloud_type must be 'SCL' or 'QA60' when a cloud mask is supplied.")
    with rasterio.open(path) as src:
        if src.crs is None or reference.crs is None:
            raise Sentinel2DataError("Cloud mask and reflectance raster must both have a CRS.")
        if cloud_type == "QA60":
            values = src.read(1)
            nodata_valid = np.ones(values.shape, dtype=bool)
            source_nodata = None
        else:
            source = src.read(1, masked=True)
            values = np.asarray(source.filled(0))
            nodata_valid = ~np.ma.getmaskarray(source)
            source_nodata = src.nodata
        aligned = np.zeros((reference.height, reference.width), dtype=values.dtype)
        reproject(
            source=values,
            destination=aligned,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=source_nodata,
            dst_transform=reference.transform,
            dst_crs=reference.crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )
        aligned_valid = np.zeros((reference.height, reference.width), dtype=np.uint8)
        reproject(
            source=nodata_valid.astype(np.uint8),
            destination=aligned_valid,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=reference.transform,
            dst_crs=reference.crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )
    clear = scl_clear_mask(aligned) if cloud_type == "SCL" else qa60_clear_mask(aligned)
    return clear & aligned_valid.astype(bool)


def _load_stacked(
    path: Path,
    selected_bands: Sequence[str],
    scale_factor: float,
    band_offsets_dn: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], object, object, dict[str, str], tuple[float, float]]:
    with rasterio.open(path) as src:
        actual = tuple(_band_key(item) for item in src.descriptions)
        if not all(actual):
            raise Sentinel2DataError("Stack band descriptions are missing; refusing to guess band order.")
        if len(set(actual)) != len(actual):
            raise Sentinel2DataError(f"Stack contains duplicate band descriptions: {actual}.")
        wanted = tuple(str(name).upper() for name in selected_bands)
        missing = [band for band in wanted if band not in actual]
        if missing:
            raise Sentinel2DataError(f"Stack is missing model bands: {missing}.")
        if actual not in (SENTINEL2_INPUT_BANDS, wanted):
            raise Sentinel2DataError(
                f"Unexpected stack band order {actual}; expected the documented full order "
                f"{SENTINEL2_INPUT_BANDS} or selected order {wanted}."
            )
        indices = [actual.index(band) + 1 for band in wanted]
        cube_bands = []
        pixel_valid = np.ones((src.height, src.width), dtype=bool)
        for index in indices:
            data = src.read(index, masked=True)
            pixel_valid &= ~np.ma.getmaskarray(data)
            offset = float(band_offsets_dn.get(wanted[len(cube_bands)], 0.0))
            cube_bands.append(
                (_masked_float_values(data) + offset) / scale_factor
            )
        cube = np.stack(cube_bands, axis=-1)
        tags = {str(key): str(value) for key, value in src.tags().items()}
        crs, transform = src.crs, src.transform
        resolution = (abs(float(transform.a)), abs(float(transform.e)))
        cloud_mask = None
        valid = combine_valid_masks(cube, nodata_mask=pixel_valid, cloud_mask=cloud_mask)
        return cube, valid, wanted, crs, transform, tags, resolution


def _load_individual_bands(
    paths: Mapping[str, str | Path],
    selected_bands: Sequence[str],
    scale_factor: float,
    continuous_resampling: str,
    target_grid_band: str,
    band_offsets_dn: Mapping[str, float],
):
    normalized = {str(name).upper(): Path(path) for name, path in paths.items()}
    wanted = tuple(str(name).upper() for name in selected_bands)
    missing = [band for band in wanted if band not in normalized]
    if missing:
        raise Sentinel2DataError(f"Missing individual band files: {missing}.")
    reference_name = target_grid_band.upper()
    if reference_name not in normalized:
        reference_name = "B05" if "B05" in normalized else wanted[0]
    with rasterio.open(normalized[reference_name]) as reference:
        if reference.crs is None:
            raise Sentinel2DataError(f"Reference band {reference_name} has no CRS.")
        height, width = reference.height, reference.width
        cube = np.full((height, width, len(wanted)), np.nan, dtype=np.float32)
        valid = np.ones((height, width), dtype=bool)
        tags: dict[str, str] = {}
        for channel, band in enumerate(wanted):
            with rasterio.open(normalized[band]) as src:
                if src.crs is None:
                    raise Sentinel2DataError(f"Band {band} has no CRS.")
                data = src.read(1, masked=True)
                source_valid = ~np.ma.getmaskarray(data)
                aligned_valid = np.zeros((height, width), dtype=np.uint8)
                reproject(
                    source=source_valid.astype(np.uint8),
                    destination=aligned_valid,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=0,
                    dst_transform=reference.transform,
                    dst_crs=reference.crs,
                    dst_nodata=0,
                    resampling=Resampling.nearest,
                )
                destination = np.full((height, width), np.nan, dtype=np.float32)
                reproject(
                    source=_masked_float_values(data),
                    destination=destination,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=np.nan,
                    dst_transform=reference.transform,
                    dst_crs=reference.crs,
                    dst_nodata=np.nan,
                    resampling=_resampling(continuous_resampling),
                )
                cube[..., channel] = (
                    destination + float(band_offsets_dn.get(band, 0.0))
                ) / scale_factor
                valid &= aligned_valid.astype(bool)
                for key, value in src.tags().items():
                    if key.upper() in {"SYNTHETIC", "NOT_REAL_IMAGERY"}:
                        tags[key] = str(value)
        transform, crs = reference.transform, reference.crs
        resolution = (abs(float(transform.a)), abs(float(transform.e)))
    valid = combine_valid_masks(cube, nodata_mask=valid)
    return cube, valid, wanted, crs, transform, tags, resolution


def load_sentinel2_scene(
    source: str | Path | Mapping[str, str | Path],
    *,
    selected_bands: Sequence[str] = DEFAULT_MODEL_BANDS,
    reflectance_scale_factor: float = 1.0,
    cloud_mask_path: str | Path | None = None,
    cloud_type: str | None = None,
    continuous_resampling: str = "bilinear",
    target_grid_band: str = "B05",
    band_offsets_dn: Mapping[str, float] | None = None,
    target_resolution_m: float | None = None,
) -> Sentinel2Scene:
    """Read a described multiband stack or align individual band rasters to B05's grid."""
    _require_rasterio()
    if not np.isfinite(reflectance_scale_factor) or reflectance_scale_factor <= 0:
        raise Sentinel2DataError("reflectance_scale_factor must be a positive finite number.")
    offsets = {str(name).upper(): float(value) for name, value in (band_offsets_dn or {}).items()}
    if isinstance(source, Mapping):
        result = _load_individual_bands(
            source, selected_bands, reflectance_scale_factor, continuous_resampling,
            target_grid_band, offsets
        )
    else:
        path = Path(source)
        if not path.is_file():
            raise Sentinel2DataError(f"Scene raster does not exist: {path}.")
        result = _load_stacked(path, selected_bands, reflectance_scale_factor, offsets)
    cube, valid, names, crs, transform, tags, resolution = result
    if crs is None:
        raise Sentinel2DataError("Reflectance scene has no CRS.")
    _validate_target_resolution(crs, resolution, target_resolution_m)
    if cloud_mask_path is not None:
        reference_path = Path(source) if not isinstance(source, Mapping) else Path(source.get(target_grid_band, source.get("B05", next(iter(source.values())))))
        with rasterio.open(reference_path) as reference:
            cloud_valid = _cloud_valid_mask(cloud_mask_path, cloud_type, reference)
        valid &= cloud_valid
    return Sentinel2Scene(
        cube,
        valid,
        names,
        crs,
        transform,
        tags,
        resolution,
        cloud_mask_applied=cloud_mask_path is not None,
    )
