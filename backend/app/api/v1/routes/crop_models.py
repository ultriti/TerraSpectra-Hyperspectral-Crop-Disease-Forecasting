"""Inference routes for the isolated Pearl Millet and Hyperion models."""

from __future__ import annotations

import io
import base64
import json
import math
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

BASE_DIR = Path(__file__).resolve().parents[4]
MODEL_DIR = BASE_DIR / "models"
MAX_PATCH_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_SCENE_UPLOAD_BYTES = 256 * 1024 * 1024
MAX_MASK_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_BOUNDARY_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_METADATA_UPLOAD_BYTES = 4 * 1024 * 1024
MAX_SCENE_PIXELS = 2_000_000
MAX_OVERLAY_PNG_BYTES = 8 * 1024 * 1024


def _checkpoint_path(environment_key: str, default: Path) -> Path:
    configured = os.environ.get(environment_key)
    return Path(configured).expanduser().resolve() if configured else default


PEARL_MILLET_CHECKPOINT = _checkpoint_path(
    "TERRASPECTRA_PEARL_MILLET_CHECKPOINT",
    MODEL_DIR / "pearl_millet" / "outputs" / "checkpoints" / "best_model.pth",
)
SENTINEL2_CHECKPOINTS = {
    "random_forest": _checkpoint_path(
        "TERRASPECTRA_SENTINEL2_RF_CHECKPOINT",
        MODEL_DIR / "sentinel2" / "outputs" / "checkpoints" / "random_forest.joblib",
    ),
    "xgboost": _checkpoint_path(
        "TERRASPECTRA_SENTINEL2_XGBOOST_CHECKPOINT",
        MODEL_DIR / "sentinel2" / "outputs" / "checkpoints" / "xgboost.joblib",
    ),
    "cnn2d": _checkpoint_path(
        "TERRASPECTRA_SENTINEL2_CNN_CHECKPOINT",
        MODEL_DIR / "sentinel2" / "outputs" / "checkpoints" / "cnn2d.pth",
    ),
}
HYPERION_CHECKPOINT = _checkpoint_path(
    "TERRASPECTRA_HYPERION_CHECKPOINT",
    MODEL_DIR / "hyperion" / "outputs" / "checkpoints" / "best_hyperion_hybrid.pth",
)

router = APIRouter(prefix="/crop-models", tags=["Crop Model Inference"])


def _load_npy_patch(
    upload: UploadFile,
    expected_shape: tuple[int, int, int] | tuple[tuple[int, int, int], ...],
) -> np.ndarray:
    if Path(upload.filename or "").suffix.lower() != ".npy":
        raise HTTPException(status_code=415, detail="Upload one .npy hyperspectral patch.")

    content = upload.file.read(MAX_PATCH_UPLOAD_BYTES + 1)
    if len(content) > MAX_PATCH_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Patch upload exceeds the 2 MiB limit.")
    if not content:
        raise HTTPException(status_code=422, detail="Uploaded patch is empty.")

    stream = io.BytesIO(content)
    try:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version in {(2, 0), (3, 0)}:
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NPY version: {version}")
    except (EOFError, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Uploaded file is not a valid NPY array.") from exc

    allowed_shapes = (
        (expected_shape,)
        if expected_shape and isinstance(expected_shape[0], int)
        else expected_shape
    )
    actual_shape = tuple(shape)
    if actual_shape not in allowed_shapes:
        raise HTTPException(
            status_code=422,
            detail=f"Expected patch shape {allowed_shapes}, received {actual_shape}.",
        )
    if dtype.hasobject or dtype.kind != "f":
        raise HTTPException(status_code=422, detail="Patch values must use a floating-point dtype.")

    expected_payload_bytes = math.prod(actual_shape) * dtype.itemsize
    if len(content) - stream.tell() != expected_payload_bytes:
        raise HTTPException(status_code=422, detail="NPY payload size does not match its header.")
    if fortran_order:
        raise HTTPException(status_code=422, detail="Fortran-ordered patch arrays are not supported.")

    stream.seek(0)
    try:
        patch = np.load(stream, allow_pickle=False)
    except (EOFError, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Could not decode the uploaded NPY patch.") from exc
    return np.asarray(patch, dtype=np.float32)


def _require_checkpoint(checkpoint: Path, model_name: str, unavailable_detail: str) -> None:
    if not checkpoint.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"{model_name} inference is unavailable. {unavailable_detail}",
        )


def _save_upload(
    upload: UploadFile,
    destination: Path,
    *,
    suffixes: set[str],
    maximum_bytes: int,
    description: str,
) -> None:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in suffixes:
        raise HTTPException(
            status_code=415,
            detail=f"{description} must use one of these extensions: {sorted(suffixes)}.",
        )
    size = 0
    with destination.open("wb") as output:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > maximum_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"{description} exceeds the {maximum_bytes // (1024 * 1024)} MiB limit.",
                )
            output.write(chunk)
    if size == 0:
        raise HTTPException(status_code=422, detail=f"{description} is empty.")


def _read_polygon_geojson(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Farm boundary must be valid GeoJSON.") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Farm boundary must be a GeoJSON object.")
    if payload.get("type") == "Feature":
        geometry = payload.get("geometry")
    elif payload.get("type") in {"Polygon", "MultiPolygon"}:
        geometry = payload
    elif payload.get("type") == "FeatureCollection":
        features = payload.get("features")
        if not isinstance(features, list) or len(features) != 1:
            raise HTTPException(
                status_code=422,
                detail="Upload one selected farm polygon as a Feature or a single-feature collection.",
            )
        feature = features[0]
        geometry = feature.get("geometry") if isinstance(feature, dict) else None
    else:
        geometry = None

    if not isinstance(geometry, dict) or geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        raise HTTPException(status_code=422, detail="Farm boundary must contain a Polygon or MultiPolygon.")

    try:
        from shapely.geometry import shape

        polygon = shape(geometry)
        if polygon.is_empty or not polygon.is_valid or not all(
            math.isfinite(value) for value in polygon.bounds
        ):
            raise ValueError("invalid polygon")
        west, south, east, north = polygon.bounds
        if west < -180 or east > 180 or south < -90 or north > 90:
            raise ValueError("coordinates are outside WGS84 longitude/latitude bounds")
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid farm polygon: {exc}.") from exc
    return geometry


def _clip_scene_to_polygon(scene_path: Path, clipped_path: Path, geometry: dict) -> None:
    import rasterio
    from rasterio.mask import mask as raster_mask
    from rasterio.warp import transform_geom

    try:
        with rasterio.open(scene_path) as source:
            if source.crs is None:
                raise HTTPException(status_code=422, detail="Scene raster must include a CRS.")
            projected_geometry = transform_geom("EPSG:4326", source.crs, geometry)
            clipped, transform = raster_mask(
                source,
                [projected_geometry],
                crop=True,
                filled=False,
            )
            height, width = clipped.shape[1:]
            if height * width > MAX_SCENE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        "Selected farm exceeds the 2,000,000-pixel processing limit. "
                        "Use a smaller farm boundary or a coarser aligned scene."
                    ),
                )
            profile = source.profile.copy()
            profile.update(
                driver="GTiff",
                height=height,
                width=width,
                transform=transform,
                tiled=False,
                compress="deflate",
            )
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)
            valid_pixels = ~np.any(np.ma.getmaskarray(clipped), axis=0)
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
                with rasterio.open(clipped_path, "w", **profile) as destination:
                    destination.write(clipped.filled(0))
                    destination.write_mask(valid_pixels.astype(np.uint8) * 255)
                    for band_index, description in enumerate(source.descriptions, start=1):
                        if description:
                            destination.set_band_description(band_index, description)
                        band_tags = source.tags(band_index)
                        if band_tags:
                            destination.update_tags(band_index, **band_tags)
                    tags = source.tags()
                    if tags:
                        destination.update_tags(**tags)
    except HTTPException:
        raise
    except (ValueError, rasterio.errors.RasterioError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not clip the scene to the selected farm boundary: {exc}",
        ) from exc


def _encode_prediction_overlay(class_map: np.ndarray, probabilities: np.ndarray, scene) -> dict:
    from rasterio.transform import array_bounds
    from rasterio.warp import transform_bounds

    valid = class_map != 255
    if not np.any(valid):
        raise HTTPException(
            status_code=422,
            detail="No valid pixels remained inside the selected farm after masking and inference.",
        )

    rgba = np.zeros((*class_map.shape, 4), dtype=np.uint8)
    palette = {
        0: (22, 163, 74),
        1: (245, 158, 11),
        2: (225, 29, 72),
    }
    confidence = np.zeros(class_map.shape, dtype=np.float32)
    confidence[valid] = np.max(probabilities[valid], axis=1)
    for class_id, color in palette.items():
        class_pixels = class_map == class_id
        rgba[class_pixels, :3] = color
        rgba[class_pixels, 3] = np.clip(
            120 + confidence[class_pixels] * 120, 0, 240
        ).astype(np.uint8)

    image_buffer = io.BytesIO()
    Image.fromarray(rgba).save(image_buffer, format="PNG", optimize=True)
    image_bytes = image_buffer.getvalue()
    if len(image_bytes) > MAX_OVERLAY_PNG_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Prediction overlay is too large to return; clip the uploaded raster more tightly to the farm.",
        )

    height, width = class_map.shape
    bounds = array_bounds(height, width, scene.transform)
    west, south, east, north = transform_bounds(
        scene.crs, "EPSG:4326", *bounds, densify_pts=21
    )
    return {
        "image_data": f"data:image/png;base64,{base64.b64encode(image_bytes).decode('ascii')}",
        "bounds": [west, south, east, north],
        "width": width,
        "height": height,
    }


@router.get("")
def list_crop_models() -> dict:
    """Report which dedicated crop models have usable checkpoint files."""
    return {
        "models": [
            {
                "id": "pearl_millet",
                "task": "UAV hyperspectral water-stress classification",
                "input_shape_hwb": [25, 25, 282],
                "classes": ["WW", "WS1", "WS2"],
                "ready": PEARL_MILLET_CHECKPOINT.is_file(),
                "unavailable_reason": (
                    None
                    if PEARL_MILLET_CHECKPOINT.is_file()
                    else "No trained Pearl Millet checkpoint is installed."
                ),
            },
            {
                "id": "hyperion",
                "task": "Hyperion hyperspectral classification",
                "input_shape_hwb": [25, 25, 220],
                "classes": None,
                "ready": HYPERION_CHECKPOINT.is_file(),
                "unavailable_reason": (
                    None
                    if HYPERION_CHECKPOINT.is_file()
                    else "No trained Hyperion checkpoint is installed; the available local "
                    "labels are marked synthetic and are not valid for scientific training."
                ),
            },
            {
                "id": "sentinel2",
                "task": "Sentinel-2 crop water-stress classification",
                "input_shape_hwb": [25, 25, 13],
                "classes": ["WW", "WS1", "WS2"],
                "ready": any(path.is_file() for path in SENTINEL2_CHECKPOINTS.values()),
                "model_variants": {
                    name: path.is_file() for name, path in SENTINEL2_CHECKPOINTS.items()
                },
                "unavailable_reason": (
                    None
                    if any(path.is_file() for path in SENTINEL2_CHECKPOINTS.values())
                    else "No trained Sentinel-2 checkpoint is installed. The available local "
                    "dataset is synthetic and must not be used for supervised training."
                ),
            },
        ]
    }


@router.post("/pearl-millet/predict-patch")
def predict_pearl_millet_patch(file: UploadFile = File(...)) -> dict:
    _require_checkpoint(
        PEARL_MILLET_CHECKPOINT,
        "Pearl Millet",
        "Train or configure a checkpoint before requesting predictions.",
    )
    patch = _load_npy_patch(file, (25, 25, 282))
    from models.pearl_millet.inference.predict import predict_patch

    result = predict_patch(patch, PEARL_MILLET_CHECKPOINT)
    return {
        "model": "pearl_millet",
        "task": "water_stress_classification",
        **result,
    }


@router.post("/hyperion/predict-patch")
def predict_hyperion_patch(file: UploadFile = File(...)) -> dict:
    _require_checkpoint(
        HYPERION_CHECKPOINT,
        "Hyperion",
        "The current local training data is synthetic and no scientifically valid model "
        "weights have been produced.",
    )
    patch = _load_npy_patch(file, (25, 25, 220))
    from models.hyperion.inference.predict_patch import predict_patch

    result = predict_patch(patch, HYPERION_CHECKPOINT)
    return {
        "model": "hyperion",
        "task": "hyperspectral_classification",
        **result,
    }


@router.post("/sentinel2/{model_name}/predict-patch")
def predict_sentinel2_patch(model_name: str, file: UploadFile = File(...)) -> dict:
    if model_name not in SENTINEL2_CHECKPOINTS:
        raise HTTPException(
            status_code=422,
            detail=f"model_name must be one of {sorted(SENTINEL2_CHECKPOINTS)}.",
        )
    checkpoint = SENTINEL2_CHECKPOINTS[model_name]
    _require_checkpoint(
        checkpoint,
        f"Sentinel-2 {model_name}",
        "Train on independently verified, acquisition-matched Sentinel-2 labels first.",
    )
    patch = _load_npy_patch(file, ((25, 25, 13), (25, 25, 12)))
    from models.sentinel2.inference.predict_patch import predict_patch

    result = predict_patch(patch, checkpoint, model_name=model_name)
    return {
        "model": "sentinel2",
        "model_variant": model_name,
        "task": "water_stress_classification",
        **result,
    }


@router.post("/sentinel2/{model_name}/predict-scene")
def predict_sentinel2_scene(
    model_name: str,
    scene_file: UploadFile = File(...),
    cloud_mask_file: UploadFile = File(...),
    farm_boundary_file: UploadFile = File(...),
    metadata_xml_file: UploadFile = File(...),
    cloud_type: str = Form("SCL"),
) -> dict:
    """Run georeferenced Sentinel-2 inference for one uploaded farm polygon."""
    if model_name not in SENTINEL2_CHECKPOINTS:
        raise HTTPException(
            status_code=422,
            detail=f"model_name must be one of {sorted(SENTINEL2_CHECKPOINTS)}.",
        )
    if cloud_type not in {"SCL", "QA60"}:
        raise HTTPException(status_code=422, detail="cloud_type must be 'SCL' or 'QA60'.")
    checkpoint = SENTINEL2_CHECKPOINTS[model_name]
    _require_checkpoint(
        checkpoint,
        f"Sentinel-2 {model_name}",
        "Install a checkpoint trained on independently verified, acquisition-matched imagery first.",
    )

    from models.sentinel2.data.scene_loader import load_sentinel2_scene
    from models.sentinel2.data.sentinel_metadata import read_l2a_metadata
    from models.sentinel2.inference.predict_scene import predict_scene
    from models.sentinel2.utils.errors import Sentinel2DataError

    with tempfile.TemporaryDirectory(prefix="terraspectra-scene-") as temporary_directory:
        temporary_path = Path(temporary_directory)
        scene_path = temporary_path / "scene.tif"
        clipped_scene_path = temporary_path / "farm-scene.tif"
        mask_path = temporary_path / "cloud-mask.tif"
        boundary_path = temporary_path / "farm-boundary.geojson"
        metadata_path = temporary_path / "product-metadata.xml"
        _save_upload(
            scene_file,
            scene_path,
            suffixes={".tif", ".tiff"},
            maximum_bytes=MAX_SCENE_UPLOAD_BYTES,
            description="Scene raster",
        )
        _save_upload(
            cloud_mask_file,
            mask_path,
            suffixes={".tif", ".tiff"},
            maximum_bytes=MAX_MASK_UPLOAD_BYTES,
            description="SCL or QA60 cloud mask",
        )
        _save_upload(
            farm_boundary_file,
            boundary_path,
            suffixes={".geojson", ".json"},
            maximum_bytes=MAX_BOUNDARY_UPLOAD_BYTES,
            description="Farm boundary",
        )
        _save_upload(
            metadata_xml_file,
            metadata_path,
            suffixes={".xml"},
            maximum_bytes=MAX_METADATA_UPLOAD_BYTES,
            description="Sentinel-2 L2A product metadata",
        )
        geometry = _read_polygon_geojson(boundary_path)

        try:
            import rasterio
        except ImportError as exc:
            raise HTTPException(
                status_code=503,
                detail="Scene inference requires Rasterio; install backend requirements.",
            ) from exc

        try:
            from rasterio.features import geometry_mask
            from rasterio.warp import transform_geom

            _clip_scene_to_polygon(scene_path, clipped_scene_path, geometry)
            l2a_metadata = read_l2a_metadata(metadata_path)
            scene = load_sentinel2_scene(
                clipped_scene_path,
                cloud_mask_path=mask_path,
                cloud_type=cloud_type,
                reflectance_scale_factor=l2a_metadata.quantification_value,
                band_offsets_dn=l2a_metadata.band_offsets_dn,
                target_resolution_m=20,
            )
        except Sentinel2DataError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except rasterio.errors.RasterioError as exc:
            raise HTTPException(status_code=422, detail=f"Could not read uploaded raster: {exc}") from exc

        tags = {key.upper(): value.strip().lower() for key, value in scene.tags.items()}
        if tags.get("SYNTHETIC") in {"1", "true", "yes"} or tags.get(
            "NOT_REAL_IMAGERY"
        ) in {"1", "true", "yes"}:
            raise HTTPException(
                status_code=422,
                detail="Synthetic or demo imagery cannot be used for farm stress analysis.",
            )

        try:
            farm_geometry = transform_geom("EPSG:4326", scene.crs, geometry)
            farm_mask = geometry_mask(
                [farm_geometry],
                out_shape=scene.valid_mask.shape,
                transform=scene.transform,
                invert=True,
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Could not apply farm boundary: {exc}") from exc

        valid_mask = scene.valid_mask & farm_mask
        if not np.any(valid_mask):
            raise HTTPException(
                status_code=422,
                detail="The selected farm boundary does not overlap valid pixels in this scene.",
            )
        scene = replace(scene, valid_mask=valid_mask)

        try:
            prediction = predict_scene(scene, checkpoint, model_name=model_name)
        except Sentinel2DataError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        class_map = prediction["class_map"]
        probability_map = prediction["probabilities"]
        valid_predictions = class_map != 255
        predicted_pixel_count = int(np.count_nonzero(valid_predictions))
        if predicted_pixel_count == 0:
            raise HTTPException(
                status_code=422,
                detail="No pixels met the model's valid-patch requirement inside this farm.",
            )

        raw_mapping = prediction["class_mapping"]
        class_mapping = {
            class_id: str(raw_mapping.get(class_id, raw_mapping.get(str(class_id), f"class_{class_id}")))
            for class_id in (0, 1, 2)
        }
        counts = {
            class_mapping[class_id]: int(np.count_nonzero(class_map == class_id))
            for class_id in (0, 1, 2)
        }
        area_values = prediction["acreage_by_class"]
        acreage = {
            class_mapping[class_id]: round(
                float(area_values.get(class_id, area_values.get(str(class_id), 0.0))), 4
            )
            for class_id in (0, 1, 2)
        }
        mean_confidence = float(np.mean(np.max(probability_map[valid_predictions], axis=1)))
        summary = {
            "pixels_in_farm_after_masking": int(np.count_nonzero(scene.valid_mask)),
            "valid_prediction_pixels": predicted_pixel_count,
            "prediction_coverage_percent": round(
                predicted_pixel_count / np.count_nonzero(scene.valid_mask) * 100, 2
            ),
            "class_counts": counts,
            "class_percentages": {
                label: round(count / predicted_pixel_count * 100, 2)
                for label, count in counts.items()
            },
            "area_acres_by_class": acreage,
            "total_mapped_acres": round(sum(acreage.values()), 4),
            "water_stress_percent": round(
                sum(counts.get(class_mapping[class_id], 0) for class_id in (1, 2))
                / predicted_pixel_count
                * 100,
                2,
            ),
            "mean_confidence": round(mean_confidence, 4),
        }

        overlay = _encode_prediction_overlay(class_map, probability_map, scene)
        return {
            "model": "sentinel2",
            "model_variant": model_name,
            "task": "water_stress_classification",
            "class_mapping": class_mapping,
            "class_colors": {
                class_mapping[0]: "#16a34a",
                class_mapping[1]: "#f59e0b",
                class_mapping[2]: "#e11d48",
            },
            "summary": summary,
            "map_overlay": overlay,
            "source": {
                "scene_shape": [int(scene.valid_mask.shape[0]), int(scene.valid_mask.shape[1])],
                "band_order": list(scene.band_names),
                "cloud_mask": cloud_type,
                "l2a_quantification_value": l2a_metadata.quantification_value,
                "crs": str(scene.crs),
            },
        }
