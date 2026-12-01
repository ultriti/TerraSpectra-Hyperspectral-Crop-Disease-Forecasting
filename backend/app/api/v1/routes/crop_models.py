"""Inference routes for the isolated Pearl Millet and Hyperion models."""

from __future__ import annotations

import io
import math
import os
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

BASE_DIR = Path(__file__).resolve().parents[4]
MODEL_DIR = BASE_DIR / "models"
MAX_PATCH_UPLOAD_BYTES = 2 * 1024 * 1024


def _checkpoint_path(environment_key: str, default: Path) -> Path:
    configured = os.environ.get(environment_key)
    return Path(configured).expanduser().resolve() if configured else default


PEARL_MILLET_CHECKPOINT = _checkpoint_path(
    "TERRASPECTRA_PEARL_MILLET_CHECKPOINT",
    MODEL_DIR / "pearl_millet" / "outputs" / "checkpoints" / "best_model.pth",
)
HYPERION_CHECKPOINT = _checkpoint_path(
    "TERRASPECTRA_HYPERION_CHECKPOINT",
    MODEL_DIR / "hyperion" / "outputs" / "checkpoints" / "best_hyperion_hybrid.pth",
)

router = APIRouter(prefix="/crop-models", tags=["Crop Model Inference"])


def _load_npy_patch(upload: UploadFile, expected_shape: tuple[int, int, int]) -> np.ndarray:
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

    if tuple(shape) != expected_shape:
        raise HTTPException(
            status_code=422,
            detail=f"Expected patch shape {expected_shape}, received {tuple(shape)}.",
        )
    if dtype.hasobject or dtype.kind != "f":
        raise HTTPException(status_code=422, detail="Patch values must use a floating-point dtype.")

    expected_payload_bytes = math.prod(expected_shape) * dtype.itemsize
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
