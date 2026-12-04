import io
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from rasterio.warp import transform

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.api.v1.routes import crop_models
from main import app
from models.sentinel2.data.band_processor import SENTINEL2_INPUT_BANDS
from models.sentinel2.geospatial.acreage import class_acres

client = TestClient(app)
SCENE_CRS = "EPSG:32643"
SCENE_TRANSFORM = from_origin(500_000, 1_470_000, 20, 20)
SCENE_WIDTH = 20
SCENE_HEIGHT = 20


def _tiff_bytes(data, *, descriptions=(), tags=None):
    buffer = io.BytesIO()
    with rasterio.io.MemoryFile() as memory_file:
        with memory_file.open(
            driver="GTiff",
            height=data.shape[1],
            width=data.shape[2],
            count=data.shape[0],
            dtype=data.dtype,
            crs=SCENE_CRS,
            transform=SCENE_TRANSFORM,
        ) as dataset:
            dataset.write(data)
            for index, description in enumerate(descriptions, start=1):
                dataset.set_band_description(index, description)
            if tags:
                dataset.update_tags(**tags)
        buffer.write(memory_file.read())
    return buffer.getvalue()


def _farm_geojson():
    x = [500_040, 500_360, 500_360, 500_040, 500_040]
    y = [1_469_960, 1_469_960, 1_469_640, 1_469_640, 1_469_960]
    longitudes, latitudes = transform(SCENE_CRS, "EPSG:4326", x, y)
    return {
        "type": "Feature",
        "properties": {"name": "Test farm"},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[list(point) for point in zip(longitudes, latitudes)]],
        },
    }


def _request_files(tags=None):
    scene = _tiff_bytes(
        np.full((len(SENTINEL2_INPUT_BANDS), SCENE_HEIGHT, SCENE_WIDTH), 5000, dtype=np.uint16),
        descriptions=SENTINEL2_INPUT_BANDS,
        tags=tags,
    )
    mask = _tiff_bytes(np.full((1, SCENE_HEIGHT, SCENE_WIDTH), 4, dtype=np.uint8))
    metadata = (
        b"<root><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>"
        b'<BOA_ADD_OFFSET band_id="0">0</BOA_ADD_OFFSET></root>'
    )
    return {
        "scene_file": ("scene.tif", scene, "image/tiff"),
        "cloud_mask_file": ("scl.tif", mask, "image/tiff"),
        "farm_boundary_file": (
            "farm.geojson",
            json.dumps(_farm_geojson()).encode("utf-8"),
            "application/geo+json",
        ),
        "metadata_xml_file": ("metadata.xml", metadata, "application/xml"),
    }


def test_sentinel2_scene_endpoint_clips_runs_and_returns_map_statistics(monkeypatch, tmp_path):
    checkpoint = tmp_path / "rf.joblib"
    checkpoint.touch()
    monkeypatch.setattr(
        crop_models,
        "SENTINEL2_CHECKPOINTS",
        {"random_forest": checkpoint},
    )

    def fake_predict_scene(scene, checkpoint_path, *, model_name):
        assert checkpoint_path == checkpoint
        assert model_name == "random_forest"
        assert scene.cloud_mask_applied is True
        assert scene.valid_mask.shape[0] < SCENE_HEIGHT
        assert scene.valid_mask.shape[1] < SCENE_WIDTH
        class_map = np.full(scene.valid_mask.shape, 255, dtype=np.uint8)
        probability_map = np.full((*scene.valid_mask.shape, 3), np.nan, dtype=np.float32)
        rows, columns = np.where(scene.valid_mask)
        for index, (row, column) in enumerate(zip(rows[2:-2], columns[2:-2])):
            class_id = index % 3
            class_map[row, column] = class_id
            probability_map[row, column] = (0.8, 0.1, 0.1)
            probability_map[row, column] = np.roll(probability_map[row, column], class_id)
        return {
            "class_map": class_map,
            "probabilities": probability_map,
            "acreage_by_class": class_acres(class_map, scene.transform, scene.crs),
            "class_mapping": {0: "WW", 1: "WS1", 2: "WS2"},
            "valid_prediction_pixels": int(np.count_nonzero(class_map != 255)),
        }

    monkeypatch.setattr(
        "models.sentinel2.inference.predict_scene.predict_scene",
        fake_predict_scene,
    )
    response = client.post(
        "/api/crop-models/sentinel2/random_forest/predict-scene",
        data={"cloud_type": "SCL"},
        files=_request_files(),
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["model_variant"] == "random_forest"
    assert result["summary"]["valid_prediction_pixels"] > 0
    assert set(result["summary"]["class_counts"]) == {"WW", "WS1", "WS2"}
    assert 0 < result["summary"]["water_stress_percent"] <= 100
    assert result["map_overlay"]["image_data"].startswith("data:image/png;base64,")
    assert result["map_overlay"]["bounds"][0] < result["map_overlay"]["bounds"][2]
    assert result["source"]["band_order"] == [
        band for band in SENTINEL2_INPUT_BANDS if band != "B10"
    ]


def test_sentinel2_scene_endpoint_rejects_synthetic_imagery(monkeypatch, tmp_path):
    checkpoint = tmp_path / "rf.joblib"
    checkpoint.touch()
    monkeypatch.setattr(
        crop_models,
        "SENTINEL2_CHECKPOINTS",
        {"random_forest": checkpoint},
    )

    response = client.post(
        "/api/crop-models/sentinel2/random_forest/predict-scene",
        data={"cloud_type": "SCL"},
        files=_request_files({"SYNTHETIC": "true"}),
    )

    assert response.status_code == 422
    assert "Synthetic" in response.json()["detail"]


def test_sentinel2_scene_endpoint_requires_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(
        crop_models,
        "SENTINEL2_CHECKPOINTS",
        {"random_forest": tmp_path / "missing.joblib"},
    )

    response = client.post(
        "/api/crop-models/sentinel2/random_forest/predict-scene",
        data={"cloud_type": "SCL"},
        files=_request_files(),
    )

    assert response.status_code == 503
    assert "checkpoint" in response.json()["detail"].lower()
