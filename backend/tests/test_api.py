"""
TerraSpectra – API Integration Test Suite
==========================================
Tests the core REST endpoints of the FastAPI backend.
"""

import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from main import app

client = TestClient(app)


def test_root():
    """Verify system health and metadata."""
    res = client.get("/")
    assert res.status_code == 200
    data = res.json()
    assert "TerraSpectra" in data["service"]
    assert data["status"] == "online"


def test_dataset_info():
    """Verify dataset metadata endpoint."""
    res = client.get("/api/dataset/info")
    assert res.status_code == 200
    data = res.json()
    assert "spatial_shape" in data
    assert "spectral_bands" in data
    assert data["validation_status"] == "Valid"


def test_spectral_signature():
    """Verify spectral signature extraction for healthy and stressed crops."""
    res = client.get("/api/spectral/signature")
    assert res.status_code == 200
    data = res.json()
    assert "wavelengths" in data
    assert "healthy" in data
    assert "stressed" in data
    assert len(data["wavelengths"]) == len(data["healthy"]) == len(data["stressed"])


def test_pca_metadata():
    """Verify PCA explained variance metadata."""
    res = client.get("/api/pca/metadata")
    assert res.status_code == 200
    data = res.json()
    assert "n_components" in data
    assert "explained_variance" in data
    assert "cumulative_variance" in data
    assert data["n_components"] > 0


def test_models_comparison():
    """Verify model comparison results."""
    res = client.get("/api/models/comparison")
    assert res.status_code == 200
    data = res.json()
    assert "models" in data
    models = data["models"]
    assert "Random Forest" in models
    assert "3D-CNN" in models
    assert "ViT" in models
    assert "CNN-Transformer" in models


def test_predictions_endpoints():
    """Verify prediction retrieval."""
    res = client.get("/api/predictions")
    if res.status_code == 200:
        data = res.json()
        assert "prediction_map" in data
        assert "confidence_map" in data


def test_geo_predictions():
    """Verify GeoJSON predictions for Deck.gl / Mapbox."""
    res = client.get("/api/geo-predictions")
    assert res.status_code == 200
    data = res.json()
    assert data.get("type") == "FeatureCollection"
    assert "features" in data


def test_map_capture_and_analyze():
    """Verify Mapbox region image capture, saving, and vegetation analysis."""
    import io
    import json
    from PIL import Image

    img = Image.new("RGB", (64, 64), color=(34, 150, 48))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    res = client.post(
        "/api/map/capture-analyze",
        files={"image": ("test_region.png", buf, "image/png")},
        data={
            "bbox": json.dumps([77.5200, 13.2910, 77.5260, 13.2970]),
            "area_name": "Pytest Farm Sector",
            "source": "mapbox_static_api",
            "zoom": "16.0",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert "capture_id" in data
    assert data["area_acres"] > 0
    assert data["summary"]["healthy_percent"] > 50.0
    assert data["geojson_predictions"]["type"] == "FeatureCollection"
    assert len(data["geojson_predictions"]["features"]) == 144

    # Verify saved image is retrievable
    img_res = client.get(data["image_url"])
    assert img_res.status_code == 200
    assert img_res.headers["content-type"] == "image/png"


def test_predict_plant_health():
    """Verify Keras plant disease prediction endpoint with an uploaded RGB leaf image."""
    import io
    from PIL import Image

    img = Image.new("RGB", (256, 256), color=(34, 150, 48))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    res = client.post(
        "/predict_plant_health",
        files={"image": ("leaf_sample.png", buf, "image/png")},
    )
    assert res.status_code == 200
    data = res.json()
    assert "prediction" in data
    assert "desease_name" in data
    assert "confidence" in data
    assert 0.0 <= data["confidence"] <= 100.0
    assert "recommendation" in data
    assert len(data["top_predictions"]) == 3


def test_tiled_prediction_and_stitching():
    """Verify Week 4 spatial tiling & stitching inference endpoint."""
    res = client.post("/api/predict/tiled?tile_size=32&overlap=4")
    assert res.status_code == 200
    data = res.json()
    assert data["tiles_processed"] > 1
    assert data["tile_size"] == 32
    assert data["overlap"] == 4
    assert data["total_pixels"] == data["cube_shape"][0] * data["cube_shape"][1]


def test_spectral_health_timeline():
    """Verify Week 4 historical spectral health timeline endpoint."""
    res = client.get("/api/timeline/spectral-health")
    assert res.status_code == 200
    data = res.json()
    assert len(data["timeline"]) == 6
    assert data["timeline"][0]["geojson"]["type"] == "FeatureCollection"
