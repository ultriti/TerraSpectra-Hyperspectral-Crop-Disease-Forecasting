import io
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.api.v1.routes import crop_models
from main import app

client = TestClient(app)


def _npy_upload(shape):
    buffer = io.BytesIO()
    np.save(buffer, np.zeros(shape, dtype=np.float32), allow_pickle=False)
    return "sentinel2_patch.npy", buffer.getvalue(), "application/octet-stream"


def test_sentinel2_readiness_is_unavailable_without_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(
        crop_models,
        "SENTINEL2_CHECKPOINTS",
        {name: tmp_path / f"{name}.missing" for name in ("random_forest", "xgboost", "cnn2d")},
    )
    response = client.get("/api/crop-models")
    status = {item["id"]: item for item in response.json()["models"]}
    assert response.status_code == 200
    assert status["sentinel2"]["ready"] is False
    assert all(value is False for value in status["sentinel2"]["model_variants"].values())
    assert "synthetic" in status["sentinel2"]["unavailable_reason"]


def test_sentinel2_patch_route_supports_both_band_shapes(monkeypatch, tmp_path):
    checkpoint = tmp_path / "rf.joblib"
    checkpoint.touch()
    monkeypatch.setattr(
        crop_models,
        "SENTINEL2_CHECKPOINTS",
        {"random_forest": checkpoint, "xgboost": tmp_path / "xgb", "cnn2d": tmp_path / "cnn"},
    )
    from models.sentinel2.inference import predict_patch as prediction_module

    def fake_predict(patch, checkpoint_path, model_name):
        assert patch.shape in {(25, 25, 13), (25, 25, 12)}
        assert checkpoint_path == checkpoint
        assert model_name == "random_forest"
        return {
            "predicted_class": "WW",
            "class_id": 0,
            "probabilities": {"WW": 0.8, "WS1": 0.1, "WS2": 0.1},
        }

    monkeypatch.setattr(prediction_module, "predict_patch", fake_predict)
    for shape in ((25, 25, 13), (25, 25, 12)):
        response = client.post(
            "/api/crop-models/sentinel2/random_forest/predict-patch",
            files={"file": _npy_upload(shape)},
        )
        assert response.status_code == 200
        assert response.json()["task"] == "water_stress_classification"
        assert response.json()["predicted_class"] == "WW"


def test_sentinel2_patch_route_returns_unavailable_without_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(
        crop_models,
        "SENTINEL2_CHECKPOINTS",
        {name: tmp_path / f"{name}.missing" for name in ("random_forest", "xgboost", "cnn2d")},
    )
    response = client.post(
        "/api/crop-models/sentinel2/random_forest/predict-patch",
        files={"file": _npy_upload((25, 25, 12))},
    )
    assert response.status_code == 503
    assert "verified" in response.json()["detail"]
