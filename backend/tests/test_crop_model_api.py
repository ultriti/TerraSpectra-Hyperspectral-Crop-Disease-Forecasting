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


def _npy_upload(shape: tuple[int, int, int]) -> tuple[str, bytes, str]:
    buffer = io.BytesIO()
    np.save(buffer, np.zeros(shape, dtype=np.float32), allow_pickle=False)
    return "patch.npy", buffer.getvalue(), "application/octet-stream"


def test_crop_model_status_marks_untrained_hyperion_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(crop_models, "PEARL_MILLET_CHECKPOINT", tmp_path / "pearl.pth")
    monkeypatch.setattr(crop_models, "HYPERION_CHECKPOINT", tmp_path / "hyperion.pth")

    response = client.get("/api/crop-models")

    assert response.status_code == 200
    status = {item["id"]: item for item in response.json()["models"]}
    assert status["pearl_millet"]["ready"] is False
    assert status["hyperion"]["ready"] is False
    assert "synthetic" in status["hyperion"]["unavailable_reason"]


def test_pearl_millet_route_validates_patch_and_returns_inference(monkeypatch, tmp_path):
    checkpoint = tmp_path / "best_model.pth"
    checkpoint.touch()
    monkeypatch.setattr(crop_models, "PEARL_MILLET_CHECKPOINT", checkpoint)

    from models.pearl_millet.inference import predict as predict_module

    def fake_predict(patch, checkpoint_path):
        assert patch.shape == (25, 25, 282)
        assert checkpoint_path == checkpoint
        return {
            "predicted_class": "WS1",
            "class_id": 1,
            "probabilities": {"WW": 0.1, "WS1": 0.8, "WS2": 0.1},
        }

    monkeypatch.setattr(predict_module, "predict_patch", fake_predict)
    response = client.post(
        "/api/crop-models/pearl-millet/predict-patch",
        files={"file": _npy_upload((25, 25, 282))},
    )

    assert response.status_code == 200
    assert response.json()["model"] == "pearl_millet"
    assert response.json()["predicted_class"] == "WS1"

    invalid = client.post(
        "/api/crop-models/pearl-millet/predict-patch",
        files={"file": _npy_upload((25, 25, 220))},
    )
    assert invalid.status_code == 422


def test_hyperion_route_returns_unavailable_without_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(crop_models, "HYPERION_CHECKPOINT", tmp_path / "missing.pth")

    response = client.post(
        "/api/crop-models/hyperion/predict-patch",
        files={"file": _npy_upload((25, 25, 220))},
    )

    assert response.status_code == 503
    assert "synthetic" in response.json()["detail"]
