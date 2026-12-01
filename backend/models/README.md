# Hyperspectral model packages

The backend keeps the two hyperspectral models isolated under `models/`:

- `pearl_millet/` — UAV water-stress classes `WW`, `WS1`, `WS2`; input patches are `(25, 25, 282)`.
- `hyperion/` — Hyperion spectral classification; input patches are `(25, 25, 220)`.

The existing top-level `backend/models/*.py` model files and disease-analysis routes are unchanged. Each new model subpackage owns its data, model, training, inference, configuration, and output code, preventing the previous generic `src` import collision.

## Setup and training

From the repository root, install the backend dependencies:

```powershell
python -m pip install -r backend/requirements.txt
```

Train or inspect the local datasets from the backend directory:

```powershell
Set-Location backend
python -m models.pearl_millet.training.train
python -m models.hyperion.data.inspect
python -m models.hyperion.training.train
```

Pearl Millet uses the existing local UAV dataset paths and writes artifacts under `models/pearl_millet/outputs/`. Its checkpoint is included if present at `outputs/checkpoints/best_model.pth`. Reconcile the dataset provenance discrepancy in workspace metadata before publishing performance claims.

The local Hyperion dataset documentation and GeoTIFF tags identify the samples as synthetic; the ground-truth table does not provide verified scene/date matching. Its default training configuration therefore rejects supervised training. No valid Hyperion model weights or scientific metrics are currently available. Do not use the synthetic-demo option for agronomic predictions.

Hyperion GeoTIFF inspection and full-scene inference also require Rasterio; it remains an optional backend dependency on Windows because GDAL packaging varies by environment. Install a compatible Rasterio build if those geospatial commands are needed.

## FastAPI patch predictions

Start the backend from `backend/`:

```powershell
python -m uvicorn main:app --reload
```

Check model readiness:

```http
GET /api/crop-models
```

Send a single `float` NumPy `.npy` patch as multipart form field `file`:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/crop-models/pearl-millet/predict-patch `
  -F "file=@patch.npy;type=application/octet-stream"
```

The route validates the NPY header and exact `(25, 25, 282)` shape, then applies the checkpoint's saved normalization and returns the predicted class and probabilities. Hyperion uses `/api/crop-models/hyperion/predict-patch` and requires `(25, 25, 220)`; it returns HTTP 503 until a valid checkpoint is installed. No samples or weights are fabricated as fallbacks.

Checkpoint locations can be overridden with `TERRASPECTRA_PEARL_MILLET_CHECKPOINT` and `TERRASPECTRA_HYPERION_CHECKPOINT`. All training and prediction code remains model-specific; the existing disease-model APIs are not repurposed for these water-stress/hyperspectral tasks.
