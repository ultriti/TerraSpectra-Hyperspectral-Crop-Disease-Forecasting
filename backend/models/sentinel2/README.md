# Sentinel-2 water-stress classification

This package is a separate multispectral model under `backend/models/sentinel2/`. It classifies water-stress labels (`WW`, `WS1`, `WS2`); it is not a fungal-disease detector. It includes a Random Forest, XGBoost, and 2D-CNN baseline, Sentinel-2 L2A preparation, scene/date/field matching, spatial splits, metrics, and patch/tiled-scene inference.

## Local dataset inspection and limitation

The configured local dataset is `notebook/TerraSpectra_Datasets/`. Inspection found:

- `sentinel2_X.npy`: 3,000 patches of shape `(25, 25, 13)`, finite `float32`.
- `sentinel2_y.npy`: 3,000 labels, balanced across IDs 0, 1, and 2.
- Band order: B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12. Model input excludes B10.
- `Metadata/band_information.csv` supplies the band-name/wavelength table, but its FWHM column is explicitly simulated. The example raster is tagged 10 m for every band; that is not native Sentinel-2 resolution metadata.
- `sentinel2_metadata.csv`: 3,000 rows and 46 observation dates, but no scene ID or satellite acquisition date.
- `ground_truth.csv` and `synthetic_field_boundaries.geojson` have no scene/acquisition match keys and are explicitly marked synthetic.
- The only example GeoTIFF is a 25×25 synthetic demo tagged `SYNTHETIC=TRUE` and `NOT_REAL_IMAGERY=TRUE`; its extent contains only one metadata point. It is not a satellite scene.

Therefore the included local labels are not suitable for scientific supervised training or agronomic claims. The default configuration blocks training. Do not change the provenance flags to bypass the guard; only use them after independently verifying real source imagery, field boundaries, and labels.

Inspect the configured assets and write a JSON report from the `backend/` directory:

```powershell
python -m models.sentinel2.data.dataset_inspector `
  --config models/sentinel2/configs/sentinel2.yaml `
  --output models/sentinel2/outputs/metrics/dataset_inspection.json
```

## Setup

From the repository root:

```powershell
python -m pip install -r backend/requirements.txt
```

Use Python 3.10 or newer.

Rasterio uses GDAL through its binary wheel; do not separately `pip install GDAL`. Use the same supported Python environment for Rasterio and GeoPandas on Windows.

## Real data preparation

Use georeferenced Sentinel-2 L2A products and independently sourced field labels. The label table must contain:

`scene_id`, `acquisition_date`, `field_id`, `stress_label`, `longitude`, and `latitude`.

The field-boundary vector file must contain valid polygons with `field_id`. Observations are matched on the exact scene ID and acquisition date, checked against their field polygons, projected to the image CRS, and rejected if out of scene. A patch is retained only when it meets both clear-pixel and field-coverage thresholds.

Create a JSON scene manifest. It may point to a described multiband GeoTIFF stack or to individual Sentinel-2 band files:

```json
{
  "scenes": [
    {
      "scene_id": "S2A_MSIL2A_example",
      "acquisition_date": "2025-05-14",
      "band_paths": {
        "B02": "data/raw/example/B02.jp2",
        "B03": "data/raw/example/B03.jp2",
        "B04": "data/raw/example/B04.jp2",
        "B05": "data/raw/example/B05.jp2",
        "B06": "data/raw/example/B06.jp2",
        "B07": "data/raw/example/B07.jp2",
        "B08": "data/raw/example/B08.jp2",
        "B8A": "data/raw/example/B8A.jp2",
        "B09": "data/raw/example/B09.jp2",
        "B11": "data/raw/example/B11.jp2",
        "B12": "data/raw/example/B12.jp2",
        "B01": "data/raw/example/B01.jp2"
      },
      "metadata_xml": "data/raw/example/MTD_MSIL2A.xml",
      "cloud_mask_path": "data/raw/example/SCL.jp2",
      "cloud_type": "SCL"
    }
  ]
}
```

Paths are resolved from the repository root. Individual continuous reflectance bands are aligned to the B05 grid using bilinear resampling; SCL/QA60 masks use nearest-neighbor resampling. The L2A XML reader uses `BOA_QUANTIFICATION_VALUE` and per-band `BOA_ADD_OFFSET` when supplied. For already-scaled reflectance (0–1), set `reflectance_scale_factor: 1.0` and omit the XML. B10 is excluded by default. Required band descriptions are checked; the loader does not infer a missing band order.

Before preparing real imagery, update the config to `dataset.synthetic_data: false` and set `dataset.ground_truth_verified: true` only after verifying the source labels. Then, from `backend/`:

```powershell
python -m models.sentinel2.data.prepare_dataset `
  --config models/sentinel2/configs/sentinel2.yaml `
  --manifest path\to\scenes.json `
  --confirm-verified-ground-truth
```

Prepared patches and provenance are written under the configured ignored `outputs/` directory. The preparation command also rejects synthetic scene/field-boundary tags and requires exact scene/date keys.

## Training and evaluation

From `backend/`:

```powershell
python -m models.sentinel2.training.train `
  --config models/sentinel2/configs/sentinel2.yaml
```

Training creates spatial-block/field-group train, validation, and test splits; the standardizer is fitted on training pixels only. RF and XGBoost use patch statistics (mean, standard deviation, and 10th/50th/90th percentiles). The CNN consumes the spectral channels and configured indices. Validation controls CNN early stopping; the test set is used only for final evaluation. Metrics include accuracy, per-class precision/recall/F1, macro/weighted F1, and confusion matrices.

No model is trained when the provenance guard fails. Checkpoints, splits, normalization statistics, reports, plots, and test predictions go to `outputs/` and are excluded from source control.

## Inference and backend

The patch API accepts `.npy` arrays in `(25,25,13)` documented full order or `(25,25,12)` selected-band order:

```text
GET  /api/crop-models
POST /api/crop-models/sentinel2/{random_forest|xgboost|cnn2d}/predict-patch
POST /api/crop-models/sentinel2/{random_forest|xgboost|cnn2d}/predict-scene
```

Use multipart form field `file`. API inference returns HTTP 503 until the selected checkpoint exists. Configure checkpoint paths with `TERRASPECTRA_SENTINEL2_RF_CHECKPOINT`, `TERRASPECTRA_SENTINEL2_XGBOOST_CHECKPOINT`, and `TERRASPECTRA_SENTINEL2_CNN_CHECKPOINT`. There is no synthetic-weight fallback.

The scene endpoint accepts multipart fields `scene_file`, `cloud_mask_file`, `farm_boundary_file`, `metadata_xml_file`, and `cloud_type`. The scene must be one georeferenced, 20 m stacked GeoTIFF with named B01–B12 bands (with or without B10); the cloud mask must be SCL or QA60; the boundary must be one WGS84 GeoJSON Polygon or MultiPolygon; and the XML must be the matching L2A product metadata. The backend clips the raster to the chosen farm, applies the cloud mask and metadata quantification/offsets, runs the checkpoint, and returns a class-colored PNG overlay with geographic bounds plus pixel, confidence, stress-share, and class-acreage statistics. Inputs are temporary and are removed after the response. Scene uploads are limited to 256 MiB, and clipped farm rasters to 2,000,000 pixels.

The Python `predict_scene` interface performs tiled pixel-centered inference on a `Sentinel2Scene`, masks cloud/nodata pixels, can write class/probability GeoTIFFs, and estimates class acreage only for projected metre-based CRS grids. The HTTP scene endpoint returns HTTP 503 until a trained checkpoint exists. Do not treat basemap imagery as model input or use the existing synthetic demo labels to train weights.

## Limitations

- The existing local Sentinel-2 assets are demonstration data, not satellite measurements or verified agronomic ground truth.
- `WW`, `WS1`, and `WS2` are water-stress labels only; they say nothing about fungal disease.
- Scene/date matching is exact; records without those keys are rejected.
- Field and spatial-block separation is required to reduce leakage. If projected coordinates are unavailable, the splitter falls back to field IDs and emits a warning.
- A 25×25 patch at 20 m spans about 500 m. The field-coverage threshold is configurable and should be validated against actual plot sizes before training.
- No accuracy, model weights, or scientific performance is claimed for the local data.
