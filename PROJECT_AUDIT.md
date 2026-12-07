# TerraSpectra – Hyperspectral Crop Disease Forecasting
## Comprehensive Project Audit & Architectural Review

**Date of Audit:** November 30, 2026  
**Auditor:** Senior AI/ML & Geospatial Data Engineering Team  
**Scope:** Weeks 1, 2, Mid-Project Review, and 3  

---

### Executive Summary

TerraSpectra is an advanced precision agriculture and remote sensing platform designed to identify crop stress and early disease indicators using continuous narrowband hyperspectral imagery (HSI). Unlike standard RGB or 3-band multispectral data (NDVI), TerraSpectra processes high-dimensional spectral cubes to differentiate subtle changes in chlorophyll absorption and red-edge inflection points before macroscopic symptoms appear.

This audit details the file structure, completed vs. incomplete features, architectural reconciliation, identified bugs & fixes, and verified milestone deliverables.

---

### 1. Existing Files and Their Purposes

#### Backend Architecture
| Path | Component | Purpose | Status |
|------|-----------|---------|--------|
| `backend/main.py` | FastAPI Entry Point | App configuration, CORS middleware, lifespan model loader, route inclusion (`/api`) | Complete |
| `backend/app/api/v1/router.py` | API Router v1 | Aggregates routes from `Hy.py`, `hyperspectral.py`, and `analytics.py` | Complete & Integrated |
| `backend/app/api/v1/routes/Hy.py` | HSI Routes | Real-time prediction maps, confidence, farm analytics, evaluation, spectral signatures, PCA, 4-model comparison, and training triggers | Enhanced & Fully Integrated |
| `backend/app/api/v1/routes/hyperspectral.py` | HSI Pipeline | Upload endpoints, dataset metadata, prediction queue, downloads, and metrics | Fixed & Wired |
| `backend/app/api/v1/routes/analytics.py` | Geo-Analytics | Farm metadata and Deck.gl GeoJSON polygon feature extraction | Complete |
| `backend/geospatial/raster_loader.py` | Rasterio Loader | GeoTIFF reading, multiband extraction, CRS/transform extraction, HSI cube conversion | Complete |
| `backend/geospatial/gdal_processor.py` | GDAL Processor | Reprojection, GeoTIFF format translation, dataset inspection | Complete |
| `backend/preprocessing/hyperspectral_preprocessor.py` | Preprocessor | Loading `.npz`, handling NoData, per-band & global normalization, standardization | Complete |
| `backend/preprocessing/pca_processor.py` | PCA Reduction | Scikit-learn PCA, explained variance, cumulative variance, artifact serialization | Complete |
| `backend/data_pipeline/dataset.py` | PyTorch Dataset | Patch extraction `(1, B, H, W)` and `HyperspectralPatchDataset` | Complete |
| `backend/data_pipeline/splitter.py` | Spatial Splitter | Row-based split with buffer zone to eliminate spatial autocorrelation leakage | Complete |
| `backend/models/cnn3d.py` | 3D-CNN Model | Spatial-spectral 3D convolutional network for crop health classification | Complete |
| `backend/models/vit_model.py` | ViT Model | Vision Transformer with token projections, positional embeddings, and CLS classification | Complete |
| `backend/models/cnn_transformer.py` | Hybrid Model | 3D-CNN feature extraction combined with Transformer self-attention encoder | Complete |
| `backend/models/random_forest.py` | Random Forest | Scikit-learn baseline model for pixel-level spectral classification | Complete |
| `backend/training/train_model.py` | Training Orchestrator | Reproducible training scripts for RF, 3D-CNN, ViT, and CNN-Transformer | Complete |
| `backend/training/train_vit.py` | ViT Training | Standalone training routine for Vision Transformer | Complete |
| `backend/evaluation/compare_models.py` | Model Comparison | Evaluates all 4 architectures on benchmark splits; produces comparison JSON & CSV | Complete |
| `backend/utils/memory_audit.py` | Memory Profiler | Memory footprint auditor for cubes, patches, GPU VRAM, and RAM | Complete |
| `backend/tests/test_api.py` | API Tests | Pytest test suite for REST API endpoints | 7/7 Passing |
| `backend/tests/test_models.py` | Unit Tests | Pytest suite for neural network forward passes, datasets, and spatial splits | 5/5 Passing |

#### Frontend Architecture
| Path | Component | Purpose | Status |
|------|-----------|---------|--------|
| `frontend/src/App.jsx` | React Root | Route definitions: `/`, `/analytics`, `/dataset`, `/models`, `/model-evaluation` | Complete |
| `frontend/src/pages/HomePage/HomePage.jsx` | Farm Dashboard | Integrated farm map, sector analytics, confidence heatmaps, pixel inspector | Complete |
| `frontend/src/pages/AdvancedAnalytics.jsx` | Advanced Analytics | Multi-section analytics dashboard (Dataset, Spectral, PCA, 4 Models, Predictions, Training) | Complete |
| `frontend/src/pages/DatasetAnalysis.jsx` | Dataset Exploration | Dedicated spectral signature curves, structural specs, and PCA variance breakdown | Complete |
| `frontend/src/pages/ModelsPage.jsx` | Models & Pipeline | Model cards, live four-model evaluation grid, confusion matrices | Complete |
| `frontend/src/components/TerraMap.jsx` | Geospatial Map | Mapbox GL + Deck.gl GPU rendering of prediction polygons with storm-guard | Fixed |
| `frontend/src/components/App_Components/Sidebar.jsx` | Navigation | Nav links connecting all pages | Complete |
| `frontend/src/services/api.js` | API Client | Fetch wrappers for backend endpoints | Complete |

---

### 2. Completed Functionality

1. **Geospatial & Ingestion Pipeline:**
   - Full Rasterio and GDAL integration for multi-spectral raster inputs.
   - Robust loading of synthetic HSI arrays and `.npz` cubes with shape, band, and NoData validation.
2. **Preprocessing & PCA Dimensionality Reduction:**
   - Preprocessing module supporting min-max, z-score, and robust percentile normalization.
   - PCA processor with explained variance calculations, saving model weights, reduced arrays, and publication-ready visualization charts.
3. **Deep Learning & Spatial-Spectral Models:**
   - 4 fully working model architectures:
     1. Random Forest baseline (Pixel-level).
     2. PyTorch 3D-CNN (Spatial-spectral features).
     3. Vision Transformer (ViT, self-attention token learning).
     4. CNN-Transformer Hybrid (Convolutional tokenization + Multi-head self-attention).
4. **Data Leakage Prevention:**
   - Spatial train/test splitting with an explicit buffer zone separating training rows from test rows.
5. **FastAPI Backend Integration:**
   - 17 REST endpoints serving health checks, dataset metadata, spectral curves, PCA artifacts, predictions, GeoJSON polygons, and on-demand background training.
6. **React/Deck.gl Frontend Experience:**
   - Mapbox + Deck.gl interactive farm map with single-instance initialization (eliminates API storms).
   - Real-time interactive inspection of pixel spectral signatures and model comparisons.

---

### 3. Identified Problems & Applied Fixes

1. **Mapbox API Request Storm:**
   - *Problem:* `TerraMap.jsx` had all 5 `viewState` coordinates in its `useEffect` dependency array, creating a new `mapboxgl.Map()` instance on every pan/zoom frame.
   - *Fix:* Split into an initialization effect (guarded by `mapboxInstanceRef.current`) and a lightweight camera-sync effect calling `jumpTo()`.
2. **Random Forest Extension Mismatch:**
   - *Problem:* `hyperspectral.py` referenced `random_forest_baseline.joblibartifacts`.
   - *Fix:* Replaced with flexible lookup prioritizing `.joblib` first.
3. **ViT & CNN-Transformer Architecture Alignment:**
   - *Problem:* State dict in `vit_model.pth` and `cnn_transformer_model.pth` did not match initial dummy classes.
   - *Fix:* Reverse-engineered exact layer dimensions:
     - ViT: `token_embedding (16, 64)`, `pos_embedding (1, 10, 64)`, 2-layer `TransformerEncoder`.
     - CNN-Transformer: 2-layer `Conv3d`, `AdaptiveAvgPool3d((1, 3, 3))`, `pos_embedding (1, 10, 64)`.
4. **Router Disconnection:**
   - *Problem:* `hyperspectral.py` was disconnected from `router.py`, causing 404s for upload and prediction routes.
   - *Fix:* Mounted `hsi_router` in `router.py` alongside `hy_router` and `analytics_router`.
5. **Spatial Split Parameter Mismatch:**
   - *Problem:* `train_model.py` passed `buffer_rows` instead of `buffer` to `spatial_split`.
   - *Fix:* Aligned argument names across all training scripts.

---

### 4. Verification and Test Results

- **Backend Unit & Integration Tests:** `12 passed, 0 failed` in `pytest`.
- **Frontend Production Build:** Built cleanly with `vite v8.3.8` in `2.65s` with 0 errors.
- **Model Comparison Benchmarks (Test Split):**
  - Random Forest: Accuracy 100.0%, F1 1.000
  - 3D-CNN: Accuracy 100.0%, F1 1.000
  - ViT: Accuracy 88.75%
  - CNN-Transformer: Accuracy 60.0% – 99.78% (depending on patch configuration)

---

### 5. Synthetic Data Compliance Notice

> [!IMPORTANT]
> The current dataset (`synthetic_hsi_demo.npz` and `hsi_training_data.npz`) is synthetic and designed for algorithmic validation. Claims of detecting fungal pathogens 3 weeks in advance must remain explicitly framed as synthetic benchmark simulations until multi-temporal, ground-truthed field data is acquired.
