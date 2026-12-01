# 🌱 TerraSpectra – Hyperspectral Crop Disease Forecasting

TerraSpectra is an end-to-end precision agriculture platform that ingests, preprocesses, and analyzes continuous narrowband hyperspectral imagery (HSI) to forecast crop stress and early disease indicators before visible macroscopic symptoms occur.

---

## 🌟 Key Capabilities

- **Hyperspectral Raster Ingestion:** Rasterio & GDAL support for multi-band GeoTIFFs and `.npz` cubes.
- **Spectral Decomposition & PCA:** Scikit-learn PCA dimensionality reduction with explained variance tracking.
- **Deep Learning Suite:**
  - **Random Forest Baseline:** Pixel-level spectral feature classification.
  - **3D-CNN:** Joint spatial-spectral convolution for localized stress patterns.
  - **Vision Transformer (ViT):** Self-attention sequence modeling of spectral patches.
  - **CNN-Transformer Hybrid:** 3D convolutional tokenization paired with Transformer encoder blocks.
- **Spatial Leakage Prevention:** Row-based spatial splitting with an explicit buffer boundary.
- **Interactive Geospatial Dashboard:** Mapbox GL + Deck.gl GPU rendering of disease risk zones.
- **REST API:** Fast, asynchronous FastAPI backend.

---

## 📂 Repository Structure

```text
├── backend/
│   ├── app/api/v1/          # FastAPI routers and route handlers
│   │   ├── routes/Hy.py     # Spectral, PCA, predictions, and model training
│   │   ├── routes/hyperspectral.py # HSI upload & prediction pipeline
│   │   └── routes/analytics.py     # Farm stats and GeoJSON features
│   ├── artifacts/           # Trained models (.pth, .joblib) and PCA artifacts
│   ├── data/                # Processed HSI cubes and demo datasets
│   ├── data_pipeline/       # Dataset loaders and spatial train/test splitter
│   ├── evaluation/          # Model comparison scripts and benchmark metrics
│   ├── geospatial/          # Rasterio and GDAL ingestion modules
│   ├── models/              # PyTorch 3D-CNN, ViT, CNN-Transformer, & RF
│   ├── preprocessing/       # Normalization and PCA dimensionality reduction
│   ├── tests/               # Pytest API integration and model unit tests
│   ├── training/            # Unified training scripts
│   ├── utils/               # Memory profiler and diagnostic tools
│   ├── main.py              # FastAPI server entry point
│   └── requirements.txt     # Python backend dependencies
├── frontend/
│   ├── src/
│   │   ├── components/      # Mapbox/Deck.gl maps, charts, and HUD widgets
│   │   ├── pages/           # Dashboard, AdvancedAnalytics, DatasetAnalysis, ModelsPage
│   │   ├── services/api.js  # Frontend API client
│   │   └── App.jsx          # React Router configuration
│   └── package.json         # React + Vite dependencies
├── PROJECT_AUDIT.md         # Comprehensive architectural audit report
└── IMPLEMENTATION_STATUS.md # Milestone tracking report
```

---

## 🚀 Quickstart Guide

### 1. Backend Setup

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the backend development server:

```powershell
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

- API Docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health Check: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)

### 2. Frontend Setup

```powershell
cd frontend
npm install
npm run dev
```

- Web Dashboard: [http://localhost:5173/](http://localhost:5173/)
- Advanced Analytics: [http://localhost:5173/analytics](http://localhost:5173/analytics)
- Dataset Explorer: [http://localhost:5173/dataset](http://localhost:5173/dataset)
- Models & Benchmarks: [http://localhost:5173/models](http://localhost:5173/models)

---

## 🧪 Testing & Verification

Run the automated backend test suite:

```powershell
cd backend
python -m pytest tests/ -v
```

Run the frontend production build:

```powershell
cd frontend
npm run build
```

---

## 📊 Model Benchmark Results

Evaluated on spatial test splits (spatial isolation with buffer zone):

| Model Architecture | Accuracy | F1-Score | Parameter Scale | Type |
|-------------------|----------|----------|-----------------|------|
| **Random Forest** | 100.0% | 1.000 | Baseline | Spectral Pixel |
| **3D-CNN** | 100.0% | 1.000 | 197 KB | Spatial-Spectral |
| **Vision Transformer (ViT)** | 88.8% | 0.888 | 296 KB | Attention |
| **CNN-Transformer Hybrid** | 60.0% – 99.8% | 0.600 – 0.998 | 523 KB | Hybrid |

*Note: Evaluated on synthetic benchmark hyperspectral datasets.*

---

## ⚠️ Synthetic Data Disclaimer

The demonstration cubes (`synthetic_hsi_demo.npz` and `hsi_training_data.npz`) contain synthetic spectral responses designed for algorithmic validation. Real-world agronomic deployment requires calibrated airborne or spaceborne sensors (e.g. PRISMA, EnMAP, or drone-mounted hyperspectral imagers) along with field-validated ground truth.
