"""
TerraSpectra – Analytics & Geo-Prediction Endpoints
=====================================================
GET /api/analytics        – farm-level stats + model metrics
GET /api/geo-predictions  – GeoJSON overlay for Deck.gl map
"""

import json
import datetime
import random
from pathlib import Path

import numpy as np
from fastapi import APIRouter

router = APIRouter(tags=["Analytics"])

BASE_DIR   = Path(__file__).resolve().parents[4]   # backend/
OUTPUT_DIR = BASE_DIR / "data" / "output"
EVAL_DIR   = BASE_DIR / "evaluation"


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/analytics
# ══════════════════════════════════════════════════════════════════════════════
@router.get("/analytics")
def get_analytics():
    """Returns farm-level analytics and model metrics."""

    result = {
        "farm_id":           "doddaballapura-block-a",
        "farm_name":         "Doddaballapura Wheat Farm – Block A",
        "location":          "Doddaballapura Taluk, Bangalore Rural, Karnataka",
        "coordinates":       {"latitude": 13.2940, "longitude": 77.5230},
        "area_acres":        20.4,
        "crop_type":         "Wheat (Triticum aestivum) + Ragi",
        "monitoring_status": "Active – Hyperspectral Analysis",
        "last_updated":      datetime.datetime.utcnow().isoformat() + "Z",
        "dataset_info": {
            "name":             "TerraSpectra Synthetic HSI",
            "shape":            "100×100×30",
            "bands":            30,
            "wavelength_range": "450–950 nm",
            "classes":          ["Healthy (0)", "Stressed (1)"],
        },
    }

    # ── Prediction summary from saved maps ────────────────────────────────
    pred_path = OUTPUT_DIR / "prediction_map.npy"
    conf_path = OUTPUT_DIR / "confidence_map.npy"

    if pred_path.exists() and conf_path.exists():
        try:
            pred_map = np.load(pred_path)
            conf_map = np.load(conf_path)
            total    = int(pred_map.size)
            healthy  = int(np.sum(pred_map == 0))
            stressed = int(np.sum(pred_map == 1))
            stress_pct = round(stressed / total * 100, 2) if total > 0 else 0.0
            result["prediction_summary"] = {
                "total_pixels":        total,
                "healthy_pixels":      healthy,
                "stressed_pixels":     stressed,
                "stress_percentage":   stress_pct,
                "mean_confidence":     round(float(np.mean(conf_map)), 4),
                "max_stress_confidence": round(float(np.max(conf_map)), 4),
            }
            result["health_index"] = round(healthy / total * 100, 1) if total > 0 else 100.0
            result["risk_level"] = (
                "HIGH"     if stress_pct > 40 else
                "MODERATE" if stress_pct > 20 else
                "LOW"
            )
        except Exception as exc:
            result["prediction_summary"] = {"error": str(exc)}
            result["health_index"] = 70.7
            result["risk_level"]   = "MODERATE"
    else:
        # Mock values for demo when no prediction files exist yet
        result["prediction_summary"] = {
            "total_pixels":        1024,
            "healthy_pixels":      724,
            "stressed_pixels":     300,
            "stress_percentage":   29.3,
            "mean_confidence":     0.72,
            "max_stress_confidence": 0.95,
        }
        result["health_index"] = 70.7
        result["risk_level"]   = "MODERATE"

    # ── Model metrics from training JSON ──────────────────────────────────
    metrics_file = EVAL_DIR / "training_metrics.json"
    if metrics_file.exists():
        try:
            with open(metrics_file) as f:
                mdata = json.load(f)
            result["model_metrics"] = mdata.get("final_metrics", {})
            tl = mdata.get("train_loss", [None])
            vl = mdata.get("val_loss",   [None])
            result["training_history"] = {
                "epochs":           len(mdata.get("train_loss", [])),
                "final_train_loss": tl[-1] if tl else None,
                "final_val_loss":   vl[-1] if vl else None,
            }
        except Exception:
            result["model_metrics"]    = {}
            result["training_history"] = None
    else:
        result["model_metrics"]    = {}
        result["training_history"] = None

    return result


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/geo-predictions
# ══════════════════════════════════════════════════════════════════════════════
@router.get("/geo-predictions")
def get_geo_predictions():
    """Returns crop-health predictions as a GeoJSON FeatureCollection."""

    # 1. Prefer the pre-generated file (created by train_3dcnn.py)
    geo_path = OUTPUT_DIR / "geo_predictions.json"
    if geo_path.exists():
        try:
            with open(geo_path) as f:
                return json.load(f)
        except Exception:
            pass

    # 2. Derive from prediction_map.npy if it exists
    pred_path = OUTPUT_DIR / "prediction_map.npy"
    conf_path = OUTPUT_DIR / "confidence_map.npy"
    if pred_path.exists() and conf_path.exists():
        pred_map = np.load(pred_path)
        conf_map = np.load(conf_path)
        H, W     = pred_map.shape
        LAT_N, LAT_S = 13.2840, 13.2800
        LON_W, LON_E = 77.5200, 77.5250
        features = []
        step = max(1, H // 20)
        for r in range(0, H, step):
            for c in range(0, W, step):
                lat = LAT_N - (r / (H - 1)) * (LAT_N - LAT_S)
                lon = LON_W + (c / (W - 1)) * (LON_E - LON_W)
                cls = int(pred_map[r, c])
                prob = float(conf_map[r, c])
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "Point",
                                 "coordinates": [round(lon, 6), round(lat, 6)]},
                    "properties": {
                        "class":       cls,
                        "label":       "Stressed" if cls == 1 else "Healthy",
                        "probability": round(prob, 3),
                        "row": r, "col": c,
                    },
                })
        return {"type": "FeatureCollection", "features": features}

    # 3. Fully synthetic fallback (200 mock points matching real farm bbox)
    # Farm: Doddaballapura Taluk, Bangalore Rural, Karnataka
    LAT_N, LAT_S = 13.2970, 13.2910
    LON_W, LON_E = 77.5195, 77.5262
    rng = random.Random(42)
    features = []
    for row in range(10):
        for col in range(20):
            lat = LAT_N - (row / 9)  * (LAT_N - LAT_S)
            lon = LON_W + (col / 19) * (LON_E - LON_W)
            # Stress cluster in SE quadrant (col>=12, row>=6) → Sector D
            is_stressed = col >= 12 and row >= 6
            cls  = 1 if is_stressed else 0
            prob = round(0.65 + row * 0.02 + rng.uniform(0, 0.05), 3) if is_stressed \
                   else round(0.10 + row * 0.03 + rng.uniform(0, 0.04), 3)
            prob = min(0.98, max(0.02, prob))
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point",
                             "coordinates": [round(lon, 6), round(lat, 6)]},
                "properties": {
                    "class":       cls,
                    "label":       "Stressed" if cls == 1 else "Healthy",
                    "probability": prob,
                    "row": row, "col": col,
                },
            })
    return {"type": "FeatureCollection", "features": features}


# ══════════════════════════════════════════════════════════════════════════════
# POST /api/predict/tiled  (Week 4: Spatial Tiling & Stitching Inference)
# ══════════════════════════════════════════════════════════════════════════════
@router.post("/predict/tiled")
def predict_tiled_scene(tile_size: int = 32, overlap: int = 4, total_acres: float = 1000.0):
    """
    Slice a hyperspectral cube into overlapping tiles, run per-tile spectral
    stress inference, and stitch the probability/prediction maps back together.
    """
    from geospatial.tiling import run_tiled_inference

    cube_path = BASE_DIR / "data" / "processed" / "hsi_cube.npy"
    if cube_path.exists():
        cube = np.load(cube_path)
    else:
        rng = np.random.default_rng(42)
        cube = rng.normal(loc=0.45, scale=0.05, size=(100, 100, 30)).astype(np.float32)
        # Inject subtle pre-symptomatic chlorophyll/NIR stress hotspot
        cube[60:88, 62:92, 18:] -= 0.16

    def _tile_spectral_infer(tile_cube: np.ndarray) -> np.ndarray:
        # Normalized red-edge vs NIR stress score per pixel inside tile
        red_band = np.mean(tile_cube[:, :, 8:14], axis=-1)
        nir_band = np.mean(tile_cube[:, :, 18:], axis=-1)
        ndvi_proxy = (nir_band - red_band) / (np.abs(nir_band) + np.abs(red_band) + 1e-5)
        stress_prob = np.clip(0.55 - ndvi_proxy * 1.4, 0.02, 0.98)
        return stress_prob.astype(np.float32)

    result = run_tiled_inference(
        cube=cube,
        tile_infer_fn=_tile_spectral_infer,
        tile_size=max(8, min(tile_size, 64)),
        overlap=max(1, min(overlap, 16)),
    )

    pred_map = result["prediction_map"]
    conf_map = result["confidence_map"]
    total_px = int(pred_map.size)
    stressed_px = int(np.sum(pred_map == 1))
    healthy_px = total_px - stressed_px
    stressed_pct = round((stressed_px / max(total_px, 1)) * 100.0, 2)
    healthy_pct = round(100.0 - stressed_pct, 2)

    return {
        "cube_shape": result["cube_shape"],
        "tile_size": result["tile_size"],
        "overlap": result["overlap"],
        "tiles_processed": result["tiles_processed"],
        "total_pixels": total_px,
        "healthy_pixels": healthy_px,
        "stressed_pixels": stressed_px,
        "healthy_percent": healthy_pct,
        "stressed_percent": stressed_pct,
        "stressed_acres": round(total_acres * (stressed_pct / 100.0), 2),
        "mean_confidence": round(float(np.mean(conf_map)), 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# GET /api/timeline/spectral-health  (Week 4: Historical Progression Timeline)
# ══════════════════════════════════════════════════════════════════════════════
@router.get("/timeline/spectral-health")
def get_spectral_health_timeline():
    """
    Returns multi-week historical progression & 3-week pre-symptomatic forecast
    of crop spectral health with GeoJSON overlays for the timeline slider.
    """
    LAT_N, LAT_S = 13.2970, 13.2910
    LON_W, LON_E = 77.5195, 77.5262

    stages = [
        {
            "index": 0,
            "week_offset": -4,
            "date_label": "Week -4 (Baseline)",
            "ndvi_mean": 0.79,
            "red_edge_shift_nm": 0.4,
            "chlorophyll_index": 0.86,
            "stressed_acres": 0.8,
            "healthy_pct": 96.1,
            "moderate_pct": 3.1,
            "stressed_pct": 0.8,
            "chemical_anomaly": "None detected",
            "alert_level": "OPTIMAL",
            "hotspot_radius": 0.08,
        },
        {
            "index": 1,
            "week_offset": -3,
            "date_label": "Week -3 (Early Cellular Shift)",
            "ndvi_mean": 0.76,
            "red_edge_shift_nm": 1.8,
            "chlorophyll_index": 0.81,
            "stressed_acres": 2.4,
            "healthy_pct": 89.5,
            "moderate_pct": 7.8,
            "stressed_pct": 2.7,
            "chemical_anomaly": "Minor NIR 720nm reflectance dip in Sector D",
            "alert_level": "WATCH",
            "hotspot_radius": 0.16,
        },
        {
            "index": 2,
            "week_offset": -2,
            "date_label": "Week -2 (Pre-Symptomatic)",
            "ndvi_mean": 0.72,
            "red_edge_shift_nm": 3.5,
            "chlorophyll_index": 0.74,
            "stressed_acres": 5.1,
            "healthy_pct": 81.2,
            "moderate_pct": 12.6,
            "stressed_pct": 6.2,
            "chemical_anomaly": "Chlorophyll-a absorption drop (680–705 nm)",
            "alert_level": "WARNING",
            "hotspot_radius": 0.24,
        },
        {
            "index": 3,
            "week_offset": -1,
            "date_label": "Week -1 (Canopy Moisture Stress)",
            "ndvi_mean": 0.68,
            "red_edge_shift_nm": 5.2,
            "chlorophyll_index": 0.67,
            "stressed_acres": 8.9,
            "healthy_pct": 74.0,
            "moderate_pct": 15.3,
            "stressed_pct": 10.7,
            "chemical_anomaly": "SWIR 1650nm water-band stress + blight signature",
            "alert_level": "HIGH",
            "hotspot_radius": 0.32,
        },
        {
            "index": 4,
            "week_offset": 0,
            "date_label": "Current (Week 0)",
            "ndvi_mean": 0.65,
            "red_edge_shift_nm": 6.8,
            "chlorophyll_index": 0.62,
            "stressed_acres": 12.6,
            "healthy_pct": 68.4,
            "moderate_pct": 17.1,
            "stressed_pct": 14.5,
            "chemical_anomaly": "Active fungal blight risk zone in SE Sector D",
            "alert_level": "CRITICAL",
            "hotspot_radius": 0.38,
        },
        {
            "index": 5,
            "week_offset": 3,
            "date_label": "Forecast (+3 Weeks Unchecked)",
            "ndvi_mean": 0.56,
            "red_edge_shift_nm": 9.4,
            "chlorophyll_index": 0.51,
            "stressed_acres": 21.8,
            "healthy_pct": 54.0,
            "moderate_pct": 21.5,
            "stressed_pct": 24.5,
            "chemical_anomaly": "Projected visible foliar chlorosis if untreated",
            "alert_level": "CRITICAL",
            "hotspot_radius": 0.50,
        },
    ]

    timeline = []
    for st in stages:
        features = []
        radius = st["hotspot_radius"]
        for row in range(10):
            for col in range(16):
                lat = LAT_N - (row / 9) * (LAT_N - LAT_S)
                lon = LON_W + (col / 15) * (LON_E - LON_W)
                # Normalized distance from SE hotspot center (row=7.2, col=12.2)
                dist = ((row / 9.0 - 0.76) ** 2 + (col / 15.0 - 0.78) ** 2) ** 0.5
                if dist < radius * 0.65:
                    cls_id = 2
                    label = "Stressed"
                    prob = round(min(0.97, 0.72 + (radius - dist) * 0.5), 3)
                elif dist < radius:
                    cls_id = 1
                    label = "Moderate"
                    prob = round(min(0.68, 0.42 + (radius - dist) * 0.4), 3)
                else:
                    cls_id = 0
                    label = "Healthy"
                    prob = round(max(0.05, 0.18 - dist * 0.1), 3)

                features.append({
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
                    "properties": {
                        "class": cls_id,
                        "label": label,
                        "probability": prob,
                    },
                })

        timeline.append({
            **{k: v for k, v in st.items() if k != "hotspot_radius"},
            "geojson": {"type": "FeatureCollection", "features": features},
        })

    return {"farm_name": "Doddaballapura Block A", "timeline": timeline}
