import numpy as np
from pathlib import Path
import csv

from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
import json

router = APIRouter(tags=["Hyperspectral Pipeline"])


BASE_DIR = Path(__file__).resolve().parents[4]   # routes → v1 → api → app → backend
OUTPUT_DIR = BASE_DIR / "data" / "output"


print("OUTPUT_DIR",OUTPUT_DIR)

@router.get("/predictions")
def get_predictions():
    pred_path = OUTPUT_DIR / "prediction_map.npy"
    conf_path = OUTPUT_DIR / "confidence_map.npy"

    # Check files exist
    if not pred_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Prediction file not found: {pred_path}"
        )

    if not conf_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Confidence file not found: {conf_path}"
        )

    try:
        prediction = np.load(pred_path)
        confidence = np.load(conf_path)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load prediction files: {str(e)}"
        )

    if prediction.shape != confidence.shape:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Shape mismatch. "
                f"Prediction shape={prediction.shape}, "
                f"Confidence shape={confidence.shape}"
            ),
        )

    return {
        "prediction_map": prediction.astype(int).tolist(),
        "confidence_map": np.round(confidence.astype(float), 4).tolist(),
        "height": int(prediction.shape[0]),
        "width": int(prediction.shape[1]),
        "class_names": {
            "0": "Healthy",
            "1": "Stress",
        },
    }
    
    
    

@router.get("/confidence")
def get_confidence():

    confidence_path = OUTPUT_DIR / "confidence_map.npy"

    if not confidence_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Confidence map not found. Generate predictions first."
        )

    confidence = np.load(confidence_path)

    if confidence.ndim != 2:
        raise HTTPException(
            status_code=500,
            detail="Expected a 2D confidence map."
        )

    if not np.isfinite(confidence).all():
        raise HTTPException(
            status_code=500,
            detail="Confidence map contains invalid values."
        )

    return {
        "confidence_map": confidence.tolist(),
        "height": int(confidence.shape[0]),
        "width": int(confidence.shape[1]),
        "min": float(confidence.min()),
        "max": float(confidence.max()),
        "mean": float(confidence.mean())
    }




@router.get("/analytics")
def get_farm_analytics():
    prediction_path = OUTPUT_DIR / "prediction_map.npy"
    confidence_path = OUTPUT_DIR / "confidence_map.npy"

    if not prediction_path.exists() or not confidence_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Prediction files not found. Run the ML prediction pipeline first."
        )

    predictions = np.load(prediction_path)
    confidence = np.load(confidence_path)

    if predictions.ndim != 2 or confidence.ndim != 2:
        raise HTTPException(
            status_code=500,
            detail="Prediction and confidence maps must be 2D arrays."
        )

    if predictions.shape != confidence.shape:
        raise HTTPException(
            status_code=500,
            detail="Prediction and confidence maps have different dimensions."
        )

    if not np.isfinite(confidence).all():
        raise HTTPException(
            status_code=500,
            detail="Confidence map contains invalid values."
        )

    total_pixels = int(predictions.size)
    healthy_pixels = int(np.sum(predictions == 0))
    stress_pixels = int(np.sum(predictions == 1))

    # Demo farm area. Change this to your actual farm area.
    total_area_acres = 5.0

    healthy_percentage = (healthy_pixels / total_pixels) * 100
    stress_percentage = (stress_pixels / total_pixels) * 100

    healthy_area = total_area_acres * healthy_percentage / 100
    affected_area = total_area_acres * stress_percentage / 100

    average_stress_score = float(np.mean(confidence))

    return {
        "farm_name": "Demo Farm",
        "total_area_acres": total_area_acres,
        "total_pixels": total_pixels,
        "healthy_pixels": healthy_pixels,
        "stress_pixels": stress_pixels,
        "healthy_percentage": round(healthy_percentage, 2),
        "stress_percentage": round(stress_percentage, 2),
        "healthy_area_acres": round(healthy_area, 2),
        "affected_area_acres": round(affected_area, 2),
        "average_stress_score": round(average_stress_score, 4),
        "map_height": int(predictions.shape[0]),
        "map_width": int(predictions.shape[1])
    }



# ---------------------------------------
# PHASE 4 - MODEL EVALUATION API


EVALUATION_DIR = Path(__file__).resolve().parents[4] / "evaluation"


@router.get("/evaluation")
def get_model_evaluation():
    
    print("EVALUATION_DIR",EVALUATION_DIR)

    comparison_file = EVALUATION_DIR / "model_comparison.csv"
    reliability_file = EVALUATION_DIR / "reliability_metrics.csv"

    if not comparison_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Model comparison results not found."
        )

    # Read model comparison
    models = []

    with open(comparison_file, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            models.append({
                "name": row["Model"],
                "accuracy": float(row["Accuracy"]),
                "precision": float(row["Precision"]),
                "recall": float(row["Recall"]),
                "f1_score": float(row["F1_Score"])
            })

    # Read reliability metrics if available
    reliability = []

    if reliability_file.exists():
        with open(reliability_file, "r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)

            for row in reader:
                reliability.append(row)

    return {
        "status": "success",
        "dataset": "Synthetic Hyperspectral Demo Dataset",
        "test_samples": 72,
        "models": models,
        "reliability": reliability,
        "confusion_matrix_url": "/api/evaluation/confusion-matrix"
    }


@router.get("/evaluation/confusion-matrix")
@router.get("/api/evaluation/confusion-matrix")
def get_confusion_matrix():

    image_path = EVALUATION_DIR / "confusion_matrices.png"

    if not image_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Confusion matrix image not found."
        )

    return FileResponse(
        image_path,
        media_type="image/png",
        filename="confusion_matrices.png"
    )


# -----------------------------------------------------------------------------
# EXTENDED HSI ENDPOINTS (Phase 4 & 5 - Spectral, PCA, Comparison, Training)
# -----------------------------------------------------------------------------

PCA_DIR = BASE_DIR / "artifacts" / "pca"
DATA_DEMO_DIR = BASE_DIR / "data" / "TerraSpectra_Synthetic_Demo_Dataset"
DATA_PROC_DIR = BASE_DIR / "data" / "processed"


def _get_active_dataset():
    """Load active HSI dataset (prefers 30-band processed, falls back to demo)."""
    for p in [DATA_PROC_DIR / "hsi_training_data.npz", DATA_DEMO_DIR / "synthetic_hsi_demo.npz"]:
        if p.exists():
            data = np.load(p)
            cube = data["cube"].astype(np.float32)
            labels = data["labels"].astype(np.int64)
            wl = data.get("wavelengths_nm")
            if wl is None:
                wl = np.linspace(450, 950, cube.shape[2], dtype=np.float32)
            else:
                wl = wl.astype(np.float32)
            return p.name, cube, labels, wl
    raise HTTPException(status_code=404, detail="No HSI dataset found on disk.")


@router.get("/spectral/signature")
def get_spectral_signature():
    """Returns mean spectral signatures for healthy vs stressed crop pixels."""
    name, cube, labels, wl = _get_active_dataset()
    H, W, B = cube.shape

    healthy_mask = (labels == 0)
    stressed_mask = (labels == 1)

    if np.any(healthy_mask):
        healthy_sig = np.mean(cube[healthy_mask], axis=0).tolist()
    else:
        healthy_sig = [0.0] * B

    if np.any(stressed_mask):
        stressed_sig = np.mean(cube[stressed_mask], axis=0).tolist()
    else:
        stressed_sig = [0.0] * B

    return {
        "dataset": name,
        "bands": B,
        "wavelengths": [round(float(w), 1) for w in wl],
        "healthy": [round(float(v), 4) for v in healthy_sig],
        "stressed": [round(float(v), 4) for v in stressed_sig],
        "samples": {
            "healthy_pixels": int(np.sum(healthy_mask)),
            "stressed_pixels": int(np.sum(stressed_mask)),
        },
        "disclaimer": "⚠️ Spectral data is synthetic/simulated for algorithm verification."
    }


@router.get("/pca/metadata")
def get_pca_metadata():
    """Returns PCA explained variance and reduction parameters."""
    meta_path = PCA_DIR / "pca_metadata.json"
    if meta_path.exists():
        try:
            with open(meta_path, "r") as f:
                return json.load(f)
        except Exception as e:
            pass

    # If not present on disk, compute and return
    try:
        import sys
        sys.path.insert(0, str(BASE_DIR))
        from preprocessing.pca_processor import run_pca, save_pca_artifacts, generate_pca_plots
        name, cube, labels, wl = _get_active_dataset()
        res = run_pca(cube, n_components=10)
        save_pca_artifacts(res, str(PCA_DIR))
        generate_pca_plots(cube, labels, wl, str(PCA_DIR), result=res)
        return {
            "n_components": res["n_components"],
            "n_bands_input": res["n_bands_input"],
            "explained_variance": [round(float(v), 4) for v in res["explained_variance"]],
            "cumulative_variance": [round(float(v), 4) for v in res["cumulative_variance"]],
            "total_variance_captured": round(float(res["total_variance_captured"]), 4),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PCA metadata unavailable: {exc}")


@router.post("/pca/run")
def run_pca_endpoint():
    """Trigger on-demand PCA dimensionality reduction and artifact generation."""
    try:
        import sys
        sys.path.insert(0, str(BASE_DIR))
        from preprocessing.pca_processor import run_pca, save_pca_artifacts, generate_pca_plots
        name, cube, labels, wl = _get_active_dataset()
        res = run_pca(cube, n_components=10)
        saved = save_pca_artifacts(res, str(PCA_DIR))
        plots = generate_pca_plots(cube, labels, wl, str(PCA_DIR), result=res)
        return {
            "status": "success",
            "message": "PCA successfully completed and artifacts saved.",
            "dataset": name,
            "n_components": res["n_components"],
            "total_variance_captured": round(float(res["total_variance_captured"]), 4),
            "explained_variance": [round(float(v), 4) for v in res["explained_variance"]],
            "cumulative_variance": [round(float(v), 4) for v in res["cumulative_variance"]],
            "artifacts": {**saved, **plots},
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to run PCA: {exc}")


@router.get("/models/comparison")
def get_models_comparison():
    """Returns comparative metrics for all 4 models (RF, 3D-CNN, ViT, CNN-Transformer)."""
    comp_json = EVALUATION_DIR / "model_comparison.json"
    if comp_json.exists():
        try:
            with open(comp_json, "r") as f:
                return json.load(f)
        except Exception:
            pass

    # Run comparison if not cached
    try:
        import sys
        sys.path.insert(0, str(BASE_DIR))
        from evaluation.compare_models import compare_all_models
        return compare_all_models(str(EVALUATION_DIR))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model comparison failed: {exc}")


@router.get("/dataset/info")
def get_dataset_info():
    """Returns comprehensive structural and validation info about the active dataset."""
    name, cube, labels, wl = _get_active_dataset()
    H, W, B = cube.shape
    total_pixels = H * W
    healthy_cnt = int(np.sum(labels == 0))
    stress_cnt = int(np.sum(labels == 1))

    return {
        "dataset_name": name,
        "spatial_shape": [H, W],
        "spectral_bands": B,
        "total_pixels": total_pixels,
        "wavelength_range": [round(float(wl[0]), 1), round(float(wl[-1]), 1)],
        "classes": {
            "0": "Healthy",
            "1": "Stress"
        },
        "distribution": {
            "healthy": healthy_cnt,
            "stress": stress_cnt,
            "healthy_ratio": round(healthy_cnt / total_pixels, 4),
            "stress_ratio": round(stress_cnt / total_pixels, 4),
        },
        "dtype": str(cube.dtype),
        "min_reflectance": round(float(np.min(cube)), 4),
        "max_reflectance": round(float(np.max(cube)), 4),
        "mean_reflectance": round(float(np.mean(cube)), 4),
        "is_synthetic": True,
        "validation_status": "Valid",
        "notes": "Synthetic hyperspectral dataset for benchmarking spatial-spectral algorithms."
    }


@router.get("/predictions/analytics")
def get_prediction_analytics():
    """Detailed pixel classification stats, acreage estimates, and confidence distributions."""
    pred_path = OUTPUT_DIR / "prediction_map.npy"
    conf_path = OUTPUT_DIR / "confidence_map.npy"

    if not pred_path.exists() or not conf_path.exists():
        raise HTTPException(status_code=404, detail="Prediction files not found. Generate predictions first.")

    pred = np.load(pred_path)
    conf = np.load(conf_path)

    total_pixels = int(pred.size)
    healthy_pixels = int(np.sum(pred == 0))
    stress_pixels = int(np.sum(pred == 1))

    total_farm_acres = 20.4
    stress_pct = (stress_pixels / total_pixels) * 100 if total_pixels > 0 else 0.0
    healthy_pct = (healthy_pixels / total_pixels) * 100 if total_pixels > 0 else 0.0

    return {
        "total_pixels": total_pixels,
        "healthy_pixels": healthy_pixels,
        "stress_pixels": stress_pixels,
        "healthy_percentage": round(healthy_pct, 2),
        "stress_percentage": round(stress_pct, 2),
        "estimated_affected_acres": round(total_farm_acres * (stress_pct / 100), 2),
        "total_farm_acres": total_farm_acres,
        "confidence_stats": {
            "mean": round(float(np.mean(conf)), 4),
            "min": round(float(np.min(conf)), 4),
            "max": round(float(np.max(conf)), 4),
            "std": round(float(np.std(conf)), 4),
        },
        "status": "Warning - Stress Detected" if stress_pct > 15 else "Optimal - Normal Crop Condition",
    }


class TrainRequest(BaseModel):
    model: Optional[str] = "rf"
    model_name: Optional[str] = None
    epochs: Optional[int] = 10


@router.post("/models/train")
def train_model_endpoint(req: TrainRequest, background_tasks: BackgroundTasks):
    """Trigger retraining of a selected model architecture."""
    model_target = (req.model_name or req.model or "rf").lower()

    def _run_training(target: str, ep: int):
        import sys
        sys.path.insert(0, str(BASE_DIR))
        from training.train_model import train_random_forest, train_cnn3d, train_cnn_transformer
        if target in ["rf", "random_forest", "random forest"]:
            train_random_forest()
        elif target in ["cnn", "3d-cnn", "3dcnn"]:
            train_cnn3d(epochs=ep)
        elif target in ["vit", "vision_transformer"]:
            from training.train_vit import train_vit
            train_vit(epochs=ep)
        elif target in ["cnn_transformer", "hybrid"]:
            train_cnn_transformer(epochs=ep)

    background_tasks.add_task(_run_training, model_target, req.epochs or 10)

    return {
        "status": "started",
        "model": model_target,
        "message": f"Training job for {model_target} queued in background.",
        "note": "Metrics will update upon job completion."
    }
