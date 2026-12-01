"""Routes for capturing Mapbox/GIS selected regions, saving images, and running vegetation stress analysis."""

from __future__ import annotations

import base64
import io
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[4]
CAPTURE_DIR = BASE_DIR / "data" / "captured_regions"
MAX_IMAGE_BYTES = 16 * 1024 * 1024

router = APIRouter(prefix="/map", tags=["Map Area Capture"])


def _ensure_capture_dir() -> Path:
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    return CAPTURE_DIR


def _parse_bbox(bbox_raw: str) -> tuple[float, float, float, float]:
    try:
        parsed = json.loads(bbox_raw)
        if not isinstance(parsed, (list, tuple)) or len(parsed) != 4:
            raise ValueError("bbox must be a 4-element array [west, south, east, north]")
        west, south, east, north = [float(v) for v in parsed]
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid bbox parameter: {exc}") from exc

    if not (-180.0 <= west < east <= 180.0 and -90.0 <= south < north <= 90.0):
        raise HTTPException(
            status_code=422,
            detail="bbox coordinates must satisfy -180 <= west < east <= 180 and -90 <= south < north <= 90.",
        )
    return west, south, east, north


def _bbox_area_acres(west: float, south: float, east: float, north: float) -> tuple[float, float]:
    """Compute approximate ground area in (acres, hectares) for a lat/lon bounding box."""
    earth_radius_m = 6_371_000.0
    lat_mid_rad = math.radians((south + north) / 2.0)
    height_m = math.radians(north - south) * earth_radius_m
    width_m = math.radians(east - west) * earth_radius_m * math.cos(lat_mid_rad)
    area_m2 = abs(width_m * height_m)
    hectares = area_m2 / 10_000.0
    acres = area_m2 / 4_046.8564224
    return round(acres, 2), round(hectares, 2)


def _analyze_rgb_vegetation(img: Image.Image, bbox: tuple[float, float, float, float]) -> dict:
    """Compute pixel-level vegetation health indices (ExG, VARI, GLI), stress heatmap, and GeoJSON grid."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    # Agronomic RGB vegetation indices
    exg = 2.0 * g - r - b
    gli = (2.0 * g - r - b) / (2.0 * g + r + b + 1e-6)
    vari = np.clip((g - r) / (g + r - b + 1e-6), -1.0, 1.0)

    # Classification masks
    healthy_mask = (exg >= 0.06) | (gli >= 0.05)
    moderate_mask = (~healthy_mask) & ((exg >= 0.0) | (vari >= -0.05))
    stressed_mask = (~healthy_mask) & (~moderate_mask)

    total_pixels = int(r.size)
    healthy_count = int(np.sum(healthy_mask))
    moderate_count = int(np.sum(moderate_mask))
    stressed_count = int(np.sum(stressed_mask))

    healthy_pct = round((healthy_count / max(total_pixels, 1)) * 100.0, 2)
    moderate_pct = round((moderate_count / max(total_pixels, 1)) * 100.0, 2)
    stressed_pct = round((stressed_count / max(total_pixels, 1)) * 100.0, 2)

    exg_mean = round(float(np.mean(exg)), 4)
    gli_mean = round(float(np.mean(gli)), 4)
    vari_mean = round(float(np.mean(vari)), 4)

    # Stress score 0..100
    stress_score = round(min(100.0, max(0.0, stressed_pct * 0.85 + moderate_pct * 0.35)), 1)

    if stress_score >= 45:
        severity = "CRITICAL"
        recommendation = (
            "Significant canopy stress or bare/dry soil detected across the selected zone. "
            "Prioritize irrigation scheduling and targeted field scouting in red-highlighted sectors."
        )
    elif stress_score >= 22:
        severity = "MODERATE"
        recommendation = (
            "Localized moderate vegetation stress observed. Inspect moisture uniformity "
            "and schedule follow-up Sentinel-2 / UAV hyperspectral pass."
        )
    else:
        severity = "OPTIMAL"
        recommendation = (
            "Canopy greenness and vegetation reflectance are healthy across the selected area. "
            "Maintain current precision irrigation and routine monitoring."
        )

    # Build translucent RGBA stress heatmap overlay
    h, w = r.shape
    heatmap = np.zeros((h, w, 4), dtype=np.uint8)
    heatmap[healthy_mask] = [22, 163, 74, 125]     # Emerald
    heatmap[moderate_mask] = [245, 158, 11, 155]   # Amber
    heatmap[stressed_mask] = [220, 38, 38, 175]    # Rose/Red

    heatmap_img = Image.fromarray(heatmap, mode="RGBA")
    buf = io.BytesIO()
    heatmap_img.save(buf, format="PNG")
    heatmap_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # Build 12x12 GeoJSON FeatureCollection for Deck.gl ScatterplotLayer
    west, south, east, north = bbox
    grid_rows, grid_cols = 12, 12
    features = []
    for row in range(grid_rows):
        y0 = int(row * h / grid_rows)
        y1 = max(y0 + 1, int((row + 1) * h / grid_rows))
        # Row 0 is top of image (north)
        lat = north - ((row + 0.5) / grid_rows) * (north - south)
        for col in range(grid_cols):
            x0 = int(col * w / grid_cols)
            x1 = max(x0 + 1, int((col + 1) * w / grid_cols))
            lon = west + ((col + 0.5) / grid_cols) * (east - west)

            cell_exg = float(np.mean(exg[y0:y1, x0:x1]))
            cell_stressed = float(np.mean(stressed_mask[y0:y1, x0:x1]))
            cell_moderate = float(np.mean(moderate_mask[y0:y1, x0:x1]))

            if cell_stressed >= 0.45 or cell_exg < 0.0:
                cls_id = 2
                label = "Stressed"
                prob = min(0.98, max(0.58, 0.55 + cell_stressed * 0.43))
            elif cell_moderate >= 0.35 or cell_exg < 0.06:
                cls_id = 1
                label = "Moderate"
                prob = min(0.75, max(0.32, 0.35 + cell_moderate * 0.35))
            else:
                cls_id = 0
                label = "Healthy"
                prob = max(0.04, min(0.28, 0.22 - cell_exg * 0.8))

            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
                    "properties": {
                        "class": cls_id,
                        "label": label,
                        "probability": round(prob, 4),
                        "exg": round(cell_exg, 4),
                    },
                }
            )

    return {
        "image_dimensions": {"width": w, "height": h},
        "total_pixels": total_pixels,
        "summary": {
            "healthy_percent": healthy_pct,
            "moderate_percent": moderate_pct,
            "stressed_percent": stressed_pct,
            "healthy_pixels": healthy_count,
            "moderate_pixels": moderate_count,
            "stressed_pixels": stressed_count,
            "exg_mean": exg_mean,
            "gli_mean": gli_mean,
            "vari_mean": vari_mean,
            "stress_score": stress_score,
            "severity": severity,
            "recommendation": recommendation,
        },
        "heatmap_data_url": f"data:image/png;base64,{heatmap_b64}",
        "geojson_predictions": {
            "type": "FeatureCollection",
            "features": features,
        },
    }


@router.post("/capture-analyze")
async def capture_and_analyze_region(
    image: UploadFile = File(...),
    bbox: str = Form(...),
    area_name: str = Form("Selected Farm Region"),
    source: str = Form("mapbox_static_api"),
    zoom: float = Form(16.0),
    polygon: str | None = Form(None),
):
    """Save a satellite image captured from the frontend Mapbox selection and analyze vegetation stress."""
    parsed_bbox = _parse_bbox(bbox)
    content = await image.read()
    if not content:
        raise HTTPException(status_code=422, detail="Uploaded region image is empty.")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds 16 MiB limit.")

    try:
        pil_img = Image.open(io.BytesIO(content))
        pil_img.load()
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Uploaded file is not a valid image.") from exc

    capture_dir = _ensure_capture_dir()
    capture_id = f"region_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    image_path = capture_dir / f"{capture_id}.png"
    pil_img.convert("RGB").save(image_path, format="PNG")

    acres, hectares = _bbox_area_acres(*parsed_bbox)
    analysis = _analyze_rgb_vegetation(pil_img, parsed_bbox)

    parsed_polygon = None
    if polygon:
        try:
            parsed_polygon = json.loads(polygon)
        except Exception:
            parsed_polygon = None

    record = {
        "capture_id": capture_id,
        "area_name": area_name.strip() or "Selected Farm Region",
        "source": source,
        "zoom": zoom,
        "bbox": list(parsed_bbox),
        "polygon": parsed_polygon,
        "area_acres": acres,
        "area_hectares": hectares,
        "saved_image_path": str(image_path),
        "image_url": f"/api/map/captures/{capture_id}/image",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "image_dimensions": analysis["image_dimensions"],
        "summary": analysis["summary"],
        "heatmap_data_url": analysis["heatmap_data_url"],
        "geojson_predictions": analysis["geojson_predictions"],
    }

    # Persist lightweight metadata (omit bulky base64 heatmap from JSON index)
    meta_record = {k: v for k, v in record.items() if k != "heatmap_data_url"}
    (capture_dir / f"{capture_id}.json").write_text(json.dumps(meta_record, indent=2), encoding="utf-8")

    return record


@router.get("/captures")
def list_captured_regions(limit: int = 20):
    """List recently saved Mapbox region captures."""
    capture_dir = _ensure_capture_dir()
    records = []
    for meta_file in sorted(capture_dir.glob("*.json"), reverse=True)[:limit]:
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            records.append(
                {
                    "capture_id": data["capture_id"],
                    "area_name": data.get("area_name"),
                    "source": data.get("source"),
                    "bbox": data.get("bbox"),
                    "area_acres": data.get("area_acres"),
                    "area_hectares": data.get("area_hectares"),
                    "image_url": data.get("image_url"),
                    "created_at": data.get("created_at"),
                    "summary": data.get("summary"),
                }
            )
        except Exception:
            continue
    return {"captures": records, "count": len(records)}


@router.get("/captures/{capture_id}/image")
def get_captured_region_image(capture_id: str):
    """Serve a saved satellite region image."""
    safe_id = Path(capture_id).name
    image_path = _ensure_capture_dir() / f"{safe_id}.png"
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Captured region image not found.")
    return FileResponse(image_path, media_type="image/png", filename=f"{safe_id}.png")
