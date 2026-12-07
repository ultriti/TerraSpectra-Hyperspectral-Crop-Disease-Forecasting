from __future__ import annotations

from datetime import date
import math
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = {
    "scene_id",
    "field_id",
    "latitude",
    "longitude",
    "observation_date",
    "crop_type",
}


def match_observations_to_scene(
    observations: list[dict[str, str]],
    raster_path: str | Path,
    scene_id: str,
    acquisition_date: str,
    max_date_gap_days: int = 0,
    expected_crop_type: str | None = None,
    allow_synthetic_demo: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Project verified point observations into a scene and report every exclusion."""
    try:
        import rasterio
        from rasterio.transform import rowcol
        from rasterio.warp import transform
    except ImportError as exc:
        raise ImportError("Rasterio is required for geospatial ground-truth matching.") from exc

    if not scene_id or not acquisition_date:
        raise ValueError("A verified scene_id and acquisition_date are required.")
    if max_date_gap_days < 0:
        raise ValueError("max_date_gap_days cannot be negative.")
    scene_date = date.fromisoformat(acquisition_date)
    if not observations:
        raise ValueError("No ground-truth observations were supplied.")
    missing = sorted(REQUIRED_FIELDS.difference(observations[0]))
    if missing:
        raise ValueError(f"Ground-truth metadata is missing required fields: {missing}")
    if not any("condition_label" in row or "verified_condition" in row for row in observations):
        raise ValueError("Ground truth must include condition_label or verified_condition.")

    matched: list[dict[str, Any]] = []
    rejected: dict[str, int] = {
        "scene_mismatch": 0,
        "date_mismatch": 0,
        "crop_mismatch": 0,
        "outside_scene": 0,
        "invalid_pixel": 0,
    }
    with rasterio.open(raster_path) as source:
        tags = source.tags()
        synthetic = tags.get("SYNTHETIC", "").lower() == "true" or tags.get(
            "NOT_REAL_IMAGERY", ""
        ).lower() == "true"
        if synthetic and not allow_synthetic_demo:
            raise ValueError(
                "This raster is explicitly tagged synthetic; it cannot be used as real "
                "ground-truth evidence. Set allow_synthetic_demo=True only for I/O tests."
            )
        tagged_scene = tags.get("SCENE_ID")
        if tagged_scene and tagged_scene != scene_id:
            raise ValueError(f"Requested scene {scene_id!r} does not match raster tag {tagged_scene!r}.")
        tagged_date = tags.get("ACQUISITION_DATE")
        if tagged_date and date.fromisoformat(tagged_date) != scene_date:
            raise ValueError(
                f"Requested acquisition date {acquisition_date} does not match raster tag {tagged_date}."
            )
        if source.crs is None:
            raise ValueError("Scene CRS is required to match ground-truth coordinates.")
        valid_mask = source.dataset_mask() > 0
        for row in observations:
            row_scene_id = row.get("scene_id")
            if row_scene_id != scene_id:
                rejected["scene_mismatch"] += 1
                continue
            observation_date = date.fromisoformat(row["observation_date"])
            if abs((observation_date - scene_date).days) > max_date_gap_days:
                rejected["date_mismatch"] += 1
                continue
            if expected_crop_type and row["crop_type"].strip().casefold() != expected_crop_type.casefold():
                rejected["crop_mismatch"] += 1
                continue
            longitude, latitude = float(row["longitude"]), float(row["latitude"])
            if (
                not math.isfinite(longitude)
                or not math.isfinite(latitude)
                or not -180 <= longitude <= 180
                or not -90 <= latitude <= 90
            ):
                raise ValueError(f"Invalid coordinate for field {row['field_id']!r}.")
            xs, ys = transform(
                "EPSG:4326",
                source.crs,
                [longitude],
                [latitude],
            )
            pixel_row, pixel_col = rowcol(source.transform, xs[0], ys[0])
            if not (0 <= pixel_row < source.height and 0 <= pixel_col < source.width):
                rejected["outside_scene"] += 1
                continue
            if not valid_mask[pixel_row, pixel_col]:
                rejected["invalid_pixel"] += 1
                continue
            matched.append(
                {
                    **row,
                    "row": int(pixel_row),
                    "col": int(pixel_col),
                    "longitude": longitude,
                    "latitude": latitude,
                    "scene_id": scene_id,
                    "acquisition_date": acquisition_date,
                    "condition_label": row.get("condition_label", row.get("verified_condition")),
                }
            )
    return matched, {
        "scene_id": scene_id,
        "acquisition_date": acquisition_date,
        "synthetic_scene": synthetic,
        "input_observations": len(observations),
        "matched_observations": len(matched),
        "rejected": rejected,
    }
