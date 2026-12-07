from __future__ import annotations

from pathlib import Path
from collections.abc import Iterable

import pandas as pd

from ..utils.errors import Sentinel2DataError
from rasterio.warp import transform as transform_coordinates


GROUND_TRUTH_COLUMNS = {"scene_id", "acquisition_date", "field_id", "stress_label"}


def load_ground_truth(path: str | Path):
    """Load a vector file or coordinate CSV as a GeoDataFrame without guessing fields."""
    try:
        import geopandas as gpd
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Ground-truth matching requires GeoPandas.") from exc
    source = Path(path)
    if source.suffix.lower() == ".csv":
        frame = pd.read_csv(source)
        required_coordinates = {"longitude", "latitude"}
        missing = required_coordinates.difference(frame.columns)
        if missing:
            raise Sentinel2DataError(f"Ground-truth CSV is missing coordinates: {sorted(missing)}.")
        return gpd.GeoDataFrame(
            frame,
            geometry=gpd.points_from_xy(frame["longitude"], frame["latitude"]),
            crs="EPSG:4326",
        )
    return gpd.read_file(source)


def match_ground_truth_to_scene(
    ground_truth,
    field_boundaries,
    *,
    scene_id: str,
    acquisition_date: date | str,
    scene_crs,
    scene_transform,
    scene_shape: tuple[int, int],
    required_classes: Iterable[int] = (0, 1, 2),
) -> pd.DataFrame:
    """Match verified labels to exact scene/date and field geometry; mismatches fail closed."""
    if ground_truth.crs is None or field_boundaries.crs is None:
        raise Sentinel2DataError("Ground-truth points and field boundaries must declare a CRS.")
    missing_ground_truth = GROUND_TRUTH_COLUMNS.difference(ground_truth.columns)
    if missing_ground_truth:
        raise Sentinel2DataError(
            "Ground truth must include scene_id, acquisition_date, field_id and stress_label; "
            f"missing {sorted(missing_ground_truth)}."
        )
    if "field_id" not in field_boundaries.columns:
        raise Sentinel2DataError("Field boundaries must include field_id.")
    if "geometry" not in field_boundaries:
        raise Sentinel2DataError("Field boundary records must contain geometries.")

    requested_date = pd.Timestamp(acquisition_date).date()
    labels = ground_truth.copy()
    labels["acquisition_date"] = pd.to_datetime(labels["acquisition_date"], errors="raise").dt.date
    labels = labels[
        (labels["scene_id"].astype(str) == str(scene_id))
        & (labels["acquisition_date"] == requested_date)
    ].copy()
    if labels.empty:
        raise Sentinel2DataError(
            f"No ground-truth observations match scene {scene_id!r} on {requested_date.isoformat()}."
        )
    labels["stress_label"] = pd.to_numeric(labels["stress_label"], errors="raise").astype(int)
    allowed = set(int(value) for value in required_classes)
    invalid_labels = sorted(set(labels["stress_label"]).difference(allowed))
    if invalid_labels:
        raise Sentinel2DataError(f"Ground truth contains unsupported class IDs: {invalid_labels}.")

    labels = labels.to_crs(scene_crs)
    fields = field_boundaries.to_crs(scene_crs)
    fields_by_id = {str(row["field_id"]): row.geometry for _, row in fields.iterrows()}
    records = []
    height, width = scene_shape
    for _, observation in labels.iterrows():
        field_id = str(observation["field_id"])
        if field_id not in fields_by_id:
            raise Sentinel2DataError(f"No polygon found for labeled field_id {field_id!r}.")
        point = observation.geometry
        polygon = fields_by_id[field_id]
        if point is None or point.is_empty or point.geom_type != "Point" or not polygon.is_valid:
            raise Sentinel2DataError(f"Invalid point or field geometry for field_id {field_id!r}.")
        if not polygon.covers(point):
            raise Sentinel2DataError(
                f"Ground-truth point is outside its field polygon for field_id {field_id!r}."
            )
        row, col = _geometry_to_rowcol(point, scene_crs, scene_transform)
        longitude, latitude = transform_coordinates(
            scene_crs, "EPSG:4326", [point.x], [point.y]
        )
        if not (0 <= row < height and 0 <= col < width):
            raise Sentinel2DataError(
                f"Ground-truth point for field_id {field_id!r} lies outside the scene extent."
            )
        records.append({
            "sample_id": str(observation.get("sample_id", field_id)),
            "field_id": field_id,
            "scene_id": str(scene_id),
            "acquisition_date": requested_date.isoformat(),
            "stress_label": int(observation["stress_label"]),
            "row": row,
            "col": col,
            "longitude": float(longitude[0]),
            "latitude": float(latitude[0]),
            "geometry": point,
            "field_geometry": polygon,
        })
    return pd.DataFrame.from_records(records)


def _geometry_to_rowcol(point, scene_crs, scene_transform) -> tuple[int, int]:
    try:
        from rasterio.transform import rowcol
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Coordinate mapping requires Rasterio.") from exc
    row, col = rowcol(scene_transform, point.x, point.y)
    return int(row), int(col)
