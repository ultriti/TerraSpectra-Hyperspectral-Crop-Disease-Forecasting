from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np

from ..utils.errors import Sentinel2DataError
from .scene_loader import Sentinel2Scene


@dataclass(frozen=True)
class PatchExtractionResult:
    patches: np.ndarray
    valid_masks: np.ndarray
    labels: np.ndarray
    records: tuple[dict, ...]
    rejected: dict[str, int]


def extract_labeled_patches(
    scene: Sentinel2Scene,
    matches,
    *,
    patch_size: int = 25,
    minimum_valid_fraction: float = 0.95,
    minimum_field_fraction: float = 0.80,
) -> PatchExtractionResult:
    if patch_size <= 0 or patch_size % 2 == 0:
        raise Sentinel2DataError("patch_size must be a positive odd integer.")
    if not 0.0 <= minimum_valid_fraction <= 1.0:
        raise Sentinel2DataError("minimum_valid_fraction must be between 0 and 1.")
    if not 0.0 <= minimum_field_fraction <= 1.0:
        raise Sentinel2DataError("minimum_field_fraction must be between 0 and 1.")
    if not {"row", "col", "stress_label"}.issubset(matches.columns):
        raise Sentinel2DataError("Matched observations must include row, col and stress_label.")

    try:
        from rasterio.features import rasterize
        from rasterio.windows import Window, transform as window_transform
        from shapely.geometry import mapping
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Patch extraction requires Rasterio and Shapely.") from exc

    radius = patch_size // 2
    height, width = scene.valid_mask.shape
    patches, masks, labels, records = [], [], [], []
    rejected = {"outside_scene": 0, "invalid_pixels": 0, "field_overlap": 0}
    for _, row in matches.iterrows():
        center_row, center_col = int(row["row"]), int(row["col"])
        top, left = center_row - radius, center_col - radius
        bottom, right = top + patch_size, left + patch_size
        if top < 0 or left < 0 or bottom > height or right > width:
            rejected["outside_scene"] += 1
            continue
        valid = scene.valid_mask[top:bottom, left:right]
        if float(valid.mean()) < minimum_valid_fraction:
            rejected["invalid_pixels"] += 1
            continue
        field_geometry = row.get("field_geometry")
        if field_geometry is not None:
            patch_transform = window_transform(
                Window(left, top, patch_size, patch_size), scene.transform
            )
            field_coverage = rasterize(
                [(mapping(field_geometry), 1)],
                out_shape=(patch_size, patch_size),
                transform=patch_transform,
                fill=0,
                all_touched=False,
                dtype=np.uint8,
            ).astype(bool)
            if float(field_coverage.mean()) < minimum_field_fraction:
                rejected["field_overlap"] += 1
                continue
        elif minimum_field_fraction > 0:
            raise Sentinel2DataError(
                "Field geometries are required when minimum_field_fraction is greater than zero."
            )
        patches.append(scene.reflectance[top:bottom, left:right])
        masks.append(valid)
        labels.append(int(row["stress_label"]))
        records.append(dict(row))

    if not patches:
        raise Sentinel2DataError(
            f"No labeled patches met the spatial and validity requirements; rejected={rejected}."
        )
    return PatchExtractionResult(
        np.stack(patches).astype(np.float32, copy=False),
        np.stack(masks).astype(bool, copy=False),
        np.asarray(labels, dtype=np.int64),
        tuple(records),
        rejected,
    )
