"""
TerraSpectra – Hyperspectral Spatial Tiling & Stitching Engine (Week 4)
=======================================================================
Slices large hyperspectral cubes (H, W, C) into overlapping spatial tiles
for memory-bounded GPU/CPU inference, then stitches tile probability maps
back into a seamless full-scene prediction & confidence raster.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class TileSpec:
    row_start: int
    row_end: int
    col_start: int
    col_end: int
    tile_index: int


def compute_tile_grid(
    height: int,
    width: int,
    tile_size: int = 32,
    overlap: int = 4,
) -> list[TileSpec]:
    """Compute overlapping spatial tile coordinates covering (height, width)."""
    if height <= 0 or width <= 0:
        raise ValueError("Raster height and width must be positive.")
    if tile_size <= overlap:
        raise ValueError("tile_size must be strictly greater than overlap.")

    stride = tile_size - overlap
    row_starts = list(range(0, max(1, height - tile_size + 1), stride))
    if row_starts[-1] + tile_size < height:
        row_starts.append(max(0, height - tile_size))

    col_starts = list(range(0, max(1, width - tile_size + 1), stride))
    if col_starts[-1] + tile_size < width:
        col_starts.append(max(0, width - tile_size))

    tiles: list[TileSpec] = []
    idx = 0
    for r0 in row_starts:
        r1 = min(height, r0 + tile_size)
        for c0 in col_starts:
            c1 = min(width, c0 + tile_size)
            tiles.append(TileSpec(r0, r1, c0, c1, idx))
            idx += 1
    return tiles


def slice_cube_into_tiles(
    cube: np.ndarray,
    tile_size: int = 32,
    overlap: int = 4,
) -> list[tuple[TileSpec, np.ndarray]]:
    """Slice a 3D hyperspectral cube (H, W, C) into overlapping spatial tiles."""
    if cube.ndim != 3:
        raise ValueError(f"Expected 3D hyperspectral cube (H, W, C), got shape {cube.shape}.")
    height, width, _ = cube.shape
    specs = compute_tile_grid(height, width, tile_size=tile_size, overlap=overlap)
    return [(spec, cube[spec.row_start:spec.row_end, spec.col_start:spec.col_end, :]) for spec in specs]


def stitch_tile_predictions(
    tile_outputs: list[tuple[TileSpec, np.ndarray]],
    full_height: int,
    full_width: int,
    stress_threshold: float = 0.5,
) -> dict[str, np.ndarray]:
    """
    Stitch per-tile stress probability maps (h_t, w_t) back into a seamless
    full-scene (full_height, full_width) probability and binary class map
    using overlap averaging.
    """
    prob_acc = np.zeros((full_height, full_width), dtype=np.float64)
    weight_acc = np.zeros((full_height, full_width), dtype=np.float64)

    for spec, tile_prob in tile_outputs:
        expected_h = spec.row_end - spec.row_start
        expected_w = spec.col_end - spec.col_start
        if tile_prob.shape != (expected_h, expected_w):
            raise ValueError(
                f"Tile {spec.tile_index} output shape {tile_prob.shape} != expected {(expected_h, expected_w)}."
            )
        prob_acc[spec.row_start:spec.row_end, spec.col_start:spec.col_end] += tile_prob
        weight_acc[spec.row_start:spec.row_end, spec.col_start:spec.col_end] += 1.0

    valid = weight_acc > 0
    stitched_prob = np.zeros((full_height, full_width), dtype=np.float32)
    stitched_prob[valid] = (prob_acc[valid] / weight_acc[valid]).astype(np.float32)
    stitched_pred = (stitched_prob >= stress_threshold).astype(np.uint8)

    return {
        "prediction_map": stitched_pred,
        "confidence_map": stitched_prob,
        "coverage_weights": weight_acc.astype(np.float32),
    }


def run_tiled_inference(
    cube: np.ndarray,
    tile_infer_fn: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 32,
    overlap: int = 4,
    stress_threshold: float = 0.5,
) -> dict:
    """End-to-end slice -> infer -> stitch pipeline for hyperspectral cubes."""
    height, width, bands = cube.shape
    tiles = slice_cube_into_tiles(cube, tile_size=tile_size, overlap=overlap)
    tile_outputs = [(spec, tile_infer_fn(tile_cube)) for spec, tile_cube in tiles]
    stitched = stitch_tile_predictions(
        tile_outputs,
        full_height=height,
        full_width=width,
        stress_threshold=stress_threshold,
    )
    return {
        "cube_shape": [height, width, bands],
        "tile_size": tile_size,
        "overlap": overlap,
        "tiles_processed": len(tiles),
        **stitched,
    }
