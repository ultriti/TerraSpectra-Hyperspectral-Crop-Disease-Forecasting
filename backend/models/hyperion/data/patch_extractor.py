from __future__ import annotations

from typing import Any

import numpy as np


def extract_labeled_patches(
    cube: np.ndarray,
    observations: list[dict[str, Any]],
    patch_size: int = 25,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, int]]:
    """Extract fixed-size H,W,B patches centered on spatially matched observations."""
    if cube.ndim != 3:
        raise ValueError(f"Expected scene cube shaped (height,width,bands), got {cube.shape}.")
    if patch_size < 1 or patch_size % 2 != 1:
        raise ValueError("patch_size must be a positive odd integer.")
    radius = patch_size // 2
    patches: list[np.ndarray] = []
    labels: list[str] = []
    accepted: list[dict[str, Any]] = []
    rejected: dict[str, int] = {"patch_outside_scene": 0, "invalid_patch": 0}
    for observation in observations:
        row, col = int(observation["row"]), int(observation["col"])
        top, left = row - radius, col - radius
        bottom, right = top + patch_size, left + patch_size
        if top < 0 or left < 0 or bottom > cube.shape[0] or right > cube.shape[1]:
            rejected["patch_outside_scene"] += 1
            continue
        patch = np.asarray(cube[top:bottom, left:right], dtype=np.float32)
        if patch.shape != (patch_size, patch_size, cube.shape[-1]) or not np.isfinite(patch).all():
            rejected["invalid_patch"] += 1
            continue
        label = observation.get("condition_label")
        if not label:
            raise ValueError("Matched observation has no verified condition_label.")
        patches.append(patch)
        labels.append(str(label))
        accepted.append({**observation, "patch_top": top, "patch_left": left})
    if not patches:
        raise ValueError(f"No valid labeled patches extracted; rejected counts: {rejected}.")
    return np.stack(patches), np.asarray(labels), accepted, rejected
