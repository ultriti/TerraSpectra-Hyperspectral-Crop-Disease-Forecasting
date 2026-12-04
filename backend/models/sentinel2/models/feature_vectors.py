from __future__ import annotations

import numpy as np

from ..utils.errors import Sentinel2DataError


def summarize_patches(
    patches: np.ndarray,
    valid_masks: np.ndarray | None = None,
) -> np.ndarray:
    """Create per-patch channel statistics for tree-based classifiers."""
    if patches.ndim != 4:
        raise Sentinel2DataError("patches must have shape (samples, height, width, channels).")
    if valid_masks is not None and valid_masks.shape != patches.shape[:3]:
        raise Sentinel2DataError("valid_masks shape must match the patch spatial dimensions.")
    outputs = []
    for index, patch in enumerate(patches):
        pixels = patch.reshape(-1, patch.shape[-1])
        if valid_masks is not None:
            mask = valid_masks[index].reshape(-1)
            pixels = pixels[mask]
        if pixels.size == 0:
            raise Sentinel2DataError(f"Patch {index} has no valid pixels.")
        values = []
        for channel in range(patches.shape[-1]):
            finite = pixels[:, channel][np.isfinite(pixels[:, channel])]
            if finite.size == 0:
                raise Sentinel2DataError(f"Patch {index} feature channel {channel} has no finite values.")
            values.extend([
                float(np.mean(finite)),
                float(np.std(finite)),
                float(np.percentile(finite, 10)),
                float(np.percentile(finite, 50)),
                float(np.percentile(finite, 90)),
            ])
        outputs.append(values)
    return np.asarray(outputs, dtype=np.float32)
