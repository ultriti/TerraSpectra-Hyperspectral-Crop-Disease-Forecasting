"""
TerraSpectra – Memory Audit Utility
=====================================
Reports memory usage for datasets, patches, and models.
Saves audit report to backend/artifacts/memory_audit.json.
"""

import json
import platform
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np


def audit_memory(
    cube_shape: tuple,
    patch_size: int = 5,
    batch_size: int = 256,
    model_name: str = "unknown",
    n_classes: int = 2,
) -> Dict[str, Any]:
    """
    Estimate memory usage for a hyperspectral deep learning pipeline.

    Parameters
    ----------
    cube_shape  : (H, W, bands)
    patch_size  : spatial patch size
    batch_size  : training batch size
    model_name  : for labeling only
    n_classes   : number of output classes

    Returns
    -------
    dict with memory estimates and configuration summary
    """
    H, W, bands = cube_shape
    n_pixels = H * W

    # --- Dataset size ---
    cube_bytes    = H * W * bands * 4   # float32
    patches_bytes = n_pixels * 1 * bands * patch_size * patch_size * 4  # (N, 1, B, ps, ps) float32
    labels_bytes  = n_pixels * 8        # int64

    # --- Batch size ---
    batch_bytes = batch_size * 1 * bands * patch_size * patch_size * 4

    # --- CPU memory via psutil (optional) ---
    cpu_info = {}
    try:
        import psutil
        vm = psutil.virtual_memory()
        cpu_info = {
            "total_ram_gb":     round(vm.total  / (1024**3), 2),
            "available_ram_gb": round(vm.available / (1024**3), 2),
            "used_ram_percent": vm.percent,
        }
    except ImportError:
        cpu_info = {"note": "psutil not installed"}

    # --- GPU memory (if CUDA available) ---
    gpu_info = {}
    try:
        import torch
        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            total  = torch.cuda.get_device_properties(dev).total_memory
            reserved = torch.cuda.memory_reserved(dev)
            allocated = torch.cuda.memory_allocated(dev)
            gpu_info = {
                "device":           torch.cuda.get_device_name(dev),
                "total_vram_gb":    round(total     / (1024**3), 2),
                "reserved_vram_gb": round(reserved  / (1024**3), 2),
                "allocated_vram_gb": round(allocated / (1024**3), 2),
                "free_vram_gb":     round((total - reserved) / (1024**3), 2),
            }
        else:
            gpu_info = {"note": "CUDA not available — using CPU"}
    except ImportError:
        gpu_info = {"note": "PyTorch not installed"}

    audit = {
        "model_name":        model_name,
        "platform":          platform.system(),
        "python_version":    platform.python_version(),
        "configuration": {
            "cube_shape":    list(cube_shape),
            "patch_size":    patch_size,
            "batch_size":    batch_size,
            "n_classes":     n_classes,
        },
        "memory_estimates": {
            "cube_mb":          round(cube_bytes    / (1024**2), 2),
            "all_patches_mb":   round(patches_bytes / (1024**2), 2),
            "labels_mb":        round(labels_bytes  / (1024**2), 2),
            "single_batch_mb":  round(batch_bytes   / (1024**2), 2),
            "total_dataset_mb": round((cube_bytes + patches_bytes + labels_bytes) / (1024**2), 2),
        },
        "cpu_memory":    cpu_info,
        "gpu_memory":    gpu_info,
        "recommendations": _get_recommendations(patches_bytes, batch_size),
    }

    return audit


def _get_recommendations(patches_bytes: int, batch_size: int) -> list:
    recs = []
    patches_mb = patches_bytes / (1024**2)
    if patches_mb > 2000:
        recs.append(f"Large patch dataset ({patches_mb:.0f} MB) — consider reducing batch_size or using a DataLoader with num_workers>0")
    if batch_size > 512:
        recs.append("Large batch_size may cause OOM on GPU — consider 256 or smaller")
    if patches_mb < 100:
        recs.append("Small dataset — entire patch set can be loaded into RAM without issues")
    return recs


def save_audit(audit: Dict[str, Any], output_path: str = None) -> str:
    """Save memory audit to JSON. Returns path."""
    if output_path is None:
        here = Path(__file__).resolve().parent.parent
        output_path = here / "artifacts" / "memory_audit.json"

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(audit, f, indent=2)
    return str(output_path)


if __name__ == "__main__":
    audit = audit_memory(
        cube_shape=(100, 100, 30),
        patch_size=5,
        batch_size=256,
        model_name="CropHealth3DCNN",
    )
    path = save_audit(audit)
    print(f"Audit saved → {path}")
    print(f"All patches: {audit['memory_estimates']['all_patches_mb']} MB")
    print(f"Single batch: {audit['memory_estimates']['single_batch_mb']} MB")
