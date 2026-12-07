"""
TerraSpectra – Deep Learning & ML Model Unit Tests
===================================================
Tests forward passes, patch extractors, and spatial split logic.
"""

import sys
from pathlib import Path
import pytest
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
def test_cnn3d_forward():
    from models.cnn3d import CropHealth3DCNN
    model = CropHealth3DCNN(n_bands=30, n_classes=2)
    model.eval()
    dummy_input = torch.randn(2, 1, 30, 5, 5)
    with torch.no_grad():
        out = model(dummy_input)
    assert out.shape == (2, 2)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
def test_vit_forward():
    from models.vit_model import HyperspectralViT
    model = HyperspectralViT(in_features=16, embed_dim=64, num_tokens=9, num_layers=2, num_classes=2)
    model.eval()
    dummy_input = torch.randn(2, 1, 16, 3, 3)
    with torch.no_grad():
        out = model(dummy_input)
    assert out.shape == (2, 2)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
def test_cnn_transformer_forward():
    from models.cnn_transformer import CNNTransformerHSI
    model = CNNTransformerHSI(num_tokens=9, embed_dim=64, num_layers=2, num_classes=2)
    model.eval()
    dummy_input = torch.randn(2, 1, 16, 3, 3)
    with torch.no_grad():
        out = model(dummy_input)
    assert out.shape == (2, 2)


def test_patch_extraction():
    from data_pipeline.dataset import extract_patches_numpy
    cube = np.random.rand(10, 10, 8).astype(np.float32)
    labels = np.random.randint(0, 2, (10, 10))
    X, y = extract_patches_numpy(cube, labels, patch_size=3)
    assert X.shape == (100, 1, 8, 3, 3)
    assert y.shape == (100,)


def test_spatial_split():
    from data_pipeline.splitter import spatial_split
    cube = np.zeros((100, 100, 10), dtype=np.float32)
    labels = np.zeros((100, 100), dtype=np.int64)
    train_idx, test_idx, meta = spatial_split(cube, labels, test_rows_start=70, buffer=2)

    # Assert no overlap
    intersection = set(train_idx).intersection(set(test_idx))
    assert len(intersection) == 0
    assert meta["n_train_pixels"] > 0
    assert meta["n_test_pixels"] > 0
    assert meta["buffer_rows"] == 2
