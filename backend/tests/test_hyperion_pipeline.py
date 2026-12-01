from __future__ import annotations

import json
import csv

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from models.hyperion.data.atmospheric_correction import prepare_reflectance
from models.hyperion.data.band_processor import select_usable_bands
from models.hyperion.data.normalization import PerBandNormalizer
from models.hyperion.data.pca import TrainingPCA
from models.hyperion.data.patch_extractor import extract_labeled_patches
from models.hyperion.data.scene_loader import load_hyperion_scene
from models.hyperion.data.split import create_spatial_splits
from models.hyperion.geospatial.ground_truth_matcher import match_observations_to_scene
from models.hyperion.inference.predict_patch import predict_patch
from models.hyperion.inference.predict_scene import predict_hyperion_scene
from models.hyperion.models.cnn3d_encoder import CNN3DBaseline, CNN3DEncoder
from models.hyperion.models.hybrid_model import HyperionCNNViT
from models.hyperion.models.patch_embedding import CNNFeaturePatchEmbedding
from models.hyperion.training.trainer import _run_epoch, evaluate_checkpoint, train_from_config
from models.hyperion.training.train import DEFAULT_CONFIG
from models.hyperion.utils.checkpoint import load_checkpoint, save_checkpoint
from torch.utils.data import DataLoader, TensorDataset


def _write_raster(path, data, nodata=-9999.0, tags=None, descriptions=None):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-120, 40, 0.01, 0.01),
        nodata=nodata,
    ) as target:
        target.write(data.astype(np.float32))
        if tags:
            target.update_tags(**tags)
        if descriptions:
            target.descriptions = tuple(descriptions)


def _random_test_checkpoint(path, raw_bands=4, patch_size=5):
    config = {
        "num_classes": 3,
        "channels": [2, 4],
        "embed_dim": 8,
        "depth": 1,
        "heads": 2,
        "dropout": 0.0,
        "patch_size": patch_size,
    }
    model = HyperionCNNViT(
        num_classes=3, channels=(2, 4), embed_dim=8, depth=1, heads=2, dropout=0.0
    )
    state = {
        "model_state_dict": model.state_dict(),
        "model_name": "hybrid",
        "model_config": config,
        "class_names": ["WW", "WS1", "WS2"],
        "class_ids": [0, 1, 2],
        "band_indices": [0, 1, 2],
        "raw_band_count": raw_bands,
        "band_information": None,
        "normalization": {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]},
        "training_provenance": "test-only-random-weights",
        "scientific_validity": False,
        "epoch": 0,
    }
    save_checkpoint(path, state)
    return state


def test_raster_loading_and_georeferencing(tmp_path):
    path = tmp_path / "hyperion.tif"
    cube = np.ones((4, 6, 7), dtype=np.float32)
    cube[:, 2, 3] = -9999
    _write_raster(path, cube, tags={"SYNTHETIC": "TRUE"})
    scene = load_hyperion_scene(path)
    assert scene["cube"].shape == (6, 7, 4)
    assert scene["metadata"]["crs"] == "EPSG:4326"
    assert scene["valid_pixels"][2, 3] is False or not scene["valid_pixels"][2, 3]
    assert scene["metadata"]["tags"]["SYNTHETIC"] == "TRUE"


def test_band_selection_and_training_only_normalization():
    mask = np.array([True, False, True, True], dtype=bool)
    np.testing.assert_array_equal(select_usable_bands(4, mask), [0, 2, 3])
    patches = np.zeros((5, 3, 3, 4), dtype=np.float32)
    patches[:4, ..., 0] = 2
    patches[:4, ..., 2] = 4
    patches[:4, ..., 3] = 6
    patches[4] = 1_000_000
    normalizer = PerBandNormalizer().fit(patches, np.arange(4), np.array([0, 2, 3]))
    np.testing.assert_allclose(normalizer.mean, [2, 4, 6])
    transformed = normalizer.transform_patch(patches[0], np.array([0, 2, 3]))
    assert transformed.shape == (1, 3, 3, 3)
    assert np.isfinite(transformed).all()


def test_optional_pca_fits_training_pixels_and_reuses_transform(tmp_path):
    rng = np.random.default_rng(4)
    patches = rng.normal(size=(6, 4, 4, 5)).astype(np.float32)
    band_indices = np.arange(5)
    normalizer = PerBandNormalizer().fit(patches, np.arange(4), band_indices)
    pca = TrainingPCA().fit(
        patches, np.arange(4), band_indices, normalizer, n_components=2, sample_batch_size=2
    )
    transformed = pca.transform_patch(patches[4], band_indices, normalizer)
    assert transformed.shape == (1, 2, 4, 4)
    output = tmp_path / "pca_transform.pkl"
    pca.save(output)
    loaded = TrainingPCA.load(output)
    np.testing.assert_allclose(
        transformed, loaded.transform_patch(patches[4], band_indices, normalizer)
    )


def test_spatial_split_uses_groups_or_coordinate_blocks():
    labels = np.tile(np.arange(3), 30)
    repeated = [{"field_id": f"field-{i // 3}"} for i in range(len(labels))]
    split, report = create_spatial_splits(labels, repeated)
    assert report["group_disjoint"]
    assert sum(map(len, split.values())) == len(labels)

    unique = [
        {"field_id": f"field-{i}", "longitude": str(i)}
        for i in range(len(labels))
    ]
    split, report = create_spatial_splits(labels, unique)
    assert report["method"] == "contiguous coordinate blocks by longitude"
    assert not report["spatial_independence_established"]
    assert split["train"].max() < split["validation"].min() < split["test"].min()


def test_ground_truth_matching_requires_real_tag_and_checks_date_crop(tmp_path):
    path = tmp_path / "scene.tif"
    _write_raster(
        path,
        np.ones((2, 20, 20), dtype=np.float32),
        tags={"SCENE_ID": "S1", "ACQUISITION_DATE": "2021-06-01"},
    )
    base = {
        "scene_id": "S1",
        "field_id": "F1",
        "latitude": "39.9",
        "longitude": "-119.9",
        "observation_date": "2021-06-01",
        "crop_type": "Corn",
        "condition_label": "healthy",
    }
    observations = [
        base,
        {**base, "scene_id": "S2"},
        {**base, "observation_date": "2021-07-01"},
        {**base, "crop_type": "Wheat"},
    ]
    matched, report = match_observations_to_scene(
        observations,
        path,
        "S1",
        "2021-06-01",
        expected_crop_type="Corn",
    )
    assert len(matched) == 1
    assert matched[0]["row"] == 10 and matched[0]["col"] == 10
    assert report["rejected"] == {
        "scene_mismatch": 1,
        "date_mismatch": 1,
        "crop_mismatch": 1,
        "outside_scene": 0,
        "invalid_pixel": 0,
    }


def test_synthetic_scene_rejected_for_real_matching(tmp_path):
    path = tmp_path / "synthetic.tif"
    _write_raster(path, np.ones((1, 4, 4), dtype=np.float32), tags={"SYNTHETIC": "TRUE"})
    observation = {
        "scene_id": "S1",
        "field_id": "F1",
        "latitude": "39.99",
        "longitude": "-119.99",
        "observation_date": "2021-06-01",
        "crop_type": "Corn",
        "condition_label": "healthy",
    }
    with pytest.raises(ValueError, match="tagged synthetic"):
        match_observations_to_scene([observation], path, "S1", "2021-06-01")


def test_patch_extraction_reports_edges_and_invalid_values():
    cube = np.ones((9, 9, 3), dtype=np.float32)
    observations = [
        {"row": 4, "col": 4, "condition_label": "healthy"},
        {"row": 0, "col": 0, "condition_label": "healthy"},
    ]
    patches, labels, accepted, rejected = extract_labeled_patches(cube, observations, 5)
    assert patches.shape == (1, 5, 5, 3)
    assert labels.tolist() == ["healthy"]
    assert len(accepted) == 1
    assert rejected["patch_outside_scene"] == 1


def test_cnn_feature_tokens_hybrid_and_baseline_forward():
    inputs = torch.randn(2, 1, 12, 9, 9)
    features = CNN3DEncoder((4, 8))(inputs)
    tokens = CNNFeaturePatchEmbedding(8, 16, (1, 2, 2)).tokenize(features)
    assert tokens.shape == (2, 4, 16)
    assert CNN3DBaseline(3, (4, 8))(inputs).shape == (2, 3)
    assert HyperionCNNViT(3, (4, 8), 16, 1, 4)(inputs).shape == (2, 3)


def test_training_epoch_loss_smoke():
    model = CNN3DBaseline(3, (2, 4), dropout=0.0)
    inputs = torch.randn(6, 1, 4, 5, 5)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss, truth, prediction = _run_epoch(
        model, loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"), optimizer
    )
    assert np.isfinite(loss)
    assert len(truth) == len(prediction) == 6


def test_checkpoint_patch_prediction_and_tiled_geotiff_output(tmp_path):
    checkpoint_path = tmp_path / "test-only.pth"
    _random_test_checkpoint(checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path)
    assert checkpoint["scientific_validity"] is False
    prediction = predict_patch(np.ones((5, 5, 4), dtype=np.float32), checkpoint_path, "cpu")
    assert prediction["predicted_class"] in {"WW", "WS1", "WS2"}
    assert sum(prediction["probabilities"].values()) == pytest.approx(1.0)

    raw = np.ones((4, 10, 11), dtype=np.float32)
    raw[:, 0, 0] = -9999
    raster = tmp_path / "small.tif"
    _write_raster(raster, raw, tags={"SYNTHETIC": "TRUE"})
    result = predict_hyperion_scene(
        raster, checkpoint_path, tile_size=5, overlap=2, output_dir=tmp_path / "out", device="cpu"
    )
    class_raster = result["predicted_raster_path"]
    probability_raster = result["probability_raster_path"]
    assert result["scientific_validity"] is False
    with rasterio.open(class_raster) as source:
        assert source.crs.to_string() == "EPSG:4326"
        assert source.transform == from_origin(-120, 40, 0.01, 0.01)
        assert source.read(1).shape == (10, 11)
        assert source.read(1)[0, 0] == 255
        assert source.tags()["SYNTHETIC_INPUT"] == "TRUE"
    with rasterio.open(probability_raster) as source:
        assert source.count == 3
        assert source.read().shape == (3, 10, 11)


def test_atmospheric_correction_is_not_claimed_without_calibration():
    cube = np.ones((2, 2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Atmospheric correction was not applied"):
        prepare_reflectance(cube, already_surface_reflectance=False)
    unchanged, message = prepare_reflectance(cube, already_surface_reflectance=True)
    np.testing.assert_array_equal(unchanged, cube)
    assert "no correction applied" in message


def test_default_config_blocks_synthetic_supervised_training():
    with pytest.raises(ValueError, match="synthetic Hyperion demonstration data"):
        train_from_config(DEFAULT_CONFIG)


def test_tiny_synthetic_demo_training_writes_flagged_artifacts(tmp_path):
    labels = np.tile(np.arange(3, dtype=np.int64), 7)[:20]
    patches = np.random.default_rng(7).normal(size=(20, 5, 5, 4)).astype(np.float32)
    np.save(tmp_path / "patches.npy", patches)
    np.save(tmp_path / "labels.npy", labels)
    with (tmp_path / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["field_id", "longitude", "stress_label", "stress_class"]
        )
        writer.writeheader()
        names = {0: "WW", 1: "WS1", 2: "WS2"}
        for index, label in enumerate(labels):
            writer.writerow(
                {
                    "field_id": f"F{index}",
                    "longitude": index,
                    "stress_label": int(label),
                    "stress_class": names[int(label)],
                }
            )
    config = {
        "data": {
            "patches": "patches.npy",
            "labels": "labels.npy",
            "metadata": "metadata.csv",
            "synthetic_data": True,
            "ground_truth_verified": False,
        },
        "model": {
            "patch_size": 5,
            "embed_dim": 8,
            "transformer_depth": 1,
            "attention_heads": 2,
            "dropout": 0.0,
            "cnn_channels": [2, 4],
            "pca_components": None,
        },
        "training": {
            "seed": 2,
            "epochs": 1,
            "patience": 1,
            "batch_size": 4,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "allow_synthetic_demo": True,
        },
        "outputs": {"root": "out"},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    results = train_from_config(config_path)
    assert results["scientific_validity"] is False
    assert set(results["comparison"]) == {"3dcnn", "hybrid"}
    checkpoint_path = tmp_path / "out" / "demo_synthetic" / "checkpoints" / "best_hyperion_hybrid.pth"
    checkpoint = load_checkpoint(checkpoint_path)
    assert checkpoint["scientific_validity"] is False
    reevaluated = evaluate_checkpoint(config_path, checkpoint_path)
    assert reevaluated["test_samples"] == 3
