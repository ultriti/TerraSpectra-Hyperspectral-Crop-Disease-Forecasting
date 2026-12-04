import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from models.sentinel2.data.band_processor import DEFAULT_MODEL_BANDS, SENTINEL2_INPUT_BANDS
from models.sentinel2.data.cloud_masking import qa60_clear_mask, scl_clear_mask
from models.sentinel2.data.feature_engineering import build_feature_cube
from models.sentinel2.data.indices import vegetation_indices
from models.sentinel2.data.normalization import PerBandStandardizer
from models.sentinel2.data.patch_extractor import extract_labeled_patches
from models.sentinel2.data.scene_loader import Sentinel2Scene, load_sentinel2_scene
from models.sentinel2.data.sentinel_metadata import read_l2a_metadata
from models.sentinel2.geospatial.ground_truth_matcher import match_ground_truth_to_scene
from models.sentinel2.geospatial.spatial_split import make_spatial_splits
from models.sentinel2.inference.predict_patch import predict_patch
from models.sentinel2.inference.predict_scene import predict_scene
from models.sentinel2.models.cnn2d import Sentinel2CNN2D
from models.sentinel2.models.feature_vectors import summarize_patches
from models.sentinel2.models.random_forest import build_random_forest
from models.sentinel2.models.xgboost_model import build_xgboost
from models.sentinel2.training.evaluate import CLASS_NAMES, classification_metrics
from models.sentinel2.utils.checkpoint import save_estimator
from models.sentinel2.utils.errors import Sentinel2DataError, TrainingBlockedError
from models.sentinel2.utils.provenance import assert_training_provenance


def _write_stack(path: Path, descriptions=SENTINEL2_INPUT_BANDS):
    import rasterio
    from rasterio.transform import from_origin

    profile = {
        "driver": "GTiff",
        "height": 9,
        "width": 9,
        "count": len(descriptions),
        "dtype": "float32",
        "crs": "EPSG:32644",
        "transform": from_origin(500000, 1900000, 20, 20),
    }
    with rasterio.open(path, "w", **profile) as output:
        for index, name in enumerate(descriptions, start=1):
            output.write(np.full((9, 9), index / 100, dtype=np.float32), index)
            output.set_band_description(index, name)


def test_model_band_selection_excludes_b10():
    cube = np.arange(13, dtype=np.float32).reshape(1, 1, 13)
    selected, names = build_feature_cube(
        cube, SENTINEL2_INPUT_BANDS, include_indices=False
    )
    assert names == DEFAULT_MODEL_BANDS
    assert selected[0, 0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]


def test_vegetation_indices_and_zero_denominators():
    cube = np.ones((1, 1, 13), dtype=np.float32)
    cube[..., SENTINEL2_INPUT_BANDS.index("B08")] = 0.6
    cube[..., SENTINEL2_INPUT_BANDS.index("B04")] = 0.2
    indices, names = vegetation_indices(cube, SENTINEL2_INPUT_BANDS)
    assert names == ("NDVI", "NDWI", "NDRE", "EVI")
    assert np.isfinite(indices).all()
    zero, _ = vegetation_indices(
        np.zeros_like(cube), SENTINEL2_INPUT_BANDS, names=("NDVI",)
    )
    assert np.isnan(zero).all()


def test_standardizer_uses_training_pixels_only():
    features = np.stack([
        np.ones((2, 2, 1), dtype=np.float32),
        np.full((2, 2, 1), 100.0, dtype=np.float32),
    ])
    standardizer = PerBandStandardizer().fit(features, [0])
    assert standardizer.mean_.tolist() == [1.0]
    assert standardizer.transform(features)[1, 0, 0, 0] == pytest.approx(99.0)


def test_cloud_masks_discard_scl_and_qa60_clouds():
    scl = np.asarray([[4, 1, 3, 8, 9, 10, 11, 0]], dtype=np.uint8)
    assert scl_clear_mask(scl).tolist() == [
        [True, False, False, False, False, False, False, False]
    ]
    qa60 = np.asarray([[0, 1 << 10, 1 << 11]], dtype=np.uint16)
    assert qa60_clear_mask(qa60).tolist() == [[True, False, False]]


def test_scene_loader_checks_band_order_and_drops_b10(tmp_path):
    stack = tmp_path / "stack.tif"
    _write_stack(stack)
    scene = load_sentinel2_scene(stack, reflectance_scale_factor=1.0)
    assert scene.reflectance.shape == (9, 9, 12)
    assert scene.band_names == DEFAULT_MODEL_BANDS
    assert "B10" not in scene.band_names
    assert scene.reflectance[0, 0].tolist() == pytest.approx(
        [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.13]
    )
    malformed = tmp_path / "wrong_order.tif"
    _write_stack(malformed, tuple(reversed(SENTINEL2_INPUT_BANDS)))
    with pytest.raises(Sentinel2DataError, match="Unexpected stack band order"):
        load_sentinel2_scene(malformed)


def test_individual_band_alignment_uses_b05_grid(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    paths = {}
    for band in DEFAULT_MODEL_BANDS:
        resolution = 20 if band == "B05" else 10
        size = 5 if resolution == 20 else 10
        path = tmp_path / f"{band}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=size,
            width=size,
            count=1,
            dtype="uint16",
            crs="EPSG:32644",
            transform=from_origin(500000, 1900000, resolution, resolution),
        ) as output:
            output.write(np.full((size, size), 1000, dtype=np.uint16), 1)
        paths[band] = path
    scene = load_sentinel2_scene(paths, reflectance_scale_factor=10000)
    assert scene.reflectance.shape == (5, 5, 12)
    assert scene.resolution == (20.0, 20.0)
    assert scene.reflectance[2, 2, 0] == pytest.approx(0.1)


def test_scene_loader_applies_scl_cloud_and_defective_pixel_mask(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    stack, scl_path = tmp_path / "stack.tif", tmp_path / "scl.tif"
    _write_stack(stack)
    scl = np.full((9, 9), 4, dtype=np.uint8)
    scl[0, 0], scl[0, 1], scl[0, 2] = 9, 1, 0
    with rasterio.open(
        scl_path,
        "w",
        driver="GTiff",
        height=9,
        width=9,
        count=1,
        dtype="uint8",
        crs="EPSG:32644",
        transform=from_origin(500000, 1900000, 20, 20),
        nodata=0,
    ) as output:
        output.write(scl, 1)
    scene = load_sentinel2_scene(
        stack,
        reflectance_scale_factor=1.0,
        cloud_mask_path=scl_path,
        cloud_type="SCL",
    )
    assert scene.cloud_mask_applied
    assert not scene.valid_mask[0, 0]
    assert not scene.valid_mask[0, 1]
    assert not scene.valid_mask[0, 2]
    assert scene.valid_mask[1, 1]


def test_l2a_metadata_reads_quantification_and_band_offsets(tmp_path):
    path = tmp_path / "MTD_MSIL2A.xml"
    path.write_text(
        "<root><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>"
        '<BOA_ADD_OFFSET band_id="0">-1000</BOA_ADD_OFFSET></root>',
        encoding="utf-8",
    )
    metadata = read_l2a_metadata(path)
    assert metadata.quantification_value == 10000
    assert metadata.band_offsets_dn == {"B01": -1000.0}


def test_spatial_splits_are_complete_and_group_disjoint():
    import pandas as pd

    metadata = pd.DataFrame({"field_id": [f"field-{i}" for i in range(60)]})
    labels = np.tile(np.asarray([0, 1, 2]), 20)
    with pytest.warns(RuntimeWarning, match="field identifier"):
        splits = make_spatial_splits(
            metadata, labels, seed=3, spatial_block_size_m=None
        )
    joined = np.concatenate(tuple(splits.values()))
    assert sorted(joined.tolist()) == list(range(len(labels)))
    groups = {name: set(metadata.iloc[idx]["field_id"]) for name, idx in splits.items()}
    assert not (groups["train"] & groups["validation"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["validation"] & groups["test"])


def test_ground_truth_matches_exact_scene_date_and_field():
    import geopandas as gpd
    from rasterio.transform import from_origin
    from shapely.geometry import Point, box

    point = Point(500050, 1899950)
    labels = gpd.GeoDataFrame(
        [{
            "sample_id": "sample-1",
            "scene_id": "scene-1",
            "acquisition_date": "2025-05-14",
            "field_id": "field-1",
            "stress_label": 1,
            "geometry": point,
        }],
        crs="EPSG:32644",
    )
    boundaries = gpd.GeoDataFrame(
        [{
            "field_id": "field-1",
            "geometry": box(500000, 1899900, 500100, 1900000),
        }],
        crs="EPSG:32644",
    )
    kwargs = {
        "scene_crs": "EPSG:32644",
        "scene_transform": from_origin(500000, 1900000, 20, 20),
        "scene_shape": (10, 10),
    }
    result = match_ground_truth_to_scene(
        labels,
        boundaries,
        scene_id="scene-1",
        acquisition_date="2025-05-14",
        **kwargs,
    )
    assert result.iloc[0]["row"] == 2
    assert result.iloc[0]["col"] == 2
    assert result.iloc[0]["field_geometry"].equals(boundaries.iloc[0].geometry)
    with pytest.raises(Sentinel2DataError, match="No ground-truth observations"):
        match_ground_truth_to_scene(
            labels,
            boundaries,
            scene_id="wrong",
            acquisition_date="2025-05-14",
            **kwargs,
        )


def test_patch_extractor_enforces_validity_and_field_coverage():
    import pandas as pd
    from rasterio.transform import from_origin
    from shapely.geometry import box

    scene = Sentinel2Scene(
        np.ones((9, 9, 12), dtype=np.float32),
        np.ones((9, 9), dtype=bool),
        DEFAULT_MODEL_BANDS,
        "EPSG:32644",
        from_origin(500000, 1900000, 20, 20),
        {},
        (20.0, 20.0),
    )
    matches = pd.DataFrame([{
        "row": 4,
        "col": 4,
        "stress_label": 2,
        "field_id": "field-1",
        "field_geometry": box(499900, 1899800, 500200, 1900000),
    }])
    extracted = extract_labeled_patches(scene, matches, patch_size=3)
    assert extracted.patches.shape == (1, 3, 3, 12)
    assert extracted.valid_masks.all()
    assert extracted.labels.tolist() == [2]


def test_cnn_forward_loss_and_metric_class_mapping():
    model = Sentinel2CNN2D(input_channels=16, channels=(8, 16), dropout=0.1)
    inputs = torch.randn(4, 16, 25, 25)
    labels = torch.tensor([0, 1, 2, 0])
    logits = model(inputs)
    loss = torch.nn.CrossEntropyLoss()(logits, labels)
    assert logits.shape == (4, 3)
    assert torch.isfinite(loss)
    assert CLASS_NAMES == ("WW", "WS1", "WS2")
    assert "macro_f1" in classification_metrics(labels.numpy(), logits.argmax(1).numpy())


def test_xgboost_smoke_fit_and_probabilities():
    rng = np.random.default_rng(5)
    features = rng.normal(size=(30, 6)).astype(np.float32)
    labels = np.tile(np.asarray([0, 1, 2]), 10)
    model = build_xgboost(n_estimators=3, max_depth=2, seed=4)
    model.fit(features, labels)
    probabilities = model.predict_proba(features[:2])
    assert probabilities.shape == (2, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_rf_checkpoint_and_single_patch_prediction(tmp_path):
    rng = np.random.default_rng(12)
    patches = rng.uniform(
        0.05, 0.7, size=(3, 5, 5, len(DEFAULT_MODEL_BANDS))
    ).astype(np.float32)
    features, names = build_feature_cube(patches, DEFAULT_MODEL_BANDS)
    scaler = PerBandStandardizer().fit(features, [0, 1, 2])
    normalized = scaler.transform(features)
    scaler_path = tmp_path / "normalization.npz"
    scaler.save(scaler_path, names)
    model = build_random_forest(n_estimators=5, seed=4).fit(
        summarize_patches(normalized), np.asarray([0, 1, 2])
    )
    metadata = {
        "input_bands": list(DEFAULT_MODEL_BANDS),
        "feature_names": list(names),
        "patch_size": 5,
        "minimum_valid_fraction": 0.8,
        "normalization_artifact": str(scaler_path),
        "class_mapping": {0: "WW", 1: "WS1", 2: "WS2"},
    }
    checkpoint = tmp_path / "rf.joblib"
    save_estimator(checkpoint, model, metadata)
    result = predict_patch(patches[0], checkpoint)
    assert result["predicted_class"] in {"WW", "WS1", "WS2"}
    assert set(result["probabilities"]) == {"WW", "WS1", "WS2"}
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)


def test_tiled_scene_inference_returns_geospatial_class_map(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    rng = np.random.default_rng(7)
    patches = rng.uniform(0.1, 0.8, size=(6, 3, 3, 12)).astype(np.float32)
    features, names = build_feature_cube(patches, DEFAULT_MODEL_BANDS)
    scaler = PerBandStandardizer().fit(features, range(6))
    normalized = scaler.transform(features)
    model = build_random_forest(n_estimators=5, seed=4).fit(
        summarize_patches(normalized), np.asarray([0, 1, 2, 0, 1, 2])
    )
    scaler_path = tmp_path / "normalization.npz"
    scaler.save(scaler_path, names)
    metadata = {
        "input_bands": list(DEFAULT_MODEL_BANDS),
        "feature_names": list(names),
        "patch_size": 3,
        "minimum_valid_fraction": 0.8,
        "normalization_artifact": str(scaler_path),
        "class_mapping": {0: "WW", 1: "WS1", 2: "WS2"},
    }
    checkpoint = tmp_path / "rf.joblib"
    save_estimator(checkpoint, model, metadata)
    scene = Sentinel2Scene(
        np.full((7, 7, 12), 0.3, dtype=np.float32),
        np.ones((7, 7), dtype=bool),
        DEFAULT_MODEL_BANDS,
        rasterio.crs.CRS.from_epsg(32644),
        from_origin(500000, 1900000, 20, 20),
        {},
        (20.0, 20.0),
        cloud_mask_applied=True,
    )
    result = predict_scene(scene, checkpoint, tile_size=3, batch_size=2)
    assert result["class_map"].shape == (7, 7)
    assert result["valid_prediction_pixels"] == 25
    assert set(result["acreage_by_class"]) == {0, 1, 2}


def test_training_provenance_guard_fails_closed():
    with pytest.raises(TrainingBlockedError, match="synthetic"):
        assert_training_provenance(
            synthetic_data=True,
            ground_truth_verified=True,
            ground_truth_columns={"scene_id", "acquisition_date"},
        )
    with pytest.raises(TrainingBlockedError, match="scene_id and acquisition_date"):
        assert_training_provenance(
            synthetic_data=False,
            ground_truth_verified=True,
            ground_truth_columns={"field_id", "stress_label"},
        )