import csv

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.pearl_millet.data.dataset_loader import CLASS_NAMES, load_band_metadata, load_dataset
from models.pearl_millet.data.preprocessing import BandNormalizer
from models.pearl_millet.data.split import create_splits
from models.pearl_millet.inference import predict
from models.pearl_millet.inference.predict import predict_patch
from models.pearl_millet.models.cnn3d import Hyperspectral3DCNN
from models.pearl_millet.utils.checkpoint import save_checkpoint
from models.pearl_millet.utils.metrics import compute_metrics
from models.pearl_millet.training.trainer import _epoch


def _write_metadata(path, labels):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["stress_class", "field_id"])
        writer.writeheader()
        for index, label in enumerate(labels):
            writer.writerow(
                {"stress_class": ("WW", "WS1", "WS2")[int(label)], "field_id": f"plot-{index // 2}"}
            )


def test_loads_npy_patches_and_maps_metadata_labels(tmp_path):
    labels = np.tile(np.arange(3, dtype=np.int64), 4)
    images = np.ones((len(labels), 5, 5, 4), dtype=np.float32)
    data_path, metadata_path = tmp_path / "patches.npy", tmp_path / "metadata.csv"
    np.save(data_path, images)
    _write_metadata(metadata_path, labels)

    loaded_images, loaded_labels, rows = load_dataset(data_path, metadata_path=metadata_path)

    assert loaded_images.shape == (12, 5, 5, 4)
    np.testing.assert_array_equal(loaded_labels, labels)
    assert len(rows) == len(labels)
    assert CLASS_NAMES == {0: "WW", 1: "WS1", 2: "WS2"}


def test_loader_rejects_noncanonical_label_values(tmp_path):
    data_path = tmp_path / "patches.npy"
    np.save(data_path, np.zeros((3, 5, 5, 4), dtype=np.float32))
    labels_path = tmp_path / "labels.npy"
    np.save(labels_path, np.array([0, 1, 3]))

    with pytest.raises(ValueError, match="Unexpected label IDs"):
        load_dataset(data_path, labels_path)


def test_band_normalizer_uses_training_only_and_handles_nonfinite_values(tmp_path):
    images = np.zeros((6, 3, 3, 2), dtype=np.float32)
    images[:4, ..., 0] = 2.0
    images[:4, ..., 1] = 4.0
    images[4:, ...] = 1_000_000.0
    images[0, 0, 0, 0] = np.nan
    normalizer = BandNormalizer().fit(images, np.arange(4))

    assert normalizer.mean.tolist() == pytest.approx([2.0, 4.0])
    assert normalizer.training_invalid_value_count == 1
    transformed = normalizer.transform(images[0])
    assert transformed.shape == (1, 2, 3, 3)
    assert np.isfinite(transformed).all()
    stats_path = tmp_path / "normalization.npz"
    normalizer.save(stats_path)
    restored = BandNormalizer.load(stats_path)
    np.testing.assert_array_equal(restored.mean, normalizer.mean)
    np.testing.assert_array_equal(restored.std, normalizer.std)


def test_group_splits_are_disjoint_and_warn_about_spatial_proof():
    labels = np.tile(np.arange(3, dtype=np.int64), 100)
    metadata = [{"field_id": f"field-{index // 2}"} for index in range(len(labels))]
    split, report = create_splits(
        labels, metadata, {"train": 0.7, "validation": 0.15, "test": 0.15}, 7, "field_id"
    )

    assert sum(map(len, split.values())) == len(labels)
    assert report["group_disjoint"] is True
    assert report["spatial_independence_established"] is False
    assert set(metadata[i]["field_id"] for i in split["train"]).isdisjoint(
        set(metadata[i]["field_id"] for i in split["test"])
    )


def test_unique_plot_ids_use_disjoint_spatial_coordinate_blocks():
    labels = np.tile(np.arange(3, dtype=np.int64), 100)
    metadata = [
        {"field_id": f"unique-{index}", "longitude": str(index)}
        for index in range(len(labels))
    ]
    split, report = create_splits(
        labels,
        metadata,
        {"train": 0.7, "validation": 0.15, "test": 0.15},
        7,
        "field_id",
        "longitude",
    )

    assert report["method"] == "contiguous spatial blocks by longitude"
    assert report["spatial_blocks_disjoint"] is True
    train_max = max(float(metadata[index]["longitude"]) for index in split["train"])
    validation_min = min(float(metadata[index]["longitude"]) for index in split["validation"])
    validation_max = max(float(metadata[index]["longitude"]) for index in split["validation"])
    test_min = min(float(metadata[index]["longitude"]) for index in split["test"])
    assert train_max < validation_min <= validation_max < test_min


def test_model_loss_checkpoint_and_single_patch_inference(tmp_path, monkeypatch):
    model_config = {
        "input_bands": 4,
        "num_classes": 3,
        "channels": [4, 8],
        "kernel_size": 3,
        "dropout": 0.1,
    }
    model = Hyperspectral3DCNN(**model_config)
    inputs = torch.randn(2, 1, 4, 5, 5)
    labels = torch.tensor([0, 2])
    logits = model(inputs)
    assert logits.shape == (2, 3)
    assert torch.isfinite(torch.nn.CrossEntropyLoss()(logits, labels))
    metrics = compute_metrics(labels.tolist(), logits.argmax(1).tolist(), CLASS_NAMES)
    assert len(metrics["confusion_matrix"]) == 3

    checkpoint_path = tmp_path / "checkpoint.pth"
    state = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "class_mapping": CLASS_NAMES,
        "normalization": {
            "mean": [0.0] * 4,
            "std": [1.0] * 4,
            "remove_bands": [],
            "training_invalid_value_count": 0,
        },
        "dataset_metadata": {"patch_shape": [5, 5, 4]},
    }
    save_checkpoint(checkpoint_path, state)
    monkeypatch.setattr(predict, "DEFAULT_CHECKPOINT", checkpoint_path)
    result = predict_patch(np.zeros((5, 5, 4), dtype=np.float32), device="cpu")
    assert result["predicted_class"] in {"WW", "WS1", "WS2"}
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Expected 4 bands"):
        predict_patch(np.zeros((5, 5, 3), dtype=np.float32), checkpoint_path, device="cpu")


def test_training_and_validation_epoch_smoke():
    model = Hyperspectral3DCNN(input_bands=4, channels=[2, 4], dropout=0.1)
    inputs = torch.randn(6, 1, 4, 5, 5)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    train_loss, train_true, train_pred = _epoch(
        model, loader, loss_fn, torch.device("cpu"), optimizer=optimizer, amp=False
    )
    validation_loss, validation_true, validation_pred = _epoch(
        model, loader, loss_fn, torch.device("cpu")
    )

    assert np.isfinite(train_loss) and np.isfinite(validation_loss)
    assert len(train_true) == len(train_pred) == len(validation_true) == len(validation_pred) == 6


def test_band_metadata_checks_band_count_and_order(tmp_path):
    path = tmp_path / "bands.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["sensor_name", "band_index", "band_name", "wavelength_nm", "quality_usable"],
        )
        writer.writeheader()
        writer.writerows(
        [
            {"sensor_name": "UAV", "band_index": 1, "band_name": "b1", "wavelength_nm": 400, "quality_usable": "True"},
            {"sensor_name": "UAV", "band_index": 2, "band_name": "b2", "wavelength_nm": 402, "quality_usable": "False"},
            ]
        )
    result = load_band_metadata(path, "UAV", 2)
    assert result["wavelength_nm"] == [400.0, 402.0]
    assert result["source_unusable_band_indices"] == [1]
    with pytest.raises(ValueError, match="expected 3"):
        load_band_metadata(path, "UAV", 3)
