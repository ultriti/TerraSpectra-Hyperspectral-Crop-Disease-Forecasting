"""Validate all generated TerraSpectra files and write a complete text report."""

from __future__ import annotations

import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
COUNT = 3000
PATCH = (25, 25)
LABELS = (0, 1, 2)
LABEL_NAMES = ("WW", "WS1", "WS2")
METADATA_COLUMNS = [
    "sample_id",
    "field_id",
    "latitude",
    "longitude",
    "observation_date",
    "crop_type",
    "stress_class",
    "stress_label",
    "stress_severity",
    "water_status",
    "sensor_name",
    "split",
]
DATASETS = (
    {
        "folder": "Pearl_Millet_UAV",
        "prefix": "pearl_millet",
        "x_name": "pearl_millet_X.npy",
        "y_name": "pearl_millet_y.npy",
        "meta_name": "pearl_millet_metadata.csv",
        "npz_name": "pearl_millet_dataset.npz",
        "bands": 282,
        "sensor": "UAV",
    },
    {
        "folder": "Hyperion_Satellite",
        "prefix": "hyperion",
        "x_name": "hyperion_X.npy",
        "y_name": "hyperion_y.npy",
        "meta_name": "hyperion_metadata.csv",
        "npz_name": "hyperion_dataset.npz",
        "bands": 220,
        "sensor": "Hyperion",
        "tif_name": "hyperion_synthetic.tif",
    },
    {
        "folder": "Sentinel2_Satellite",
        "prefix": "sentinel2",
        "x_name": "sentinel2_X.npy",
        "y_name": "sentinel2_y.npy",
        "meta_name": "sentinel2_metadata.csv",
        "npz_name": "sentinel2_dataset.npz",
        "bands": 13,
        "sensor": "Sentinel-2",
        "tif_name": "sentinel2_synthetic.tif",
    },
)
SENTINEL_BANDS = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B10", "B11", "B12",
]


class Report:
    def __init__(self) -> None:
        self.lines = [
            "TerraSpectra synthetic dataset validation report",
            "DISCLAIMER: generated demonstration data, not real EO observations.",
            f"Generated: {datetime.now(timezone.utc).isoformat()}",
            f"Package: {ROOT}",
            "",
        ]
        self.passed = 0
        self.failed = 0

    def check(self, condition: bool, description: str, detail: str = "") -> None:
        status = "PASS" if condition else "FAIL"
        self.lines.append(f"[{status}] {description}" + (f" — {detail}" if detail else ""))
        if condition:
            self.passed += 1
        else:
            self.failed += 1

    def section(self, title: str) -> None:
        self.lines.extend(["", f"## {title}"])

    def save_and_print(self) -> None:
        self.lines.extend(
            [
                "",
                f"SUMMARY: {self.passed + self.failed} checks, {self.passed} passed, "
                f"{self.failed} failed — "
                f"{'ALL CHECKS PASSED' if self.failed == 0 else 'VALIDATION FAILED'}",
            ]
        )
        content = "\n".join(self.lines) + "\n"
        report_path = ROOT / "Validation" / "validation_report.txt"
        report_path.write_text(content, encoding="utf-8")
        print(content, end="")


def _npz_array_header(archive: zipfile.ZipFile, name: str) -> tuple[tuple, str]:
    with archive.open(f"{name}.npy") as member:
        version = np.lib.format.read_magic(member)
        if version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(member)
        elif version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(member)
        else:
            raise ValueError(f"Unsupported npy format in NPZ: {version}")
    return shape, np.dtype(dtype).name


def _validate_dataset(report: Report, config: dict) -> tuple[pd.DataFrame, np.ndarray]:
    report.section(config["sensor"])
    folder = ROOT / config["folder"]
    x_path = folder / config["x_name"]
    y_path = folder / config["y_name"]
    metadata_path = folder / config["meta_name"]
    npz_path = folder / config["npz_name"]
    required = (x_path, y_path, metadata_path, npz_path)
    report.check(all(path.is_file() for path in required), "Required dataset files exist")
    if not all(path.is_file() for path in required):
        return pd.DataFrame(columns=METADATA_COLUMNS), np.array([], dtype=np.int64)

    x = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    metadata = pd.read_csv(metadata_path)
    expected_shape = (COUNT, PATCH[0], PATCH[1], config["bands"])
    report.check(x.shape == expected_shape, "X has exact required shape", str(x.shape))
    report.check(x.dtype.kind == "f", "X uses a floating-point dtype", str(x.dtype))
    report.check(y.shape == (COUNT,), "y has exactly 3000 labels", str(y.shape))
    report.check(y.dtype.kind in "iu", "y uses integer labels", str(y.dtype))
    report.check(len(metadata) == COUNT, "Metadata has exactly 3000 rows", str(len(metadata)))
    report.check(list(metadata.columns) == METADATA_COLUMNS, "Metadata column order matches specification")
    report.check(not metadata.isna().any().any(), "Metadata contains no missing values")
    report.check(metadata["sensor_name"].eq(config["sensor"]).all(), "Metadata sensor name is consistent")
    report.check(np.array_equal(metadata["stress_label"].to_numpy(), y), "Metadata labels equal y")
    expected_class_names = np.asarray(LABEL_NAMES, dtype=object)[np.asarray(y, dtype=np.int64)]
    report.check(
        np.array_equal(metadata["stress_class"].to_numpy(), expected_class_names),
        "Stress class names match labels",
    )
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=3)
    report.check(np.array_equal(counts, [1000, 1000, 1000]), "Class distribution is 1000/1000/1000", str(counts.tolist()))
    report.check(set(np.unique(y).tolist()) == set(LABELS), "Labels are exactly {0, 1, 2}")

    finite = True
    low, high = float("inf"), float("-inf")
    for start in range(0, COUNT, 32):
        block = np.asarray(x[start : start + 32])
        if not np.isfinite(block).all():
            finite = False
            break
        low = min(low, float(block.min()))
        high = max(high, float(block.max()))
    report.check(finite, "All reflectance values are finite", f"range [{low:.5f}, {high:.5f}]")
    report.check(low >= 0.0 and high <= 1.0, "Reflectance-like values are within [0, 1]")

    required_npz = {"X", "y", "sample_id", "wavelengths_nm"}
    if config["sensor"] == "Hyperion":
        required_npz.update({"band_quality_mask", "sample_quality_mask"})
    if config["sensor"] == "Sentinel-2":
        required_npz.add("band_names")
    try:
        with zipfile.ZipFile(npz_path) as archive:
            keys = {name[:-4] for name in archive.namelist() if name.endswith(".npy")}
            report.check(required_npz.issubset(keys), "NPZ contains required arrays", ", ".join(sorted(keys)))
            npz_shape, _ = _npz_array_header(archive, "X")
            y_shape, _ = _npz_array_header(archive, "y")
            report.check(npz_shape == expected_shape, "NPZ X shape matches NPY shape", str(npz_shape))
            report.check(y_shape == (COUNT,), "NPZ y shape is correct", str(y_shape))
            with archive.open("y.npy") as member:
                npz_y = np.lib.format.read_array(member, allow_pickle=False)
            report.check(np.array_equal(npz_y, y), "NPZ y equals y.npy")
            with archive.open("sample_id.npy") as member:
                npz_ids = np.lib.format.read_array(member, allow_pickle=False)
            report.check(
                np.array_equal(npz_ids.astype(str), metadata["sample_id"].to_numpy(dtype=str)),
                "NPZ sample IDs equal metadata",
            )
            if config["sensor"] == "Hyperion":
                band_mask = np.load(folder / "hyperion_quality_mask.npy", mmap_mode="r")
                report.check(band_mask.shape == (COUNT, config["bands"]), "Hyperion per-sample quality mask shape", str(band_mask.shape))
                report.check(band_mask.dtype.kind == "b", "Hyperion quality mask uses booleans")
                report.check(not bool(np.asarray(band_mask).all()), "Hyperion per-sample mask flags unusable bands")
                with archive.open("band_quality_mask.npy") as member:
                    static_mask = np.lib.format.read_array(member, allow_pickle=False)
                report.check(
                    static_mask.shape == (config["bands"],) and not bool(static_mask.all()),
                    "Hyperion static band mask flags unusable bands",
                    f"{int(static_mask.sum())}/{config['bands']} usable",
                )
            if config["sensor"] == "Sentinel-2":
                with archive.open("band_names.npy") as member:
                    band_names = np.lib.format.read_array(member, allow_pickle=False).astype(str).tolist()
                report.check(band_names == SENTINEL_BANDS, "Sentinel-2 band order matches specification", str(band_names))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        report.check(False, "NPZ archive integrity and members", str(exc))

    return metadata, np.asarray(y)


def _validate_geotiff(report: Report, config: dict) -> None:
    path = ROOT / config["folder"] / config["tif_name"]
    if not path.is_file():
        report.check(False, f"{config['sensor']} GeoTIFF exists")
        return
    try:
        with rasterio.open(path) as src:
            report.check(src.crs is not None and src.crs.to_epsg() == 32644, f"{config['sensor']} GeoTIFF has EPSG:32644 CRS", str(src.crs))
            report.check(src.transform is not None and src.transform != rasterio.Affine.identity(), f"{config['sensor']} GeoTIFF has a geotransform", str(src.transform))
            report.check(src.count == config["bands"], f"{config['sensor']} GeoTIFF band count is correct", str(src.count))
            report.check((src.height, src.width) == PATCH, f"{config['sensor']} GeoTIFF dimensions are 25x25", f"{src.width}x{src.height}")
            report.check(src.nodata == -9999.0, f"{config['sensor']} GeoTIFF has nodata metadata", str(src.nodata))
            tags = src.tags()
            report.check(tags.get("SYNTHETIC") == "TRUE" and tags.get("NOT_REAL_IMAGERY") == "TRUE", f"{config['sensor']} GeoTIFF is prominently tagged synthetic")
            expected_names = (
                SENTINEL_BANDS
                if config["sensor"] == "Sentinel-2"
                else [f"HYP_{i + 1:03d}" for i in range(config["bands"])]
            )
            report.check(list(src.descriptions) == expected_names, f"{config['sensor']} GeoTIFF band descriptions are present and ordered")
            values = src.read()
            report.check(bool(np.isfinite(values).all()), f"{config['sensor']} GeoTIFF pixel values are finite")
    except (rasterio.errors.RasterioError, OSError, ValueError) as exc:
        report.check(False, f"{config['sensor']} GeoTIFF opens with valid metadata", str(exc))


def _validate_cross_dataset(
    report: Report,
    metadata_frames: list[pd.DataFrame],
    labels: list[np.ndarray],
) -> None:
    report.section("Cross-dataset consistency")
    if len(metadata_frames) != 3 or any(frame.empty for frame in metadata_frames):
        report.check(False, "All three metadata files loaded")
        return
    first = metadata_frames[0]
    shared_columns = [
        "sample_id",
        "field_id",
        "latitude",
        "longitude",
        "observation_date",
        "crop_type",
        "stress_class",
        "stress_label",
        "stress_severity",
        "water_status",
        "split",
    ]
    for name, frame in zip(("Hyperion", "Sentinel-2"), metadata_frames[1:], strict=True):
        for column in shared_columns:
            report.check(
                first[column].equals(frame[column]),
                f"{column} identical for UAV and {name}",
            )
    report.check(all(np.array_equal(labels[0], other) for other in labels[1:]), "Labels identical across all sensors")

    gt_path = ROOT / "Ground_Truth" / "ground_truth.csv"
    gt_columns = [
        "sample_id", "field_id", "latitude", "longitude", "observation_date",
        "crop_type", "verified_condition", "stress_label", "stress_severity", "water_status",
    ]
    if gt_path.is_file():
        ground_truth = pd.read_csv(gt_path)
        report.check(list(ground_truth.columns) == gt_columns, "Ground-truth columns match specification")
        report.check(len(ground_truth) == COUNT and not ground_truth.isna().any().any(), "Ground truth has 3000 complete rows")
        for column in gt_columns:
            expected = "stress_class" if column == "verified_condition" else column
            if column == "verified_condition":
                values = np.asarray(
                    ["Well-watered / Healthy", "Moderate water stress", "Severe water stress"],
                    dtype=object,
                )[ground_truth["stress_label"].to_numpy(dtype=int)]
                report.check(np.array_equal(ground_truth[column].to_numpy(), values), "Ground-truth verified condition agrees with label")
            else:
                report.check(ground_truth[column].equals(first[expected]), f"Ground truth matches UAV metadata: {column}")
    else:
        report.check(False, "Ground-truth reference CSV exists")

    splits = first.groupby("field_id")["split"].nunique()
    report.check(bool(splits.eq(1).all()), "Each field belongs to exactly one split")
    split_counts = first.drop_duplicates("field_id")["split"].value_counts().to_dict()
    report.check(
        split_counts == {"train": 2100, "validation": 450, "test": 450},
        "Field-level split is 70/15/15",
        str(split_counts),
    )
    per_class = first.groupby(["stress_label", "split"]).size().unstack(fill_value=0)
    report.check(
        per_class.loc[0].to_dict() == {"test": 150, "train": 700, "validation": 150}
        and per_class.loc[1].to_dict() == {"test": 150, "train": 700, "validation": 150}
        and per_class.loc[2].to_dict() == {"test": 150, "train": 700, "validation": 150},
        "Each split contains all classes with stratified counts",
    )
    report.check(first["sample_id"].is_unique and first["field_id"].is_unique, "Sample and field IDs are unique")
    report.check(
        first["latitude"].between(12.5, 19.5).all()
        and first["longitude"].between(76.5, 85.0).all(),
        "Fictional field coordinates fall within Andhra Pradesh bounds",
    )


def _validate_geojson(report: Report, metadata: pd.DataFrame) -> None:
    report.section("Synthetic field boundaries")
    path = ROOT / "Ground_Truth" / "synthetic_field_boundaries.geojson"
    if not path.is_file():
        report.check(False, "Synthetic field GeoJSON exists")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    features = data.get("features", [])
    field_ids = [feature.get("properties", {}).get("field_id") for feature in features]
    report.check(data.get("synthetic") is True, "GeoJSON collection is marked synthetic")
    report.check(len(features) == COUNT, "GeoJSON contains one boundary for each field", str(len(features)))
    report.check(set(field_ids) == set(metadata["field_id"]), "GeoJSON field IDs match dataset metadata")
    points_inside = True
    for feature in features:
        props = feature["properties"]
        row = metadata.loc[metadata["field_id"] == props.get("field_id")]
        ring = feature["geometry"]["coordinates"][0]
        if len(row) != 1:
            points_inside = False
            break
        lon, lat = float(row.iloc[0]["longitude"]), float(row.iloc[0]["latitude"])
        if not (
            min(point[0] for point in ring) <= lon <= max(point[0] for point in ring)
            and min(point[1] for point in ring) <= lat <= max(point[1] for point in ring)
        ):
            points_inside = False
            break
        if props.get("synthetic") is not True:
            points_inside = False
            break
    report.check(points_inside, "Every sample coordinate lies within its synthetic field boundary")


def _validate_support_files(report: Report) -> None:
    report.section("Supporting files")
    required = [
        "Metadata/spectral_signatures.csv",
        "Metadata/band_information.csv",
        "Metadata/dataset_statistics.csv",
        "Visualizations/spectral_signatures.png",
        "Ground_Truth/simulation_parameters.csv",
        "README.md",
        "requirements.txt",
        "scripts/generate_all.py",
    ]
    for relative in required:
        path = ROOT / relative
        report.check(path.is_file() and path.stat().st_size > 0, f"{relative} exists and is non-empty")
    signatures = pd.read_csv(ROOT / "Metadata" / "spectral_signatures.csv")
    report.check(set(signatures["stress_class"]) == set(LABEL_NAMES), "Spectral signatures cover WW, WS1, WS2")
    report.check(set(signatures["sensor_name"]) == {"UAV", "Hyperion", "Sentinel-2"}, "Spectral signatures cover all sensors")


def main() -> int:
    report = Report()
    metadata_frames = []
    labels = []
    for config in DATASETS:
        metadata, y = _validate_dataset(report, config)
        metadata_frames.append(metadata)
        labels.append(y)
        if "tif_name" in config:
            _validate_geotiff(report, config)
    if metadata_frames and not metadata_frames[0].empty:
        _validate_cross_dataset(report, metadata_frames, labels)
        _validate_geojson(report, metadata_frames[0])
    else:
        report.section("Cross-dataset consistency")
        report.check(False, "All metadata files loaded; cross-dataset checks skipped")
    _validate_support_files(report)
    report.save_and_print()
    return 0 if report.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
