"""Generate the reproducible, entirely synthetic TerraSpectra dataset package."""

from __future__ import annotations

import csv
import json
import math
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform as transform_coordinates
from scipy.ndimage import gaussian_filter, gaussian_filter1d


ROOT = Path(__file__).resolve().parents[1]
SEED = 20250815
SAMPLE_COUNT = 3000
PATCH_SIZE = 25
BATCH_SIZE = 16
CLASS_NAMES = ("WW", "WS1", "WS2")
CLASS_DESCRIPTIONS = (
    "Well-watered / Healthy",
    "Moderate water stress",
    "Severe water stress",
)
SEVERITIES = ("Healthy", "Moderate", "Severe")
WATER_STATUSES = ("Well-watered", "Water stressed", "Water stressed")
METADATA_COLUMNS = (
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
)
SENSORS = (
    {
        "key": "uav",
        "folder": "Pearl_Millet_UAV",
        "prefix": "pearl_millet",
        "dataset_name": "TerraSpectra_PearlMillet_UAV",
        "sensor_name": "UAV",
        "bands": 282,
        "wavelengths": np.linspace(400.0, 1000.0, 282, dtype=np.float32),
        "fwhm": 2.1,
        "noise": 0.004,
    },
    {
        "key": "hyperion",
        "folder": "Hyperion_Satellite",
        "prefix": "hyperion",
        "dataset_name": "TerraSpectra_Hyperion_Satellite",
        "sensor_name": "Hyperion",
        "bands": 220,
        "wavelengths": np.linspace(357.0, 2570.0, 220, dtype=np.float32),
        "fwhm": 10.0,
        "noise": 0.012,
    },
    {
        "key": "sentinel2",
        "folder": "Sentinel2_Satellite",
        "prefix": "sentinel2",
        "dataset_name": "TerraSpectra_Sentinel2_Satellite",
        "sensor_name": "Sentinel-2",
        "bands": 13,
        "wavelengths": np.array(
            [443, 490, 560, 665, 705, 740, 783, 842, 865, 945, 1375, 1610, 2190],
            dtype=np.float32,
        ),
        "fwhm": 20.0,
        "noise": 0.006,
        "band_names": (
            "B01", "B02", "B03", "B04", "B05", "B06", "B07",
            "B08", "B8A", "B09", "B10", "B11", "B12",
        ),
    },
)


def _make_dirs() -> None:
    for folder in (
        "Pearl_Millet_UAV",
        "Hyperion_Satellite",
        "Sentinel2_Satellite",
        "Ground_Truth",
        "Metadata",
        "Validation",
        "Visualizations",
        "scripts",
    ):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)


def _ground_truth() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(SEED)
    labels = np.repeat(np.arange(3, dtype=np.int64), SAMPLE_COUNT // 3)
    order = rng.permutation(SAMPLE_COUNT)
    labels = labels[order]
    split = np.empty(SAMPLE_COUNT, dtype=object)
    for label in range(3):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        split[indices[:700]] = "train"
        split[indices[700:850]] = "validation"
        split[indices[850:]] = "test"

    sample_indices = np.arange(SAMPLE_COUNT)
    rows = sample_indices // 60
    columns = sample_indices % 60
    latitude = 16.48 + (24.5 - rows) * 0.004 + rng.uniform(-0.00015, 0.00015, SAMPLE_COUNT)
    longitude = 80.55 + (columns - 29.5) * 0.004 + rng.uniform(-0.00015, 0.00015, SAMPLE_COUNT)
    start = date(2025, 8, 15)
    date_offsets = rng.integers(0, 46, SAMPLE_COUNT)
    dates = [(start + timedelta(days=int(offset))).isoformat() for offset in date_offsets]

    frame = pd.DataFrame(
        {
            "sample_id": [f"TS_{i + 1:04d}" for i in sample_indices],
            "field_id": [f"FIELD_{i + 1:04d}" for i in sample_indices],
            "latitude": np.round(latitude, 6),
            "longitude": np.round(longitude, 6),
            "observation_date": dates,
            "crop_type": "Pearl Millet",
            "verified_condition": [CLASS_DESCRIPTIONS[int(y)] for y in labels],
            "stress_label": labels,
            "stress_severity": [SEVERITIES[int(y)] for y in labels],
            "water_status": [WATER_STATUSES[int(y)] for y in labels],
            "split": split,
        }
    )
    frame.loc[
        :,
        [
            "sample_id",
            "field_id",
            "latitude",
            "longitude",
            "observation_date",
            "crop_type",
            "verified_condition",
            "stress_label",
            "stress_severity",
            "water_status",
        ],
    ].to_csv(ROOT / "Ground_Truth" / "ground_truth.csv", index=False)
    metadata = frame.loc[
        :,
        [
            "sample_id",
            "field_id",
            "latitude",
            "longitude",
            "observation_date",
            "crop_type",
            "stress_label",
            "stress_severity",
            "water_status",
            "split",
        ],
    ].copy()
    metadata.insert(6, "stress_class", [CLASS_NAMES[int(y)] for y in labels])

    latent_rng = np.random.default_rng(SEED + 1)
    chl_means = np.array([0.92, 0.68, 0.43])
    cover_means = np.array([0.88, 0.73, 0.56])
    water_means = np.array([0.88, 0.65, 0.44])
    soil_means = np.array([0.12, 0.16, 0.20])
    traits = np.column_stack(
        (
            np.clip(chl_means[labels] + latent_rng.normal(0, 0.045, SAMPLE_COUNT), 0.2, 1.0),
            np.clip(cover_means[labels] + latent_rng.normal(0, 0.04, SAMPLE_COUNT), 0.3, 0.99),
            np.clip(water_means[labels] + latent_rng.normal(0, 0.055, SAMPLE_COUNT), 0.15, 1.0),
            np.clip(soil_means[labels] + latent_rng.normal(0, 0.018, SAMPLE_COUNT), 0.06, 0.28),
        )
    ).astype(np.float32)
    pd.DataFrame(
        {
            "sample_id": frame["sample_id"],
            "canopy_chlorophyll_index": traits[:, 0],
            "canopy_cover_fraction": traits[:, 1],
            "leaf_water_index": traits[:, 2],
            "soil_brightness": traits[:, 3],
        }
    ).to_csv(ROOT / "Ground_Truth" / "simulation_parameters.csv", index=False)
    _write_boundaries(frame)
    return metadata, traits


def _write_boundaries(frame: pd.DataFrame) -> None:
    half_size = 0.00135
    features = []
    for row in frame.itertuples(index=False):
        lon, lat = float(row.longitude), float(row.latitude)
        ring = [
            [lon - half_size, lat - half_size],
            [lon + half_size, lat - half_size],
            [lon + half_size, lat + half_size],
            [lon - half_size, lat + half_size],
            [lon - half_size, lat - half_size],
        ]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "field_id": row.field_id,
                    "sample_id": row.sample_id,
                    "stress_label": int(row.stress_label),
                    "stress_class": CLASS_NAMES[int(row.stress_label)],
                    "synthetic": True,
                },
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )
    geojson = {
        "type": "FeatureCollection",
        "name": "TerraSpectra synthetic field boundaries",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "synthetic": True,
        "not_real_field_boundaries": True,
        "features": features,
    }
    with (ROOT / "Ground_Truth" / "synthetic_field_boundaries.geojson").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(geojson, stream, separators=(",", ":"), allow_nan=False)


def _band_names(sensor: dict) -> list[str]:
    if "band_names" in sensor:
        return list(sensor["band_names"])
    prefix = "UAV" if sensor["key"] == "uav" else "HYP"
    return [f"{prefix}_{i + 1:03d}" for i in range(sensor["bands"])]


def _hyperion_band_mask(wavelengths: np.ndarray) -> np.ndarray:
    return (
        (wavelengths >= 400)
        & (wavelengths <= 2450)
        & ~((wavelengths >= 1340) & (wavelengths <= 1440))
        & ~((wavelengths >= 1780) & (wavelengths <= 1990))
    )


def _spectral_components(
    traits: np.ndarray, wavelengths: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    chl = traits[:, 0:1]
    water = traits[:, 2:3]
    soil_brightness = traits[:, 3:4]
    wave = wavelengths[None, :]

    sigmoid = lambda value: 1.0 / (1.0 + np.exp(-np.clip(value, -60.0, 60.0)))
    red_edge = sigmoid((wave - (710.0 + 12.0 * (1.0 - chl))) / 14.0)
    green_peak = np.exp(-((wave - 550.0) / 42.0) ** 2)
    chlorophyll_absorption = np.exp(-((wave - 675.0) / 27.0) ** 2)
    vegetation = (
        0.055
        + 0.04 * (1.0 - chl)
        + 0.035 * green_peak
        - 0.055 * chl * chlorophyll_absorption
        + (0.38 + 0.18 * chl) * red_edge
    )
    vegetation -= 0.17 * sigmoid((wave - 1310.0) / 28.0)
    for center, width, depth in (
        (970.0, 34.0, 0.055),
        (1200.0, 55.0, 0.045),
        (1450.0, 95.0, 0.19),
        (1940.0, 115.0, 0.22),
        (2200.0, 85.0, 0.055),
    ):
        vegetation -= depth * water * np.exp(-((wave - center) / width) ** 2)
    soil = soil_brightness * (0.78 + 0.00022 * (wave - 400.0))
    return np.clip(vegetation, 0.005, 0.8), np.clip(soil, 0.005, 0.8)


def _simulate_batch(
    traits: np.ndarray,
    wavelengths: np.ndarray,
    sensor: dict,
    rng: np.random.Generator,
) -> np.ndarray:
    batch = len(traits)
    vegetation, soil = _spectral_components(traits, wavelengths)
    spatial = rng.standard_normal((batch, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    spatial = gaussian_filter(spatial, sigma=(0, 1.8, 1.8), mode="reflect")
    spread = spatial.std(axis=(1, 2), keepdims=True)
    spatial /= np.maximum(spread, 1e-5)
    canopy = traits[:, 1, None, None] + spatial * 0.055
    canopy += rng.normal(0, 0.018, (batch, PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
    if sensor["key"] == "uav":
        rows = np.arange(PATCH_SIZE, dtype=np.float32)
        crop_rows = (0.012 * np.sin(rows * (2 * math.pi / 6)))[None, None, :]
        canopy += crop_rows
    canopy = np.clip(canopy, 0.12, 0.995)

    reflectance = (
        canopy[..., None] * vegetation[:, None, None, :]
        + (1.0 - canopy[..., None]) * soil[:, None, None, :]
    )
    if sensor["key"] == "hyperion":
        wave = wavelengths[None, :]
        transmittance = np.ones_like(wave, dtype=np.float32)
        for center, width, depth in (
            (760.0, 15.0, 0.12),
            (940.0, 45.0, 0.08),
            (1400.0, 80.0, 0.48),
            (1900.0, 95.0, 0.62),
            (2500.0, 70.0, 0.13),
        ):
            transmittance -= depth * np.exp(-((wave - center) / width) ** 2)
        reflectance = reflectance * transmittance[:, None, None, :] + 0.008
        reflectance += rng.normal(0, 0.002, (batch, 1, PATCH_SIZE, 1)).astype(np.float32)

    noise = rng.standard_normal(reflectance.shape, dtype=np.float32)
    correlated = gaussian_filter1d(noise, sigma=1.5, axis=-1, mode="nearest")
    noise = 0.7 * correlated + 0.3 * noise
    reflectance += noise * sensor["noise"]
    reflectance += rng.normal(
        0, sensor["noise"] * 0.35, reflectance.shape
    ).astype(np.float32)
    return np.clip(reflectance, 0.0, 0.85).astype(np.float32, copy=False)


def _metadata_for_sensor(shared: pd.DataFrame, sensor: dict) -> pd.DataFrame:
    result = shared.loc[:, [column for column in METADATA_COLUMNS if column != "sensor_name"]].copy()
    result.insert(METADATA_COLUMNS.index("sensor_name"), "sensor_name", sensor["sensor_name"])
    return result


def _write_npz_stream(
    path: Path,
    x_path: Path,
    y: np.ndarray,
    sample_ids: np.ndarray,
    wavelengths: np.ndarray,
    sensor: dict,
    quality_mask: np.ndarray | None,
    sample_quality_mask: np.ndarray | None,
) -> None:
    entries: list[tuple[str, np.ndarray | Path]] = [
        ("X", x_path),
        ("y", y),
        ("sample_id", sample_ids),
        ("wavelengths_nm", wavelengths),
    ]
    if quality_mask is not None:
        entries.extend(
            [
                ("band_quality_mask", quality_mask),
                ("sample_quality_mask", sample_quality_mask),
            ]
        )
    if "band_names" in sensor:
        entries.append(("band_names", np.asarray(sensor["band_names"], dtype="U4")))

    with zipfile.ZipFile(
        path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as archive:
        for name, value in entries:
            member_name = f"{name}.npy"
            with archive.open(member_name, mode="w", force_zip64=True) as member:
                if isinstance(value, Path):
                    array = np.load(value, mmap_mode="r")
                    header = {
                        "descr": np.lib.format.dtype_to_descr(array.dtype),
                        "fortran_order": False,
                        "shape": array.shape,
                    }
                    np.lib.format.write_array_header_2_0(member, header)
                    for start in range(0, len(array), BATCH_SIZE):
                        member.write(np.ascontiguousarray(array[start : start + BATCH_SIZE]).tobytes())
                else:
                    array = np.ascontiguousarray(value)
                    header = {
                        "descr": np.lib.format.dtype_to_descr(array.dtype),
                        "fortran_order": False,
                        "shape": array.shape,
                    }
                    np.lib.format.write_array_header_2_0(member, header)
                    member.write(array.tobytes())


def _write_geotiff(
    sensor: dict,
    x_path: Path,
    metadata: pd.DataFrame,
) -> None:
    if sensor["key"] not in ("hyperion", "sentinel2"):
        return
    lon = float(metadata.iloc[0]["longitude"])
    lat = float(metadata.iloc[0]["latitude"])
    eastings, northings = transform_coordinates("EPSG:4326", "EPSG:32644", [lon], [lat])
    pixel_size = 30.0 if sensor["key"] == "hyperion" else 10.0
    transform = from_origin(
        eastings[0] - PATCH_SIZE * pixel_size / 2,
        northings[0] + PATCH_SIZE * pixel_size / 2,
        pixel_size,
        pixel_size,
    )
    x = np.load(x_path, mmap_mode="r")
    scene = np.asarray(x[0], dtype=np.float32).transpose(2, 0, 1).copy()
    target = ROOT / sensor["folder"] / f"{sensor['key']}_synthetic.tif"
    with rasterio.open(
        target,
        "w",
        driver="GTiff",
        width=PATCH_SIZE,
        height=PATCH_SIZE,
        count=sensor["bands"],
        dtype="float32",
        crs="EPSG:32644",
        transform=transform,
        nodata=-9999.0,
        compress="deflate",
        predictor=3,
    ) as dst:
        dst.write(scene)
        for band_index, name in enumerate(_band_names(sensor), start=1):
            dst.set_band_description(band_index, name)
        dst.update_tags(
            SYNTHETIC="TRUE",
            NOT_REAL_IMAGERY="TRUE",
            DATASET_NAME=sensor["dataset_name"],
            SAMPLE_ID=str(metadata.iloc[0]["sample_id"]),
            DISCLAIMER="Parametric demonstration scene; not real Earth observation data.",
        )


def _generate_sensor(
    sensor: dict,
    shared_metadata: pd.DataFrame,
    traits: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    print(f"Generating {sensor['dataset_name']} ...", flush=True)
    folder = ROOT / sensor["folder"]
    prefix = sensor["prefix"]
    x_path = folder / f"{prefix}_X.npy"
    y_path = folder / f"{prefix}_y.npy"
    metadata_path = folder / f"{prefix}_metadata.csv"
    npz_path = folder / f"{prefix}_dataset.npz"
    metadata = _metadata_for_sensor(shared_metadata, sensor)
    y = metadata["stress_label"].to_numpy(dtype=np.int64)
    x = np.lib.format.open_memmap(
        x_path,
        mode="w+",
        dtype=np.float32,
        shape=(SAMPLE_COUNT, PATCH_SIZE, PATCH_SIZE, sensor["bands"]),
    )
    rng = np.random.default_rng(SEED + {"uav": 11, "hyperion": 22, "sentinel2": 33}[sensor["key"]])
    for start in range(0, SAMPLE_COUNT, BATCH_SIZE):
        end = min(start + BATCH_SIZE, SAMPLE_COUNT)
        x[start:end] = _simulate_batch(
            traits[start:end], sensor["wavelengths"], sensor, rng
        )
        if start % 160 == 0:
            print(f"  {sensor['key']}: {end}/{SAMPLE_COUNT} patches", flush=True)
    x.flush()
    del x
    np.save(y_path, y)
    metadata.to_csv(metadata_path, index=False, quoting=csv.QUOTE_MINIMAL)

    static_quality = None
    sample_quality = None
    if sensor["key"] == "hyperion":
        static_quality = _hyperion_band_mask(sensor["wavelengths"])
        quality_rng = np.random.default_rng(SEED + 44)
        sample_quality = np.broadcast_to(
            static_quality, (SAMPLE_COUNT, sensor["bands"])
        ).copy()
        drop = quality_rng.random(sample_quality.shape) < 0.006
        sample_quality &= ~drop
        np.save(folder / "hyperion_quality_mask.npy", sample_quality)

    sample_ids = metadata["sample_id"].to_numpy(dtype="U7")
    _write_npz_stream(
        npz_path,
        x_path,
        y,
        sample_ids,
        sensor["wavelengths"],
        sensor,
        static_quality,
        sample_quality,
    )
    _write_geotiff(sensor, x_path, metadata)
    return metadata, y


def _write_metadata_tables(
    sensor_data: list[tuple[dict, pd.DataFrame, np.ndarray]],
) -> None:
    band_rows = []
    signature_rows = []
    statistic_rows = []
    for sensor, metadata, y in sensor_data:
        x = np.load(
            ROOT / sensor["folder"] / f"{sensor['prefix']}_X.npy", mmap_mode="r"
        )
        names = _band_names(sensor)
        sums = np.zeros((3, sensor["bands"]), dtype=np.float64)
        counts = np.zeros(3, dtype=np.int64)
        for start in range(0, SAMPLE_COUNT, BATCH_SIZE):
            end = min(start + BATCH_SIZE, SAMPLE_COUNT)
            block_labels = y[start:end]
            block = x[start:end]
            for label in range(3):
                selected = block_labels == label
                if np.any(selected):
                    sums[label] += block[selected].sum(
                        axis=(0, 1, 2), dtype=np.float64
                    )
                    counts[label] += int(selected.sum()) * PATCH_SIZE * PATCH_SIZE
        for band_index, (name, wavelength) in enumerate(
            zip(names, sensor["wavelengths"], strict=True)
        ):
            band_rows.append(
                {
                    "sensor_name": sensor["sensor_name"],
                    "band_index": band_index + 1,
                    "band_name": name,
                    "wavelength_nm": float(wavelength),
                    "simulated_fwhm_nm": sensor["fwhm"],
                    "quality_usable": (
                        bool(_hyperion_band_mask(sensor["wavelengths"])[band_index])
                        if sensor["key"] == "hyperion"
                        else True
                    ),
                }
            )
            for label in range(3):
                signature_rows.append(
                    {
                        "sensor_name": sensor["sensor_name"],
                        "stress_class": CLASS_NAMES[label],
                        "stress_label": label,
                        "band_index": band_index + 1,
                        "band_name": name,
                        "wavelength_nm": float(wavelength),
                        "mean_reflectance": sums[label, band_index] / counts[label],
                    }
                )
        class_counts = np.bincount(y, minlength=3)
        split_counts = metadata["split"].value_counts()
        statistic_rows.append(
            {
                "dataset_name": sensor["dataset_name"],
                "sample_count": len(y),
                "height": PATCH_SIZE,
                "width": PATCH_SIZE,
                "bands": sensor["bands"],
                "dtype": "float32",
                "WW_samples": int(class_counts[0]),
                "WS1_samples": int(class_counts[1]),
                "WS2_samples": int(class_counts[2]),
                "train_samples": int(split_counts["train"]),
                "validation_samples": int(split_counts["validation"]),
                "test_samples": int(split_counts["test"]),
            }
        )
    metadata_dir = ROOT / "Metadata"
    pd.DataFrame(band_rows).to_csv(metadata_dir / "band_information.csv", index=False)
    signatures = pd.DataFrame(signature_rows)
    signatures.to_csv(metadata_dir / "spectral_signatures.csv", index=False)
    pd.DataFrame(statistic_rows).to_csv(
        metadata_dir / "dataset_statistics.csv", index=False
    )
    _plot_signatures(signatures)


def _plot_signatures(signatures: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    colors = ("#2e8b57", "#e3a32f", "#c94c4c")
    for axis, sensor_name in zip(axes, ("UAV", "Hyperion", "Sentinel-2"), strict=True):
        sensor_frame = signatures[signatures["sensor_name"] == sensor_name]
        for label, (class_name, color) in enumerate(zip(CLASS_NAMES, colors, strict=True)):
            curve = sensor_frame[sensor_frame["stress_class"] == class_name]
            axis.plot(
                curve["wavelength_nm"],
                curve["mean_reflectance"],
                color=color,
                label=f"{class_name} (label {label})",
                linewidth=1.4,
            )
        axis.set_title(sensor_name)
        axis.set_xlabel("Simulated wavelength (nm)")
        axis.set_ylabel("Mean reflectance-like value")
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle("TerraSpectra synthetic water-stress spectral signatures")
    fig.savefig(ROOT / "Visualizations" / "spectral_signatures.png", dpi=160)
    plt.close(fig)


def main() -> None:
    _make_dirs()
    print(
        "TerraSpectra generator: SYNTHETIC demonstration data only; "
        "no satellite or UAV data are downloaded.",
        flush=True,
    )
    shared_metadata, traits = _ground_truth()
    sensor_data = []
    for sensor in SENSORS:
        metadata, y = _generate_sensor(sensor, shared_metadata, traits)
        sensor_data.append((sensor, metadata, y))
    _write_metadata_tables(sensor_data)
    print(
        f"Generated {SAMPLE_COUNT} patches per sensor in {ROOT}. "
        "Run Validation/dataset_validation.py next.",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Generation failed: {exc}", file=sys.stderr)
        raise
