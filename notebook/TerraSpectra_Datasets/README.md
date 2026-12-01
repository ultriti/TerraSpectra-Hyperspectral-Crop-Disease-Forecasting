# TerraSpectra synthetic dataset package

> **Synthetic demonstration data only.** These arrays, field boundaries, and GeoTIFF scenes are generated
> programmatically. They are not real UAV, EO-1 Hyperion, or Sentinel-2 observations and are not scientifically
> validated crop measurements. Coordinates are fictional. Labels describe simulated water stress only; they do
> not support fungal-disease detection or agronomic conclusions.

## Datasets

All three datasets share 3,000 sample IDs, 3,000 fictional field IDs, coordinates, observation dates, crop-condition
labels, and field-level splits. Every field contributes one 25 × 25 patch. The classes are balanced:

| Label | Class | Samples |
|---:|---|---:|
| 0 | WW — Well-watered / Healthy | 1,000 |
| 1 | WS1 — Moderate water stress | 1,000 |
| 2 | WS2 — Severe water stress | 1,000 |

| Dataset | Folder | `X` shape | Spectral bands |
|---|---|---|---:|
| `TerraSpectra_PearlMillet_UAV` | `Pearl_Millet_UAV/` | `(3000, 25, 25, 282)` | 282 simulated bands, 400–1000 nm |
| `TerraSpectra_Hyperion_Satellite` | `Hyperion_Satellite/` | `(3000, 25, 25, 220)` | 220 simulated bands, 357–2570 nm |
| `TerraSpectra_Sentinel2_Satellite` | `Sentinel2_Satellite/` | `(3000, 25, 25, 13)` | B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12 |

Each dataset folder contains the requested `*_X.npy`, `*_y.npy`, `*_metadata.csv`, and `*_dataset.npz` files.
The Hyperion folder also contains a per-sample `hyperion_quality_mask.npy`; false values identify bands to exclude.
Both satellite folders include a small, georeferenced 25 × 25 example scene tagged as synthetic and not real
imagery. Hyperion's `band_quality_mask` in the NPZ is a static per-band quality mask; `sample_quality_mask` and
`hyperion_quality_mask.npy` include small sample-specific atmospheric dropouts.

## Reproducible generation

From this directory, install dependencies and generate all outputs:

```powershell
python -m pip install -r requirements.txt
python scripts\generate_all.py
python Validation\dataset_validation.py
```

The fixed random seed is `20250815`. Arrays are written as float32 NPY memory maps in batches, then streamed into
compressed NPZ archives. Generation needs several gigabytes of free disk space. No data are downloaded.
Rasterio uses its GDAL-backed GeoTIFF interface; direct `osgeo.gdal` bindings are not needed.

The generator writes:

```text
Pearl_Millet_UAV\
    pearl_millet_X.npy
    pearl_millet_y.npy
    pearl_millet_metadata.csv
    pearl_millet_dataset.npz
Hyperion_Satellite\
    hyperion_X.npy
    hyperion_y.npy
    hyperion_metadata.csv
    hyperion_dataset.npz
    hyperion_quality_mask.npy
    hyperion_synthetic.tif
Sentinel2_Satellite\
    sentinel2_X.npy
    sentinel2_y.npy
    sentinel2_metadata.csv
    sentinel2_dataset.npz
    sentinel2_synthetic.tif
Ground_Truth\
    ground_truth.csv
    synthetic_field_boundaries.geojson
    simulation_parameters.csv
Metadata\
    spectral_signatures.csv
    band_information.csv
    dataset_statistics.csv
Visualizations\
    spectral_signatures.png
Validation\
    dataset_validation.py
    validation_report.txt
```

`ground_truth.csv` is the canonical shared label source. The validation script prints and saves a detailed report,
checks the three datasets against one another, verifies no field crosses splits, reads the GeoTIFF metadata, and
returns a non-zero exit code if any check fails.

## PyTorch loading

Use the NPY memory map to avoid loading all multi-gigabyte cubes into RAM. The NPY sample shape is
`(height, width, bands)`; PyTorch convolution layers typically expect `(channels, height, width)`.

```python
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class TerraSpectraDataset(Dataset):
    def __init__(self, folder, prefix, split="train"):
        self.x = np.load(f"{folder}/{prefix}_X.npy", mmap_mode="r")
        self.y = np.load(f"{folder}/{prefix}_y.npy", mmap_mode="r")
        metadata = pd.read_csv(f"{folder}/{prefix}_metadata.csv")
        self.indices = np.flatnonzero(metadata["split"].to_numpy() == split)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        sample = np.array(self.x[self.indices[index]], dtype=np.float32, copy=True)
        label = int(self.y[self.indices[index]])
        return torch.from_numpy(sample).permute(2, 0, 1), label

train = TerraSpectraDataset("Sentinel2_Satellite", "sentinel2", split="train")
images, labels = next(iter(DataLoader(train, batch_size=16, shuffle=True)))
# images: (16, 13, 25, 25); labels: (16,)
```

For Hyperion, select usable channels before training:

```python
import numpy as np

quality = np.load("Hyperion_Satellite/hyperion_quality_mask.npy", mmap_mode="r")
cube = np.load("Hyperion_Satellite/hyperion_X.npy", mmap_mode="r")
sample = np.asarray(cube[0][..., quality[0]])
```

## Rasterio and GeoPandas

The small example GeoTIFFs have EPSG:32644 coordinates, band descriptions, `nodata=-9999`, and tags
`SYNTHETIC=TRUE` and `NOT_REAL_IMAGERY=TRUE`. They demonstrate GIS I/O; they are not full-area satellite scenes.

```python
import rasterio

with rasterio.open("Sentinel2_Satellite/sentinel2_synthetic.tif") as src:
    print(src.crs, src.transform, src.width, src.height, src.descriptions, src.nodata)
    red = src.read(4, masked=True)  # B04, simulated red band
    nir = src.read(8, masked=True)  # B08, simulated near infrared
```

```python
import geopandas as gpd
import pandas as pd

fields = gpd.read_file("Ground_Truth/synthetic_field_boundaries.geojson")
metadata = pd.read_csv("Sentinel2_Satellite/sentinel2_metadata.csv")
points = gpd.GeoDataFrame(
    metadata,
    geometry=gpd.points_from_xy(metadata.longitude, metadata.latitude),
    crs="EPSG:4326",
)
joined = gpd.sjoin(points, fields[["field_id", "geometry"]], predicate="within")
```

## Interpretation limits

Spectra use parametric vegetation/soil curves, stress-dependent traits, spatial variability, and sensor-like noise.
Hyperion-like atmospheric absorption and noisy-band masks are simulated. The wavelength and band metadata are
approximate simulation parameters, not instrument calibration. Do not present these data as real observations or
use them to draw scientific or agronomic conclusions.
