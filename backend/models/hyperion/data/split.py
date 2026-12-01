from __future__ import annotations

import numpy as np


def create_spatial_splits(
    labels: np.ndarray,
    metadata: list[dict[str, str]],
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> tuple[dict[str, np.ndarray], dict]:
    """Split by repeated scene/field groups, else by contiguous coordinate blocks."""
    if len(labels) != len(metadata):
        raise ValueError("Metadata row count does not match labels.")
    if len(ratios) != 3 or not np.isclose(sum(ratios), 1.0) or min(ratios) <= 0:
        raise ValueError("ratios must be three positive values summing to one.")
    group_key = None
    groups = None
    for candidate in ("scene_id", "field_id", "plot_id"):
        if candidate not in metadata[0]:
            continue
        candidate_groups = np.asarray([row.get(candidate, "") for row in metadata])
        distinct = len(np.unique(candidate_groups))
        if 3 <= distinct < len(candidate_groups):
            group_key, groups = candidate, candidate_groups
            break
    if groups is not None and len(np.unique(groups)) < len(groups):
        unique_groups = np.unique(groups)
        rng = np.random.default_rng(seed)
        rng.shuffle(unique_groups)
        train_cut = max(1, int(round(len(unique_groups) * ratios[0])))
        val_cut = max(train_cut + 1, int(round(len(unique_groups) * (ratios[0] + ratios[1]))))
        group_partitions = {
            "train": set(unique_groups[:train_cut]),
            "validation": set(unique_groups[train_cut:val_cut]),
            "test": set(unique_groups[val_cut:]),
        }
        split = {
            name: np.flatnonzero(np.isin(groups, tuple(partition)))
            for name, partition in group_partitions.items()
        }
        method = f"disjoint {group_key} groups"
        spatial_independence = False
        report = {
            "method": method,
            "group_column": group_key,
            "group_disjoint": True,
            "spatial_independence_established": False,
            "spatial_independence_note": (
                "Groups do not cross splits; source patch footprints and buffers are still "
                "needed to prove physical spatial independence."
            ),
        }
    else:
        coordinate_key = next(
            (key for key in ("longitude", "easting", "x") if key in metadata[0]),
            None,
        )
        if coordinate_key is None:
            raise ValueError(
                "Spatially defensible split unavailable: provide repeated scene/field IDs "
                "or a spatial coordinate."
            )
        try:
            coordinates = np.asarray([float(row[coordinate_key]) for row in metadata])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid spatial coordinate column {coordinate_key!r}.") from exc
        order = np.argsort(coordinates, kind="stable")
        n = len(order)
        train_end = max(1, int(n * ratios[0]))
        val_end = max(train_end + 1, int(n * (ratios[0] + ratios[1])))
        split = {
            "train": order[:train_end],
            "validation": order[train_end:val_end],
            "test": order[val_end:],
        }
        method = f"contiguous coordinate blocks by {coordinate_key}"
        spatial_independence = False
        report = {
            "method": method,
            "group_column": None,
            "group_disjoint": False,
            "spatial_axis": coordinate_key,
            "spatial_blocks_disjoint": True,
            "spatial_independence_established": False,
            "spatial_independence_note": (
                "Coordinate blocks are held out; patch footprints and a buffer distance "
                "are still required to prove physical spatial independence."
            ),
            "coordinate_ranges": {
                name: [float(coordinates[indices].min()), float(coordinates[indices].max())]
                for name, indices in split.items()
            },
        }
    if any(len(indices) == 0 for indices in split.values()):
        raise ValueError("The requested ratios produced an empty split.")
    all_ids = np.concatenate(list(split.values()))
    if len(np.unique(all_ids)) != len(labels):
        raise ValueError("Split indices overlap or fail to cover every sample.")
    classes = np.unique(labels)
    for name, indices in split.items():
        if not np.isin(classes, np.unique(labels[indices])).all():
            raise ValueError(f"{name} split does not contain every class.")
    report.update(
        {
            "seed": seed,
            "spatial_independence_established": spatial_independence,
            "sample_counts": {name: len(indices) for name, indices in split.items()},
            "class_counts": {
                name: {str(int(label)): int(np.sum(labels[indices] == label)) for label in classes}
                for name, indices in split.items()
            },
        }
    )
    return split, report
