"""Reproducible group-aware splits with an explicit non-spatial fallback."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit


def create_splits(
    labels: np.ndarray,
    metadata: list[dict[str, str]],
    ratios: dict[str, float],
    seed: int,
    group_column: str | None = "field_id",
    spatial_axis: str | None = "longitude",
) -> tuple[dict[str, np.ndarray], dict]:
    train_ratio, validation_ratio, test_ratio = (
        float(ratios["train"]),
        float(ratios["validation"]),
        float(ratios["test"]),
    )
    if not np.isclose(train_ratio + validation_ratio + test_ratio, 1.0):
        raise ValueError("Train, validation, and test split ratios must sum to 1.")
    if min(train_ratio, validation_ratio, test_ratio) <= 0:
        raise ValueError("Each split ratio must be greater than zero.")

    groups = None
    if group_column and metadata and all(row.get(group_column, "").strip() for row in metadata):
        candidate_groups = np.asarray([row[group_column].strip() for row in metadata])
        if len(np.unique(candidate_groups)) < len(labels):
            groups = candidate_groups

    indices = np.arange(len(labels), dtype=np.int64)
    coordinate_ranges = None
    if groups is not None and len(np.unique(groups)) > 1:
        first = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
        train_val_idx, test_idx = next(first.split(indices, labels, groups))
        relative_val = validation_ratio / (train_ratio + validation_ratio)
        second = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=seed + 1)
        train_rel, val_rel = next(second.split(train_val_idx, labels[train_val_idx], groups[train_val_idx]))
        split = {
            "train": train_val_idx[train_rel],
            "validation": train_val_idx[val_rel],
            "test": test_idx,
        }
        method = f"group shuffle by {group_column}"
        group_disjoint = True
        split_axis = None
    elif (
        spatial_axis in {"latitude", "longitude"}
        and metadata
        and len(metadata) == len(labels)
        and all(row.get(spatial_axis, "").strip() for row in metadata)
    ):
        coordinates = np.asarray([float(row[spatial_axis]) for row in metadata])
        if not np.all(np.isfinite(coordinates)):
            raise ValueError(f"{spatial_axis} metadata must contain finite coordinates.")
        unique_coordinates, inverse = np.unique(coordinates, return_inverse=True)
        coordinate_order = np.argsort(unique_coordinates, kind="stable")
        coordinate_groups = [np.flatnonzero(inverse == group_id) for group_id in coordinate_order]
        cumulative = np.cumsum([len(group) for group in coordinate_groups])
        train_boundary = int(round(train_ratio * len(labels)))
        validation_boundary = int(round((train_ratio + validation_ratio) * len(labels)))
        group_boundaries = []
        prior = 0
        for target in (train_boundary, validation_boundary):
            boundary = min(
                range(prior + 1, len(cumulative) + 1),
                key=lambda index: abs((cumulative[index - 1] if index else 0) - target),
            )
            group_boundaries.append(boundary)
            prior = boundary
        first_groups, second_groups = group_boundaries
        split = {
            "train": np.concatenate(coordinate_groups[:first_groups]),
            "validation": np.concatenate(coordinate_groups[first_groups:second_groups]),
            "test": np.concatenate(coordinate_groups[second_groups:]),
        }
        coordinate_ranges = {
            name: [float(coordinates[part].min()), float(coordinates[part].max())]
            for name, part in split.items()
        }
        method = f"contiguous spatial blocks by {spatial_axis}"
        group_disjoint = False
        split_axis = spatial_axis
    else:
        # Without usable repeated groups or coordinates, use stratification but
        # explicitly mark that it cannot establish spatial separation.
        first = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
        train_val_idx, test_idx = next(first.split(indices, labels))
        relative_val = validation_ratio / (train_ratio + validation_ratio)
        second = StratifiedShuffleSplit(n_splits=1, test_size=relative_val, random_state=seed + 1)
        train_rel, val_rel = next(second.split(train_val_idx, labels[train_val_idx]))
        split = {
            "train": train_val_idx[train_rel],
            "validation": train_val_idx[val_rel],
            "test": test_idx,
        }
        method = "stratified sample-level split; spatial independence unavailable"
        group_disjoint = False
        split_axis = None

    for name, part in split.items():
        present = set(np.unique(labels[part]).tolist())
        if len(part) == 0 or present != set(np.unique(labels).tolist()):
            raise ValueError(f"The {name} split does not contain every class; revise groups or data.")
    all_indices = np.concatenate(list(split.values()))
    if len(np.unique(all_indices)) != len(indices) or len(all_indices) != len(indices):
        raise RuntimeError("Split indices overlap or do not cover every sample.")
    if groups is not None:
        group_sets = {name: set(groups[idx]) for name, idx in split.items()}
        if any(group_sets[a] & group_sets[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
            raise RuntimeError("A group appears in more than one split.")

    report = {
        "seed": seed,
        "method": method,
        "group_column": group_column if groups is not None else None,
        "group_disjoint": group_disjoint,
        "spatial_axis": split_axis,
        "spatial_coordinate_ranges": coordinate_ranges,
        "spatial_blocks_disjoint": split_axis is not None,
        "spatial_independence_established": False,
        "spatial_independence_note": (
            "Group IDs are disjoint, but metadata alone does not establish physical spatial independence."
            if groups is not None
            else (
                "Contiguous coordinate blocks are held out, but no buffer distance or source-patch footprint was available to prove full spatial independence."
                if split_axis is not None
                else "No usable repeated group or spatial coordinate was supplied; the stratified sample split may contain spatial leakage."
            )
        ),
        "requested_ratios": ratios,
        "sample_counts": {name: int(len(part)) for name, part in split.items()},
        "class_counts": {
            name: {str(int(label)): int((labels[part] == label).sum()) for label in np.unique(labels)}
            for name, part in split.items()
        },
    }
    return split, report


def save_splits(splits: dict[str, np.ndarray], report: dict, directory: str | Path) -> None:
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "split_indices.npz", **splits)
    (output / "split_info.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
