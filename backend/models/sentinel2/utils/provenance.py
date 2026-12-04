from __future__ import annotations

from collections.abc import Iterable, Mapping

from .errors import TrainingBlockedError


REQUIRED_GROUND_TRUTH_FIELDS = {"scene_id", "acquisition_date"}


def assert_training_provenance(
    *,
    synthetic_data: bool,
    ground_truth_verified: bool,
    ground_truth_columns: Iterable[str],
    scene_tags: Mapping[str, str] | None = None,
) -> None:
    """Fail closed unless labels are verified and tied to the actual scene/date."""
    tags = {str(key).upper(): str(value).upper() for key, value in (scene_tags or {}).items()}
    if synthetic_data or tags.get("SYNTHETIC") == "TRUE" or tags.get("NOT_REAL_IMAGERY") == "TRUE":
        raise TrainingBlockedError(
            "Training is disabled: the configured Sentinel-2 data or scene is marked synthetic."
        )
    if not ground_truth_verified:
        raise TrainingBlockedError(
            "Training is disabled: set ground_truth_verified only after independently "
            "verifying the labels against source records."
        )
    missing = REQUIRED_GROUND_TRUTH_FIELDS.difference(
        {str(column).strip().lower() for column in ground_truth_columns}
    )
    if missing:
        raise TrainingBlockedError(
            "Training is disabled: ground truth must include scene_id and acquisition_date; "
            f"missing {', '.join(sorted(missing))}."
        )
