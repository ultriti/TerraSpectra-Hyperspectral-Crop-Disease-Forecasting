from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier


def build_random_forest(
    *,
    n_estimators: int = 400,
    max_depth: int | None = None,
    class_weight: str | dict | None = "balanced",
    seed: int = 42,
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=-1,
    )
