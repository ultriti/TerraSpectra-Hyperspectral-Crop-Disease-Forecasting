from __future__ import annotations


def build_xgboost(
    *,
    n_estimators: int = 500,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    seed: int = 42,
):
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("XGBoost is required for the XGBoost experiment.") from exc
    return XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=seed,
        n_jobs=-1,
    )
