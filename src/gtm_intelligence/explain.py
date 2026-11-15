"""Feature attribution. SHAP values are associations, not causes."""

from __future__ import annotations

from typing import Any

import numpy as np

from gtm_intelligence.constants import BEHAVIOR_FEATURES, FEATURE_COLUMNS


def tree_contributions(model: Any, features: np.ndarray) -> tuple[np.ndarray, str]:
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(features)
    if isinstance(values, list):
        values = values[-1]
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 3:
        array = array[:, :, -1]
    return array, "shap.TreeExplainer"


def top_features(contributions: np.ndarray, row: np.ndarray, limit: int = 3) -> list[dict[str, object]]:
    order = np.argsort(-np.abs(contributions), kind="mergesort")
    chosen: list[dict[str, object]] = []
    for index in order[:limit]:
        name = FEATURE_COLUMNS[int(index)]
        chosen.append(
            {
                "feature": name,
                "value": float(row[int(index)]),
                "shap": float(contributions[int(index)]),
                "kind": "behavior" if name in BEHAVIOR_FEATURES else "profile",
                "wording": "associated with the tree score, not a cause",
            }
        )
    return chosen


def supported_features(
    attributed: list[dict[str, object]],
    evidence_ids: list[str],
) -> tuple[list[dict[str, object]], bool]:
    """Keep a behavioral claim only when this account has at least one evidence row."""
    kept: list[dict[str, object]] = []
    for item in attributed:
        if item["kind"] == "behavior" and not evidence_ids:
            continue
        if item["kind"] == "behavior" and float(str(item["value"])) == 0.0:
            continue
        kept.append(item)
    return kept, len(kept) == 0
