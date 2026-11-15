"""Ranking and classification metrics used by the frozen comparison."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def ndcg_at_k(labels: np.ndarray, scores: np.ndarray, groups: np.ndarray, k: int) -> float:
    start = 0
    values: list[float] = []
    for size in groups:
        width = int(size)
        truth = labels[start : start + width]
        rank = scores[start : start + width]
        start += width
        if width == 0:
            continue
        order = np.argsort(-rank, kind="mergesort")[: min(k, width)]
        ideal = np.sort(truth)[::-1][: min(k, width)]
        values.append(_dcg(truth[order]) / _dcg(ideal) if _dcg(ideal) else 0.0)
    if not values:
        raise ValueError("ndcg received no groups")
    return float(np.mean(values))


def precision_at_k(labels: np.ndarray, scores: np.ndarray, groups: np.ndarray, k: int) -> float:
    start = 0
    values: list[float] = []
    for size in groups:
        width = int(size)
        truth = labels[start : start + width]
        rank = scores[start : start + width]
        start += width
        take = min(k, width)
        order = np.argsort(-rank, kind="mergesort")[:take]
        values.append(float(np.mean(truth[order] > 0)))
    return float(np.mean(values))


def recall_at_k(labels: np.ndarray, scores: np.ndarray, groups: np.ndarray, k: int) -> float:
    start = 0
    values: list[float] = []
    for size in groups:
        width = int(size)
        truth = labels[start : start + width]
        rank = scores[start : start + width]
        start += width
        relevant = float(np.sum(truth > 0))
        if relevant == 0:
            continue
        order = np.argsort(-rank, kind="mergesort")[: min(k, width)]
        values.append(float(np.sum(truth[order] > 0) / relevant))
    if not values:
        return 0.0
    return float(np.mean(values))


def group_sizes(territories: list[str], as_ofs: list[str]) -> np.ndarray:
    if not territories:
        raise ValueError("group_sizes received no rows")
    sizes: list[int] = []
    current = 1
    for index in range(1, len(territories)):
        same = territories[index] == territories[index - 1] and as_ofs[index] == as_ofs[index - 1]
        if same:
            current += 1
        else:
            sizes.append(current)
            current = 1
    sizes.append(current)
    return np.asarray(sizes, dtype=np.int32)


def classification_scores(truth: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    scores = {
        "average_precision": float(average_precision_score(truth, probability)),
        "brier": float(brier_score_loss(truth, probability)),
    }
    if len(set(truth.tolist())) > 1:
        scores["roc_auc"] = float(roc_auc_score(truth, probability))
    else:
        scores["roc_auc"] = float("nan")
    return scores


def expected_calibration_error(truth: np.ndarray, probability: np.ndarray, bins: int = 5) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(truth)
    if total == 0:
        raise ValueError("calibration received no rows")
    error = 0.0
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        if right == 1.0:
            mask = (probability >= left) & (probability <= right)
        else:
            mask = (probability >= left) & (probability < right)
        count = int(mask.sum())
        if count == 0:
            continue
        error += (count / total) * abs(float(truth[mask].mean()) - float(probability[mask].mean()))
    return float(error)


def _dcg(gains: np.ndarray) -> float:
    total = 0.0
    for index, gain in enumerate(gains):
        total += (math.pow(2.0, float(gain)) - 1.0) / math.log2(index + 2.0)
    return total
