"""Promotion rule.

These constants were chosen before the measured run. Do not edit them to
change a recommendation after seeing the test scores.
"""

from __future__ import annotations

AP_MARGIN = 0.02
BRIER_TOLERANCE = 0.01
NDCG_MARGIN = 0.02
LATENCY_P95_CAP_SECONDS = 1.0
RETRIEVAL_K = 5
BOOTSTRAP_DRAWS = 200
BOOTSTRAP_SEED = 17


def choose_classifier(
    logistic_ap: float,
    boosted_ap: float,
    logistic_brier: float,
    boosted_brier: float,
    latency_p95_seconds: float,
) -> str:
    """Return lightgbm only when quality, calibration, and latency all pass."""
    quality = boosted_ap >= logistic_ap + AP_MARGIN
    calibration = boosted_brier <= logistic_brier + BRIER_TOLERANCE
    serving = latency_p95_seconds <= LATENCY_P95_CAP_SECONDS
    if quality and calibration and serving:
        return "lightgbm"
    return "logistic"


def choose_baseline(popularity_ndcg: float, recency_ndcg: float) -> str:
    """Pick the validation baseline. Ties stay with popularity."""
    if recency_ndcg > popularity_ndcg:
        return "recency"
    return "popularity"


def choose_ranker(baseline_ndcg: float, learned_ndcg: float) -> str:
    """Return lambdamart only when test NDCG clears the frozen margin."""
    if learned_ndcg >= baseline_ndcg + NDCG_MARGIN:
        return "lambdamart"
    return "baseline"
