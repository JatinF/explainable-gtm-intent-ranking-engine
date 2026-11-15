from gtm_intelligence.decision import (
    AP_MARGIN,
    BRIER_TOLERANCE,
    NDCG_MARGIN,
    choose_baseline,
    choose_classifier,
    choose_ranker,
)


def test_yaml_matches_the_frozen_rule() -> None:
    text = open("configs/training.yaml", encoding="utf-8").read()
    assert f"ap_margin: {AP_MARGIN}" in text
    assert f"brier_tolerance: {BRIER_TOLERANCE}" in text
    assert f"ndcg_margin: {NDCG_MARGIN}" in text


def test_classifier_needs_margin_calibration_and_latency() -> None:
    assert choose_classifier(0.40, 0.41, 0.20, 0.20, 0.01) == "logistic"
    assert choose_classifier(0.40, 0.43, 0.20, 0.22, 0.01) == "logistic"
    assert choose_classifier(0.40, 0.43, 0.20, 0.20, 2.0) == "logistic"
    assert choose_classifier(0.40, 0.43, 0.20, 0.20, 0.01) == "lightgbm"


def test_ranker_needs_the_ndcg_margin() -> None:
    assert choose_baseline(0.40, 0.40) == "popularity"
    assert choose_baseline(0.40, 0.41) == "recency"
    assert choose_ranker(0.50, 0.51) == "baseline"
    assert choose_ranker(0.50, 0.53) == "lambdamart"
