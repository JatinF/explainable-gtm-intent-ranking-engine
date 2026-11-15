"""Train the baseline classifier, the boosted classifier, and the grouped ranker."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from gtm_intelligence.constants import FEATURE_COLUMNS
from gtm_intelligence.decision import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    choose_baseline,
    choose_classifier,
    choose_ranker,
)
from gtm_intelligence.features import matrix, slice_split
from gtm_intelligence.metrics import (
    classification_scores,
    expected_calibration_error,
    group_sizes,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

N_ESTIMATORS = 60
LEARNING_RATE = 0.05
NUM_LEAVES = 15
MIN_CHILD_SAMPLES = 20
LOGREG_C = 1.0
LOGREG_MAX_ITER = 500
RANDOM_STATE = 17


@dataclass
class TrainedModels:
    scaler: StandardScaler
    logistic: CalibratedClassifierCV
    boosted: CalibratedClassifierCV
    boosted_tree: lgb.LGBMClassifier
    ranker: lgb.LGBMRanker
    served_classifier: str
    served_ranker: str
    baseline_name: str
    report: dict[str, object]


def _xy(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ordered = frame.sort(["territory_id", "as_of", "account_id"])
    features = matrix(ordered)
    labels = np.asarray(ordered.get_column("label").to_numpy(), dtype=np.int32)
    return features, labels


def _groups(frame: pl.DataFrame) -> np.ndarray:
    ordered = frame.sort(["territory_id", "as_of", "account_id"])
    return group_sizes(
        ordered.get_column("territory_id").to_list(),
        ordered.get_column("as_of").to_list(),
    )


def _rank_block(labels: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    return {
        "ndcg_at_5": ndcg_at_k(labels, scores, groups, 5),
        "ndcg_at_10": ndcg_at_k(labels, scores, groups, 10),
        "precision_at_10": precision_at_k(labels, scores, groups, 10),
        "recall_at_10": recall_at_k(labels, scores, groups, 10),
    }


def _column_scores(frame: pl.DataFrame, column: str, higher_is_better: bool) -> np.ndarray:
    ordered = frame.sort(["territory_id", "as_of", "account_id"])
    values = np.asarray(ordered.get_column(column).to_numpy(), dtype=np.float64)
    return values if higher_is_better else -values


def _bootstrap_ap(truth: np.ndarray, probability: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score

    boundaries = np.cumsum(groups)
    starts = np.concatenate([np.zeros(1, dtype=np.int32), boundaries[:-1]])
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    draws: list[float] = []
    width = len(groups)
    for _ in range(BOOTSTRAP_DRAWS):
        chosen = generator.integers(0, width, size=width)
        parts_y = [truth[starts[index] : boundaries[index]] for index in chosen]
        parts_p = [probability[starts[index] : boundaries[index]] for index in chosen]
        sample_y = np.concatenate(parts_y)
        sample_p = np.concatenate(parts_p)
        if len(set(sample_y.tolist())) < 2:
            continue
        draws.append(float(average_precision_score(sample_y, sample_p)))
    if not draws:
        return {"low": float("nan"), "high": float("nan"), "draws": 0}
    ordered = np.sort(np.asarray(draws))
    low = ordered[max(0, int(0.025 * (len(ordered) - 1)))]
    high = ordered[min(len(ordered) - 1, int(0.975 * (len(ordered) - 1)))]
    return {"low": float(low), "high": float(high), "draws": len(draws)}


def _latency(model: CalibratedClassifierCV, features: np.ndarray) -> dict[str, float]:
    import time

    samples = []
    width = features.shape[0]
    for index in range(200):
        row = features[index % width : index % width + 1]
        started = time.perf_counter()
        model.predict_proba(row)
        samples.append(time.perf_counter() - started)
    ordered = np.sort(np.asarray(samples))
    return {
        "min": float(ordered[0]),
        "p50": float(ordered[len(ordered) // 2]),
        "p95": float(ordered[max(0, int(0.95 * (len(ordered) - 1)))]),
        "max": float(ordered[-1]),
        "calls": 200,
    }


def train_models(frame: pl.DataFrame) -> TrainedModels:
    train = slice_split(frame, "train")
    validation = slice_split(frame, "validation")
    test = slice_split(frame, "test")
    for name, part in ("train", train), ("validation", validation), ("test", test):
        if part.height == 0 or part.get_column("label").n_unique() < 2:
            raise RuntimeError(f"{name} split is empty or has one class")
    x_train, y_train = _xy(train)
    x_validation, y_validation = _xy(validation)
    x_test, y_test = _xy(test)
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(x_train)
    scaled_validation = scaler.transform(x_validation)
    scaled_test = scaler.transform(x_test)
    logistic_base = LogisticRegression(
        C=LOGREG_C,
        max_iter=LOGREG_MAX_ITER,
        solver="lbfgs",
        random_state=RANDOM_STATE,
    )
    logistic_base.fit(scaled_train, y_train)
    logistic = CalibratedClassifierCV(logistic_base, method="sigmoid", cv="prefit")
    logistic.fit(scaled_validation, y_validation)
    tree = lgb.LGBMClassifier(
        n_estimators=N_ESTIMATORS,
        learning_rate=LEARNING_RATE,
        num_leaves=NUM_LEAVES,
        min_child_samples=MIN_CHILD_SAMPLES,
        random_state=RANDOM_STATE,
        verbosity=-1,
    )
    tree.fit(x_train, y_train)
    boosted = CalibratedClassifierCV(tree, method="sigmoid", cv="prefit")
    boosted.fit(x_validation, y_validation)
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=N_ESTIMATORS,
        learning_rate=LEARNING_RATE,
        num_leaves=NUM_LEAVES,
        min_child_samples=MIN_CHILD_SAMPLES,
        random_state=RANDOM_STATE,
        verbosity=-1,
        label_gain=[0, 1],
    )
    ranker.fit(x_train, y_train, group=_groups(train).tolist())
    logistic_p = logistic.predict_proba(scaled_test)[:, 1]
    boosted_p = boosted.predict_proba(x_test)[:, 1]
    logistic_scores = classification_scores(y_test, logistic_p)
    boosted_scores = classification_scores(y_test, boosted_p)
    logistic_scores["ece"] = expected_calibration_error(y_test, logistic_p)
    boosted_scores["ece"] = expected_calibration_error(y_test, boosted_p)
    latency = _latency(boosted, x_test)
    served_classifier = choose_classifier(
        logistic_scores["average_precision"],
        boosted_scores["average_precision"],
        logistic_scores["brier"],
        boosted_scores["brier"],
        latency["p95"],
    )
    test_groups = _groups(test)
    val_groups = _groups(validation)
    y_val = _xy(validation)[1]
    popularity_val = ndcg_at_k(
        y_val, _column_scores(validation, "website_visits_30d", True), val_groups, 10
    )
    recency_val = ndcg_at_k(
        y_val, _column_scores(validation, "last_activity_days_ago", False), val_groups, 10
    )
    baseline_name = choose_baseline(popularity_val, recency_val)
    rank_scores = {
        "popularity": _rank_block(
            y_test, _column_scores(test, "website_visits_30d", True), test_groups
        ),
        "recency": _rank_block(
            y_test, _column_scores(test, "last_activity_days_ago", False), test_groups
        ),
        "lambdamart": _rank_block(
            y_test, np.asarray(ranker.predict(x_test), dtype=np.float64), test_groups
        ),
    }
    served_ranker = choose_ranker(
        rank_scores[baseline_name]["ndcg_at_10"],
        rank_scores["lambdamart"]["ndcg_at_10"],
    )
    report: dict[str, object] = {
        "rows": {"train": train.height, "validation": validation.height, "test": test.height},
        "positive_rate": {
            "train": float(y_train.mean()),
            "validation": float(y_validation.mean()),
            "test": float(y_test.mean()),
        },
        "logistic": logistic_scores,
        "lightgbm": boosted_scores,
        "lightgbm_latency_seconds": latency,
        "average_precision_interval": {
            "logistic": _bootstrap_ap(y_test, logistic_p, test_groups),
            "lightgbm": _bootstrap_ap(y_test, boosted_p, test_groups),
            "method": "territory-week block bootstrap",
            "seed": BOOTSTRAP_SEED,
            "draws": BOOTSTRAP_DRAWS,
        },
        "ranking_validation_ndcg_at_10": {
            "popularity": popularity_val,
            "recency": recency_val,
        },
        "ranking_test": rank_scores,
        "served_classifier": served_classifier,
        "served_ranker": served_ranker,
        "baseline_selected_on_validation": baseline_name,
        "feature_columns": list(FEATURE_COLUMNS),
        "hyperparameters": {
            "n_estimators": N_ESTIMATORS,
            "learning_rate": LEARNING_RATE,
            "num_leaves": NUM_LEAVES,
            "min_child_samples": MIN_CHILD_SAMPLES,
            "logreg_C": LOGREG_C,
            "class_weight": None,
            "random_state": RANDOM_STATE,
        },
    }
    return TrainedModels(
        scaler=scaler,
        logistic=logistic,
        boosted=boosted,
        boosted_tree=tree,
        ranker=ranker,
        served_classifier=served_classifier,
        served_ranker=served_ranker,
        baseline_name=baseline_name,
        report=report,
    )
