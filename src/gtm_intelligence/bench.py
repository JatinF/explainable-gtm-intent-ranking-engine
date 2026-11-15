"""Measure the study and write the artifacts the README quotes."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from gtm_intelligence.constants import DATASET_ID, NOTICE
from gtm_intelligence.dashboard import render
from gtm_intelligence.engine import Engine
from gtm_intelligence.features import profile_for


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="full")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/latest.json"))
    parser.add_argument("--write-docs", action="store_true")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    engine = Engine.build(profile_for(args.profile))
    retrieval_limit = None if args.profile == "full" else 80
    retrieval = engine.evaluate_retrieval(limit_accounts=retrieval_limit)
    elapsed = time.perf_counter() - started
    summary = _summary(engine, retrieval, args.profile, elapsed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _log_mlflow(summary)
    if args.write_docs:
        report = _markdown(summary)
        Path("docs").mkdir(exist_ok=True)
        Path("docs/evaluation_report.md").write_text(report, encoding="utf-8")
        Path("docs/dashboard.html").write_text(render(summary), encoding="utf-8")
        _fill_adr(summary)
    print(json.dumps({"served_classifier": summary["served_classifier"], "seconds": elapsed}))
    return 0


def _summary(engine: Engine, retrieval: dict[str, object], profile: str, elapsed: float) -> dict[str, Any]:
    report = engine.models.report
    counts = engine.bundle.counts()
    return {
        "dataset_id": DATASET_ID,
        "notice": NOTICE,
        "deployment": "NO-GO",
        "profile": profile,
        "counts": counts,
        "snapshot_rows": engine.snapshots.height,
        "seconds": elapsed,
        "classifier": {
            "logistic": report["logistic"],
            "lightgbm": report["lightgbm"],
        },
        "lightgbm_latency_seconds": report["lightgbm_latency_seconds"],
        "average_precision_interval": report["average_precision_interval"],
        "ranking_validation_ndcg_at_10": report["ranking_validation_ndcg_at_10"],
        "ranking_test": report["ranking_test"],
        "served_classifier": report["served_classifier"],
        "served_ranker": report["served_ranker"],
        "baseline_selected_on_validation": report["baseline_selected_on_validation"],
        "positive_rate": report["positive_rate"],
        "rows": report["rows"],
        "retrieval": retrieval,
        "drift": engine.drift(),
        "attribution_method": engine.attribution_method,
        "hardware": _hardware(),
        "python": platform.python_version(),
        "hosted_llm": "not-run",
        "pretrained_transformer": "not-run",
        "postgres": "not-run",
        "kubernetes": "not-run",
        "price": "none",
        "tokens": 0,
        "hyperparameters": report["hyperparameters"],
    }


def _markdown(summary: dict[str, Any]) -> str:
    logistic = summary["classifier"]["logistic"]
    boosted = summary["classifier"]["lightgbm"]
    ranking = summary["ranking_test"]
    retrieval = summary["retrieval"]
    lines = [
        "# Evaluation report",
        "",
        f"Dataset `{summary['dataset_id']}`, profile `{summary['profile']}`.",
        "The promotion rule was frozen before this run.",
        "",
        "| Metric | Logistic baseline | LightGBM |",
        "| --- | --- | --- |",
        _row("Average precision", logistic["average_precision"], boosted["average_precision"]),
        _row("ROC AUC", logistic["roc_auc"], boosted["roc_auc"]),
        _row("Brier score", logistic["brier"], boosted["brier"]),
        _row("ECE", logistic["ece"], boosted["ece"]),
        "",
        "| Ranking | Popularity | Recency | LambdaMART |",
        "| --- | --- | --- | --- |",
        "| NDCG@10 | "
        + " | ".join(_fmt(ranking[name]["ndcg_at_10"]) for name in ("popularity", "recency", "lambdamart"))
        + " |",
        "| Precision@10 | "
        + " | ".join(
            _fmt(ranking[name]["precision_at_10"]) for name in ("popularity", "recency", "lambdamart")
        )
        + " |",
        "",
        "| Retrieval | BM25 | Hashed embedding | Hybrid |",
        "| --- | --- | --- | --- |",
        "| Recall@5 | "
        + " | ".join(
            _fmt(retrieval[name]["recall_at_5"]) for name in ("bm25", "hashed_embedding", "hybrid")
        )
        + " |",
        "| MRR | "
        + " | ".join(_fmt(retrieval[name]["mrr"]) for name in ("bm25", "hashed_embedding", "hybrid"))
        + " |",
        "",
        f"Prediction p95 `{_fmt(summary['lightgbm_latency_seconds']['p95'])}` seconds "
        "on single-row `predict_proba`, 200 calls.",
        "Model inference cost: none. No hosted model was called. Tokens 0.",
        f"Served classifier `{summary['served_classifier']}`. Served ranker `{summary['served_ranker']}`.",
        "A pretrained sentence transformer was not-run. Embeddings are hashed tokens.",
        "",
    ]
    return "\n".join(lines)


def _fill_adr(summary: dict[str, Any]) -> None:
    path = Path("docs/adr/0001-baseline-versus-learned-ranker.md")
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    start = "<!-- result:start -->"
    end = "<!-- result:end -->"
    if start not in text or end not in text:
        return
    block = (
        f"{start}\n\n"
        f"Validation selected `{summary['baseline_selected_on_validation']}`.\n"
        f"Served ranker `{summary['served_ranker']}`.\n"
        f"Served classifier `{summary['served_classifier']}`.\n"
        f"Test NDCG@10 popularity {_fmt(summary['ranking_test']['popularity']['ndcg_at_10'])}, "
        f"recency {_fmt(summary['ranking_test']['recency']['ndcg_at_10'])}, "
        f"LambdaMART {_fmt(summary['ranking_test']['lambdamart']['ndcg_at_10'])}.\n\n"
        f"{end}"
    )
    pre, rest = text.split(start, 1)
    _old, post = rest.split(end, 1)
    path.write_text(pre + block + post, encoding="utf-8")


def _row(name: str, left: float, right: float) -> str:
    return f"| {name} | {_fmt(left)} | {_fmt(right)} |"


def _fmt(value: float) -> str:
    return format(float(value), ".10f")


def _log_mlflow(summary: dict[str, Any]) -> None:
    import os

    import mlflow

    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    destination = Path("mlruns").resolve()
    mlflow.set_tracking_uri(destination.as_uri())
    mlflow.set_experiment("gtm-intent")
    with mlflow.start_run(run_name=str(summary["served_classifier"])):
        logistic = summary["classifier"]["logistic"]
        boosted = summary["classifier"]["lightgbm"]
        mlflow.log_metric("logistic_average_precision", float(logistic["average_precision"]))
        mlflow.log_metric("lightgbm_average_precision", float(boosted["average_precision"]))
        mlflow.log_param("dataset_id", summary["dataset_id"])
        mlflow.log_param("served_classifier", summary["served_classifier"])
        mlflow.log_param("served_ranker", summary["served_ranker"])


def _hardware() -> dict[str, object]:
    if sys.platform != "win32":
        return {"system": platform.system(), "processor": platform.processor()}
    script = (
        "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 "
        "Name,NumberOfCores,NumberOfLogicalProcessors; "
        "$os = Get-CimInstance Win32_OperatingSystem | "
        "Select-Object FreePhysicalMemory,TotalVisibleMemorySize; "
        "[pscustomobject]@{name=$cpu.Name; cores=$cpu.NumberOfCores; "
        "logical=$cpu.NumberOfLogicalProcessors; free_kb=$os.FreePhysicalMemory; "
        "total_kb=$os.TotalVisibleMemorySize} | ConvertTo-Json -Compress"
    )
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    return {
        "processor": payload["name"],
        "cores": payload["cores"],
        "logical_processors": payload["logical"],
        "free_physical_memory_kb": payload["free_kb"],
        "total_visible_memory_kb": payload["total_kb"],
        "system": "Windows",
    }
