from pathlib import Path

from gtm_intelligence.gates import report


def test_source_does_not_call_a_hosted_model() -> None:
    banned = ("openai", "anthropic", "langchain_openai", "sentence_transformers")
    for path in Path("src/gtm_intelligence").glob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        for name in banned:
            assert name not in text


def test_unset_services_stay_not_run(monkeypatch: object) -> None:
    import os

    os.environ.pop("DATABASE_URL", None)
    body = report()
    assert body["postgres"] == "not-run"
    assert body["deployment"] == "NO-GO"


def test_committed_report_matches_benchmark() -> None:
    bench = Path("benchmarks/latest.json")
    report_path = Path("docs/evaluation_report.md")
    if not bench.exists() or not report_path.exists():
        return
    import json

    summary = json.loads(bench.read_text(encoding="utf-8"))
    text = report_path.read_text(encoding="utf-8")
    logistic = summary["classifier"]["logistic"]["average_precision"]
    boosted = summary["classifier"]["lightgbm"]["average_precision"]
    assert format(float(logistic), ".10f") in text
    assert format(float(boosted), ".10f") in text
    assert summary["served_classifier"] in text
    assert summary["served_ranker"] in text
