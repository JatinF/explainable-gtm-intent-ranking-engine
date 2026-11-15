from datetime import date

import polars as pl

from gtm_intelligence.constants import FEATURE_COLUMNS, TINY, day_number
from gtm_intelligence.features import build_snapshots, validate_feature_columns
from gtm_intelligence.synthetic import Bundle, generate


def test_features_ignore_records_after_as_of() -> None:
    bundle = generate(TINY)
    original = build_snapshots(bundle)
    as_of = date(2026, 6, 3)
    day = day_number(as_of)
    trimmed = Bundle(
        profile=bundle.profile,
        accounts=bundle.accounts,
        contacts=bundle.contacts.with_columns(
            pl.when(pl.col("last_seen_day") > day)
            .then(0)
            .otherwise(pl.col("last_seen_day"))
            .alias("last_seen_day")
        ),
        events=bundle.events.filter(pl.col("day") <= day),
        intent=bundle.intent.filter(pl.col("day") <= day),
        opportunities=bundle.opportunities.filter(pl.col("opened_day") <= day).with_columns(
            pl.when(pl.col("outcome_day") > day)
            .then(1_000_000)
            .otherwise(pl.col("outcome_day"))
            .alias("outcome_day")
        ),
        documents=bundle.documents,
    )
    rebuilt = build_snapshots(trimmed)
    left = original.filter(pl.col("as_of") == as_of.isoformat()).sort("account_id")
    right = rebuilt.filter(pl.col("as_of") == as_of.isoformat()).sort("account_id")
    for column in FEATURE_COLUMNS:
        assert left.get_column(column).to_list() == right.get_column(column).to_list()


def test_label_is_not_a_feature_column() -> None:
    try:
        validate_feature_columns(["label", *FEATURE_COLUMNS])
    except ValueError as exc:
        assert "label" in str(exc) or "contract" in str(exc)
    else:
        raise AssertionError("label was accepted as a feature")


def test_future_meeting_is_absent_from_meetings_before() -> None:
    bundle = generate(TINY)
    frame = build_snapshots(bundle)
    qual = bundle.events.filter(pl.col("kind") == 4)
    assert qual.height > 0
    sample = qual.row(0, named=True)
    account = bundle.accounts.filter(pl.col("account_index") == sample["account_index"]).row(
        0, named=True
    )
    earlier = frame.filter(
        (pl.col("account_id") == account["account_id"]) & (pl.col("as_of_day") < sample["day"])
    )
    if earlier.height == 0:
        return
    assert min(earlier.get_column("meetings_before").to_list()) == 0
