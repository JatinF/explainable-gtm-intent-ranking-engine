"""Point-in-time snapshots. A row at as_of uses only records on or before that day."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from gtm_intelligence.constants import (
    EMAIL,
    FEATURE_COLUMNS,
    INDUSTRIES,
    LABEL_WINDOW_DAYS,
    PAGE,
    PRICING,
    QUALIFYING,
    REGIONS,
    SEGMENTS,
    TENANT,
    Profile,
    date_from_day,
    day_number,
    snapshot_dates,
    split_name,
)
from gtm_intelligence.synthetic import Bundle

FORBIDDEN_COLUMNS = frozenset({"label", "latent", "won_future", "future_meeting"})


def validate_feature_columns(columns: list[str] | tuple[str, ...]) -> None:
    overlap = FORBIDDEN_COLUMNS.intersection(columns)
    if overlap:
        raise ValueError(f"feature contract rejected {sorted(overlap)}")
    if tuple(columns) != FEATURE_COLUMNS:
        raise ValueError("feature contract does not match FEATURE_COLUMNS")


def _flags(value: str, choices: tuple[str, ...], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{choice.lower()}": 1.0 if value == choice else 0.0 for choice in choices}


def _window(days: np.ndarray, kinds: np.ndarray, low: int, high: int, kind: int | None) -> int:
    mask = (days > low) & (days <= high)
    if kind is None:
        return int(mask.sum())
    return int((mask & (kinds == kind)).sum())


def _behavior(
    days: np.ndarray,
    kinds: np.ndarray,
    intent_days: np.ndarray,
    intent_values: np.ndarray,
    intent_topics: np.ndarray,
    contact_days: np.ndarray,
    contact_roles: np.ndarray,
    opened: np.ndarray,
    outcome: np.ndarray,
    won: np.ndarray,
    as_of_day: int,
) -> dict[str, float]:
    web = (kinds == PAGE) | (kinds == PRICING)
    visits_7 = int(((days > as_of_day - 7) & (days <= as_of_day) & web).sum())
    visits_30 = int(((days > as_of_day - 30) & (days <= as_of_day) & web).sum())
    visits_90 = int(((days > as_of_day - 90) & (days <= as_of_day) & web).sum())
    visits_prev = int(((days > as_of_day - 60) & (days <= as_of_day - 30) & web).sum())
    pricing = _window(days, kinds, as_of_day - 14, as_of_day, PRICING)
    emails = _window(days, kinds, as_of_day - 30, as_of_day, EMAIL)
    meetings = int(((days <= as_of_day) & (kinds == QUALIFYING)).sum())
    intent_7 = (intent_days > as_of_day - 7) & (intent_days <= as_of_day)
    intent_30 = (intent_days > as_of_day - 30) & (intent_days <= as_of_day)
    signal_7 = float(intent_values[intent_7].mean()) if intent_7.any() else 0.0
    signal_30 = float(intent_values[intent_30].mean()) if intent_30.any() else 0.0
    diversity = float(len(set(intent_topics[intent_30].tolist()))) if intent_30.any() else 0.0
    contact_30 = (contact_days > as_of_day - 30) & (contact_days <= as_of_day)
    decision = contact_30 & ((contact_roles == 0) | (contact_roles == 1))
    visible_open = (opened <= as_of_day) & (outcome > as_of_day)
    past_win = (outcome <= as_of_day) & (won == 1)
    stage_source = opened[opened <= as_of_day]
    if stage_source.size:
        stage = float(min(3, 1 + int((as_of_day - int(stage_source.max())) / 20)))
    else:
        stage = 0.0
    seen = days[days <= as_of_day]
    if seen.size:
        last_age = float(as_of_day - int(seen.max()))
    else:
        last_age = 999.0
    growth = (visits_30 - visits_prev) / max(visits_prev, 1)
    return {
        "website_visits_7d": float(visits_7),
        "website_visits_30d": float(visits_30),
        "website_visits_90d": float(visits_90),
        "pricing_page_visits_14d": float(pricing),
        "email_events_30d": float(emails),
        "intent_signal_7d": signal_7,
        "intent_signal_30d": signal_30,
        "intent_topic_diversity_30d": diversity,
        "active_contacts_30d": float(contact_30.sum()),
        "decision_maker_contacts_30d": float(decision.sum()),
        "meetings_before": float(meetings),
        "open_opportunity": 1.0 if visible_open.any() else 0.0,
        "past_win": 1.0 if past_win.any() else 0.0,
        "stage_before": stage,
        "engagement_growth_30d": float(growth),
        "last_activity_days_ago": last_age,
        "stale_signal": 1.0 if last_age > 21 else 0.0,
        "missing_intent": 0.0 if intent_30.any() else 1.0,
    }


def _label(days: np.ndarray, kinds: np.ndarray, as_of_day: int) -> int:
    window = (days > as_of_day) & (days <= as_of_day + LABEL_WINDOW_DAYS)
    return int((window & (kinds == QUALIFYING)).any())


def build_snapshots(bundle: Bundle) -> pl.DataFrame:
    validate_feature_columns(FEATURE_COLUMNS)
    accounts = bundle.accounts.sort("account_index")
    events = bundle.events.sort(["account_index", "day"])
    intent = bundle.intent.sort(["account_index", "day"])
    contacts = bundle.contacts.sort("account_index")
    opportunities = bundle.opportunities.sort("account_index")
    by_account = _index_frames(events, intent, contacts, opportunities)
    rows: list[dict[str, object]] = []
    for as_of in snapshot_dates():
        as_of_day = day_number(as_of)
        for record in accounts.iter_rows(named=True):
            if record["tenant_id"] != TENANT:
                continue
            index = int(record["account_index"])
            (
                days,
                kinds,
                intent_days,
                intent_values,
                intent_topics,
                contact_days,
                contact_roles,
                opened,
                outcome,
                won,
            ) = by_account[index]
            behavior = _behavior(
                days,
                kinds,
                intent_days,
                intent_values,
                intent_topics,
                contact_days,
                contact_roles,
                opened,
                outcome,
                won,
                as_of_day,
            )
            row: dict[str, object] = {
                "account_index": index,
                "account_id": record["account_id"],
                "tenant_id": record["tenant_id"],
                "territory_id": record["territory_id"],
                "as_of": as_of.isoformat(),
                "as_of_day": as_of_day,
                "split": split_name(as_of),
                "employee_count": float(record["employee_count"]),
            }
            row.update(_flags(str(record["industry"]), INDUSTRIES, "industry"))
            row.update(_flags(str(record["region"]), REGIONS, "region"))
            row.update(_flags(str(record["segment"]), SEGMENTS, "segment"))
            row.update(behavior)
            row["label"] = _label(days, kinds, as_of_day)
            rows.append(row)
    frame = pl.DataFrame(rows)
    validate_feature_columns([name for name in FEATURE_COLUMNS])
    missing = [name for name in FEATURE_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"snapshot missing {missing}")
    return frame


def matrix(frame: pl.DataFrame) -> np.ndarray:
    validate_feature_columns(FEATURE_COLUMNS)
    selected = frame.select(list(FEATURE_COLUMNS))
    return np.asarray(selected.to_numpy(), dtype=np.float64)


AccountArrays = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]


def _index_frames(
    events: pl.DataFrame,
    intent: pl.DataFrame,
    contacts: pl.DataFrame,
    opportunities: pl.DataFrame,
) -> dict[int, AccountArrays]:
    role_codes = {"champion": 0, "economic_buyer": 1, "user": 2, "blocker": 3, "influencer": 4}
    packed: dict[int, AccountArrays] = {}
    event_groups = _groups(events, ("day", "kind"))
    intent_groups = _groups(intent, ("day", "intensity", "topic"))
    contact_groups = _groups(contacts, ("last_seen_day", "role"))
    opportunity_groups = _groups(opportunities, ("opened_day", "outcome_day", "won"))
    indexes = set(event_groups) | set(intent_groups) | set(contact_groups) | set(opportunity_groups)
    empty_i = np.zeros(0, dtype=np.int32)
    empty_f = np.zeros(0, dtype=np.float64)
    empty_s = np.zeros(0, dtype=object)
    for index in indexes:
        event = event_groups.get(index)
        intent_row = intent_groups.get(index)
        contact = contact_groups.get(index)
        opportunity = opportunity_groups.get(index)
        roles = (
            np.asarray([role_codes[str(role)] for role in contact[1]], dtype=np.int32)
            if contact is not None
            else empty_i
        )
        packed[index] = (
            np.asarray(event[0], dtype=np.int32) if event is not None else empty_i,
            np.asarray(event[1], dtype=np.int32) if event is not None else empty_i,
            np.asarray(intent_row[0], dtype=np.int32) if intent_row is not None else empty_i,
            np.asarray(intent_row[1], dtype=np.float64) if intent_row is not None else empty_f,
            np.asarray(intent_row[2], dtype=object) if intent_row is not None else empty_s,
            np.asarray(contact[0], dtype=np.int32) if contact is not None else empty_i,
            roles,
            np.asarray(opportunity[0], dtype=np.int32) if opportunity is not None else empty_i,
            np.asarray(opportunity[1], dtype=np.int32) if opportunity is not None else empty_i,
            np.asarray(opportunity[2], dtype=np.int32) if opportunity is not None else empty_i,
        )
    return packed


def _groups(frame: pl.DataFrame, columns: tuple[str, ...]) -> dict[int, tuple[np.ndarray, ...]]:
    grouped: dict[int, tuple[np.ndarray, ...]] = {}
    if frame.height == 0:
        return grouped
    for index, part in frame.partition_by("account_index", as_dict=True).items():
        key = int(index[0] if isinstance(index, tuple) else index)
        grouped[key] = tuple(part.get_column(name).to_numpy() for name in columns)
    return grouped


def slice_split(frame: pl.DataFrame, name: str) -> pl.DataFrame:
    return frame.filter(pl.col("split") == name)


def profile_for(name: str) -> Profile:
    from gtm_intelligence.constants import CI, FULL, TINY

    profiles = {"full": FULL, "ci": CI, "tiny": TINY}
    if name not in profiles:
        raise ValueError(f"unknown profile {name}")
    return profiles[name]


def max_feature_day(as_of: date) -> int:
    return day_number(as_of)


def future_cutoff(as_of: date) -> date:
    return date_from_day(day_number(as_of) + LABEL_WINDOW_DAYS)
