"""Dataset calendar and feature contract. Counts are design targets for the full profile."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

SEED = 17
ORIGIN = date(2026, 1, 1)
HORIZON_DAYS = 300
SNAPSHOT_START = date(2026, 4, 1)
SNAPSHOT_END = date(2026, 9, 2)
SNAPSHOT_STEP_DAYS = 7
LABEL_WINDOW_DAYS = 30
TRAIN_BEFORE = date(2026, 7, 1)
VAL_BEFORE = date(2026, 8, 5)
DATASET_ID = "gtm-v1-seed-17"
NOTICE = "SYNTHETIC_GTM_NOT_A_VENDOR_SYSTEM"
TENANT = "SYN-TENANT-NORTHSTAR"
OTHER_TENANT = "SYN-TENANT-SOUTHBEND"

INDUSTRIES = (
    "Software",
    "Manufacturing",
    "Finance",
    "Healthcare",
    "Retail",
    "Logistics",
    "Energy",
    "Media",
)
REGIONS = ("West", "Central", "East", "North")
SEGMENTS = ("Growth", "Midmarket", "Enterprise")
ROLES = ("champion", "economic_buyer", "user", "blocker", "influencer")
TOPICS = (
    "pricing",
    "security",
    "migration",
    "analytics",
    "support",
    "integration",
    "renewal",
    "deployment",
)

PAGE = 1
PRICING = 2
EMAIL = 3
QUALIFYING = 4

PROFILE_FEATURES = (
    "employee_count",
    "industry_software",
    "industry_manufacturing",
    "industry_finance",
    "industry_healthcare",
    "industry_retail",
    "industry_logistics",
    "industry_energy",
    "industry_media",
    "region_west",
    "region_central",
    "region_east",
    "region_north",
    "segment_growth",
    "segment_midmarket",
    "segment_enterprise",
)
BEHAVIOR_FEATURES = (
    "website_visits_7d",
    "website_visits_30d",
    "website_visits_90d",
    "pricing_page_visits_14d",
    "email_events_30d",
    "intent_signal_7d",
    "intent_signal_30d",
    "intent_topic_diversity_30d",
    "active_contacts_30d",
    "decision_maker_contacts_30d",
    "meetings_before",
    "open_opportunity",
    "past_win",
    "stage_before",
    "engagement_growth_30d",
    "last_activity_days_ago",
    "stale_signal",
    "missing_intent",
)
FEATURE_COLUMNS = PROFILE_FEATURES + BEHAVIOR_FEATURES


@dataclass(frozen=True)
class Profile:
    name: str
    accounts: int
    events_per_account: int = 100
    contacts_per_account: int = 5
    intent_per_account: int = 20
    opportunities_per_account: int = 3
    documents_per_account: int = 2


FULL = Profile("full", 5000)
CI = Profile("ci", 200)
TINY = Profile("tiny", 80)


def snapshot_dates() -> tuple[date, ...]:
    day = SNAPSHOT_START
    found: list[date] = []
    while day <= SNAPSHOT_END:
        found.append(day)
        day += timedelta(days=SNAPSHOT_STEP_DAYS)
    return tuple(found)


def day_number(value: date) -> int:
    return (value - ORIGIN).days


def date_from_day(day: int) -> date:
    return ORIGIN + timedelta(days=day)


def iso_z(day: int) -> str:
    return date_from_day(day).isoformat() + "T00:00:00Z"


def split_name(value: date) -> str:
    if value < TRAIN_BEFORE:
        return "train"
    if value < VAL_BEFORE:
        return "validation"
    return "test"
