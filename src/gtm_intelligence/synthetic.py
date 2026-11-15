"""Deterministic synthetic B2B tables. No NumPy random stream and no vendor extract."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from gtm_intelligence.constants import (
    EMAIL,
    HORIZON_DAYS,
    INDUSTRIES,
    OTHER_TENANT,
    PAGE,
    PRICING,
    QUALIFYING,
    REGIONS,
    ROLES,
    SEED,
    SEGMENTS,
    TENANT,
    TOPICS,
    Profile,
    iso_z,
)


def mix(index: int, salt: int) -> int:
    return (index * 2246822519 + salt * 3266489917 + SEED * 668265263) & 0xFFFFFFFF


@dataclass(frozen=True)
class Bundle:
    profile: Profile
    accounts: pl.DataFrame
    contacts: pl.DataFrame
    events: pl.DataFrame
    intent: pl.DataFrame
    opportunities: pl.DataFrame
    documents: pl.DataFrame

    def counts(self) -> dict[str, int]:
        return {
            "accounts": self.accounts.height,
            "contacts": self.contacts.height,
            "events": self.events.height,
            "intent_events": self.intent.height,
            "opportunities": self.opportunities.height,
            "documents": self.documents.height,
        }


def _account_row(index: int) -> dict[str, object]:
    latent = mix(index, 1) / 0xFFFFFFFF
    return {
        "account_index": index,
        "account_id": f"SYN-ACC-{index:04d}",
        "industry": INDUSTRIES[mix(index, 2) % len(INDUSTRIES)],
        "employee_count": 40 + mix(index, 3) % 4960,
        "region": REGIONS[mix(index, 4) % len(REGIONS)],
        "segment": SEGMENTS[mix(index, 5) % len(SEGMENTS)],
        "territory_id": f"SYN-TER-{index % 20:02d}",
        "tenant_id": OTHER_TENANT if index % 100 == 0 else TENANT,
        "latent": latent,
    }


def _qualifying_days(index: int, latent: float) -> list[int]:
    """Place meetings inside the train, validation, and test label windows."""
    found: list[int] = []
    bands = ((52, 53, 100, 40), (54, 55, 185, 20), (56, 57, 220, 20))
    threshold = 30 + int(latent * 40)
    for salt, day_salt, start, width in bands:
        if mix(index, salt) % 100 < threshold:
            found.append(start + mix(index, day_salt) % width)
    return found


def _event_rows(index: int, latent: float) -> list[dict[str, object]]:
    qualifying = _qualifying_days(index, latent)
    rows: list[dict[str, object]] = []
    slot = 0
    for day in qualifying:
        rows.append(_event(index, slot, day, QUALIFYING))
        slot += 1
    email_slots = 20
    web_slots = 100 - slot - email_slots
    clustered = 30 if qualifying else 0
    anchor = min(qualifying) if qualifying else 0
    for offset in range(email_slots):
        day = mix(index, 200 + offset) % HORIZON_DAYS
        rows.append(_event(index, slot, day, EMAIL))
        slot += 1
    for offset in range(web_slots):
        if qualifying and offset < clustered:
            day = max(0, anchor - 1 - (mix(index, 400 + offset) % 21))
        else:
            day = mix(index, 600 + offset) % HORIZON_DAYS
        kind = PRICING if mix(index, 800 + offset) % 7 == 0 else PAGE
        rows.append(_event(index, slot, day, kind))
        slot += 1
    if len(rows) != 100:
        raise RuntimeError(f"account {index} produced {len(rows)} events")
    return rows


def _event(index: int, slot: int, day: int, kind: int) -> dict[str, object]:
    return {
        "event_id": f"SYN-EVT-{index:04d}-{slot:03d}",
        "account_index": index,
        "day": day,
        "timestamp": iso_z(day),
        "kind": kind,
    }


def _contact_rows(index: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for slot in range(5):
        day = mix(index, 900 + slot) % HORIZON_DAYS
        rows.append(
            {
                "contact_id": f"SYN-CON-{index:04d}-{slot}",
                "account_index": index,
                "role": ROLES[slot],
                "seniority": "senior" if slot < 2 else "staff",
                "department": "revenue" if slot < 3 else "operations",
                "last_seen_day": day,
                "last_seen": iso_z(day),
            }
        )
    return rows


def _intent_rows(index: int, latent: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for slot in range(20):
        day = mix(index, 1100 + slot) % HORIZON_DAYS
        intensity = ((mix(index, 1300 + slot) % 1000) / 1000) * (0.25 + 0.75 * latent)
        rows.append(
            {
                "intent_id": f"SYN-INT-{index:04d}-{slot:02d}",
                "account_index": index,
                "day": day,
                "timestamp": iso_z(day),
                "topic": TOPICS[mix(index, 1500 + slot) % len(TOPICS)],
                "intensity": round(intensity, 6),
            }
        )
    return rows


def _opportunity_rows(index: int, latent: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for slot, opened in enumerate((30, 100, 180)):
        outcome = opened + 45
        rows.append(
            {
                "opportunity_id": f"SYN-OPP-{index:04d}-{slot}",
                "account_index": index,
                "opened_day": opened,
                "outcome_day": outcome,
                "opened": iso_z(opened),
                "outcome": iso_z(outcome),
                "won": 1 if latent > 0.82 else 0,
            }
        )
    return rows


def _document_rows(index: int) -> list[dict[str, object]]:
    lexical_day = 80 + mix(index, 1600) % 120
    paraphrase_day = 90 + mix(index, 1601) % 120
    topic = TOPICS[mix(index, 1602) % len(TOPICS)]
    lexical = (
        f"Account SYN-ACC-{index:04d} reviewed list price and a {topic} discount request."
    )
    paraphrase = (
        f"Account SYN-ACC-{index:04d} committee requested a commercial proposal "
        f"covering {topic} renewal terms."
    )
    return [
        {
            "document_id": f"SYN-DOC-{index:04d}-L",
            "account_index": index,
            "day": lexical_day,
            "timestamp": iso_z(lexical_day),
            "text": lexical,
            "query": f"list price {topic}",
            "relevant": 1,
        },
        {
            "document_id": f"SYN-DOC-{index:04d}-P",
            "account_index": index,
            "day": paraphrase_day,
            "timestamp": iso_z(paraphrase_day),
            "text": paraphrase,
            "query": f"pricing discussion {topic}",
            "relevant": 1,
        },
    ]


def generate(profile: Profile) -> Bundle:
    accounts: list[dict[str, object]] = []
    contacts: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    intent: list[dict[str, object]] = []
    opportunities: list[dict[str, object]] = []
    documents: list[dict[str, object]] = []
    for index in range(1, profile.accounts + 1):
        account = _account_row(index)
        latent_value = account["latent"]
        latent = float(latent_value) if isinstance(latent_value, (int, float)) else 0.0
        accounts.append(account)
        contacts.extend(_contact_rows(index))
        events.extend(_event_rows(index, latent))
        intent.extend(_intent_rows(index, latent))
        opportunities.extend(_opportunity_rows(index, latent))
        documents.extend(_document_rows(index))
    return Bundle(
        profile=profile,
        accounts=pl.DataFrame(accounts),
        contacts=pl.DataFrame(contacts),
        events=pl.DataFrame(events),
        intent=pl.DataFrame(intent),
        opportunities=pl.DataFrame(opportunities),
        documents=pl.DataFrame(documents),
    )
