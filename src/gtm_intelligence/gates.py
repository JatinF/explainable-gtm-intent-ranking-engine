"""Readiness table. This module does not open a socket."""

from __future__ import annotations

import os

from gtm_intelligence.constants import NOTICE


def report() -> dict[str, str]:
    return {
        "notice": NOTICE,
        "deployment": "NO-GO",
        "postgres": _optional("DATABASE_URL"),
        "hosted_llm": "not-run",
        "pretrained_transformer": "not-run",
        "kubernetes": "not-run",
        "crm": "not-run",
        "price": "none",
        "tokens": "0",
    }


def _optional(name: str) -> str:
    value = os.environ.get(name, "")
    if value == "":
        return "not-run"
    if value.startswith("postgres://127.0.0.1") or value.startswith("postgres://localhost"):
        return "local-configured"
    return "remote-blocked"
