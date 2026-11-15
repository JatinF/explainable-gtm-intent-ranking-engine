"""Read-only MCP tools. Training and rollback are not exposed here."""

from __future__ import annotations

import json

from mcp.server import MCPServer

from gtm_intelligence.engine import Engine


def build_server(engine: Engine) -> MCPServer:
    server = MCPServer("gtm-intelligence")

    @server.tool()
    def get_account_profile(account_id: str, tenant_id: str) -> str:
        """Return account attributes for the caller's tenant."""
        return _json(_profile(engine, account_id, tenant_id))

    @server.tool()
    def get_propensity_prediction(account_id: str, as_of: str, tenant_id: str) -> str:
        """Return the calibrated probability and a separate rank score."""
        return _json(engine.predict(account_id, as_of, tenant_id))

    @server.tool()
    def get_ranked_accounts(territory_id: str, as_of: str, tenant_id: str) -> str:
        """Rank eligible accounts. Scores are ordering scores, not probabilities."""
        return _json(engine.rank(territory_id, as_of, tenant_id))

    @server.tool()
    def explain_prediction(account_id: str, as_of: str, tenant_id: str) -> str:
        """Return feature attribution and evidence identifiers."""
        return _json(engine.explain(account_id, as_of, tenant_id))

    @server.tool()
    def get_recent_intent_signals(account_id: str, as_of: str, tenant_id: str) -> str:
        """Return intent rows on or before as_of."""
        rows = [row for row in engine.evidence(account_id, as_of, tenant_id) if row["kind"] == "intent"]
        return _json(rows)

    @server.tool()
    def search_account_evidence(account_id: str, as_of: str, tenant_id: str, query: str) -> str:
        """Return evidence whose text contains a query token. The query cannot add facts."""
        tokens = {part.lower() for part in query.split() if part}
        rows = []
        for row in engine.evidence(account_id, as_of, tenant_id):
            text = str(row["text"]).lower()
            if any(token in text for token in tokens):
                rows.append(row)
        return _json(rows)

    @server.tool()
    def get_buying_committee(account_id: str, tenant_id: str) -> str:
        """Return synthetic contacts for the account."""
        return _json(_contacts(engine, account_id, tenant_id))

    @server.tool()
    def recommend_next_action(account_id: str, as_of: str, tenant_id: str) -> str:
        """Suggest a human-reviewed action. Nothing is executed."""
        explanation = engine.explain(account_id, as_of, tenant_id)
        return _json(
            {
                "account_id": account_id,
                "model_version": explanation["model_version"],
                "requires_human_review": True,
                "executed": False,
                "abstained": explanation["abstained"],
            }
        )

    return server


def _profile(engine: Engine, account_id: str, tenant_id: str) -> dict[str, object]:
    account = engine._require_tenant(account_id, tenant_id)
    return {
        "account_id": account["account_id"],
        "industry": account["industry"],
        "employee_count": account["employee_count"],
        "region": account["region"],
        "segment": account["segment"],
        "territory_id": account["territory_id"],
        "tenant_id": account["tenant_id"],
    }


def _contacts(engine: Engine, account_id: str, tenant_id: str) -> list[dict[str, object]]:
    account = engine._require_tenant(account_id, tenant_id)
    import polars as pl

    frame = engine.bundle.contacts.filter(pl.col("account_index") == int(account["account_index"]))
    return [
        {
            "contact_id": row["contact_id"],
            "role": row["role"],
            "seniority": row["seniority"],
            "department": row["department"],
        }
        for row in frame.iter_rows(named=True)
    ]


def _json(payload: object) -> str:
    return json.dumps(payload)
