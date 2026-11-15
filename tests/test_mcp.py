import asyncio
import json

from mcp.client import Client

from gtm_intelligence.engine import Engine
from gtm_intelligence.mcp_server import build_server


def test_mcp_tools_are_read_only_and_match_the_model(engine: Engine) -> None:
    asyncio.run(_check(engine))


async def _check(engine: Engine) -> None:
    server = build_server(engine)
    async with Client(server) as client:
        listed = await client.list_tools()
        names = {tool.name for tool in listed.tools}
        assert "get_propensity_prediction" in names
        assert "train" not in names
        result = await client.call_tool(
            "get_propensity_prediction",
            {"account_id": "SYN-ACC-0001", "as_of": "2026-09-02", "tenant_id": "SYN-TENANT-NORTHSTAR"},
        )
    payload = json.loads(_text(result))
    direct = engine.predict("SYN-ACC-0001", "2026-09-02", "SYN-TENANT-NORTHSTAR")
    assert payload["propensity_probability"] == direct["propensity_probability"]
    assert payload["rank_score_note"] == "ordering score, not a probability"


def _text(result: object) -> str:
    content = getattr(result, "content", None)
    if isinstance(content, list) and content:
        text = getattr(content[0], "text", None)
        if isinstance(text, str):
            return text
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return json.dumps(structured)
    raise AssertionError("MCP result did not carry text")
