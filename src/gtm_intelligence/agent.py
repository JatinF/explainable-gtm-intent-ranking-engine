"""Deterministic explanation graph.

LangGraph orders the steps. No language-model client is called, and the draft
can only repeat numbers already produced by the models.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from gtm_intelligence.engine import Engine


class AgentState(TypedDict, total=False):
    account_id: str
    as_of: str
    tenant_id: str
    question: str
    explanation: dict[str, object]
    text: str


def explain_account(
    engine: Engine,
    account_id: str,
    as_of: str,
    tenant_id: str,
    question: str,
) -> dict[str, object]:
    graph = _graph(engine)
    result = graph.invoke(
        {
            "account_id": account_id,
            "as_of": as_of,
            "tenant_id": tenant_id,
            "question": question,
        }
    )
    return {"question": question, "text": result["text"], "explanation": result["explanation"]}


def _graph(engine: Engine) -> Any:
    def load(state: AgentState) -> AgentState:
        explanation = engine.explain(
            str(state["account_id"]),
            str(state["as_of"]),
            str(state["tenant_id"]),
        )
        return {**state, "explanation": explanation}

    def draft(state: AgentState) -> AgentState:
        explanation = state["explanation"]
        probability = f"{_number(explanation['propensity_probability']):.6f}"
        if explanation["abstained"]:
            text = (
                f"Model {explanation['model_version']} probability {probability} "
                "is a calibrated classifier output. The narrative is withheld because "
                "the top attributed behavior has no supporting evidence. "
                "Feature attribution is not a cause. A person must review any next step. "
                "No outreach was executed."
            )
        else:
            names = ", ".join(str(item["feature"]) for item in _rows(explanation["features"]))
            evidence = ", ".join(str(item) for item in _items(explanation["evidence_ids"])[:5])
            text = (
                f"Model {explanation['model_version']} probability {probability} "
                f"is a calibrated classifier output. Rank {explanation['rank']} of "
                f"{explanation['eligible']} in {explanation['territory_id']} on {explanation['as_of']}. "
                f"Associated features, not causes: {names}. Evidence: {evidence}. "
                f"{_action(explanation)} A person must review this suggestion. "
                "No outreach was executed."
            )
        if probability not in text:
            raise RuntimeError("draft dropped the model probability")
        return {**state, "text": text}

    builder = StateGraph(AgentState)
    builder.add_node("load", load)
    builder.add_node("draft", draft)
    builder.set_entry_point("load")
    builder.add_edge("load", "draft")
    builder.add_edge("draft", END)
    return builder.compile()


def _items(value: object) -> list[object]:
    if isinstance(value, list):
        return list(value)
    return []


def _rows(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _number(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value))


def _action(explanation: dict[str, object]) -> str:
    features = {str(item["feature"]): _number(item["value"]) for item in _rows(explanation["features"])}
    probability = _number(explanation["propensity_probability"])
    if probability >= 0.5 and features.get("decision_maker_contacts_30d", 0.0) > 0:
        return "Suggested action: a person may schedule a discovery conversation."
    if features.get("pricing_page_visits_14d", 0.0) > 0:
        return "Suggested action: a person may review the pricing-page activity."
    return "Suggested action: no automated outreach."
