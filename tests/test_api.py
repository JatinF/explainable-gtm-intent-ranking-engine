from fastapi.testclient import TestClient

from gtm_intelligence.api import create_app
from gtm_intelligence.engine import Engine


def test_health_stays_not_run(engine: Engine) -> None:
    client = TestClient(create_app(engine))
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["deployment"] == "NO-GO"
    assert body["hosted_llm"] == "not-run"
    assert body["pretrained_transformer"] == "not-run"


def test_analyst_cannot_train_and_other_tenant_is_hidden(engine: Engine) -> None:
    client = TestClient(create_app(engine))
    denied = client.post(
        "/api/v1/models/train",
        headers={"Authorization": "Bearer lab-analyst"},
        json={"confirm": True},
    )
    assert denied.status_code == 403
    missing = client.get(
        "/api/v1/accounts/SYN-ACC-0100/predict",
        params={"as_of": "2026-09-02"},
        headers={"Authorization": "Bearer lab-analyst"},
    )
    assert missing.status_code == 404


def test_prediction_keeps_probability_and_rank_apart(engine: Engine) -> None:
    client = TestClient(create_app(engine))
    headers = {"Authorization": "Bearer lab-analyst"}
    response = client.get(
        "/api/v1/accounts/SYN-ACC-0001/predict",
        params={"as_of": "2026-09-02"},
        headers=headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["probability_note"] == "calibrated classifier probability"
    assert body["rank_score_note"] == "ordering score, not a probability"
    assert 0.0 <= body["propensity_probability"] <= 1.0
    explained = client.get(
        "/api/v1/accounts/SYN-ACC-0001/explain",
        params={"as_of": "2026-09-02"},
        headers=headers,
    )
    assert explained.status_code == 200
    assert explained.json()["attribution_note"].startswith("Feature attribution")
    asked = client.post(
        "/api/v1/accounts/SYN-ACC-0001/ask",
        headers=headers,
        json={"as_of": "2026-09-02", "question": "Why this account?"},
    )
    assert asked.status_code == 200
    text = asked.json()["text"]
    assert "not a cause" in text or "not causes" in text
    assert "No outreach was executed" in text
    assert f"{body['propensity_probability']:.6f}" in text


def test_admin_rollback_changes_the_served_name(engine: Engine) -> None:
    client = TestClient(create_app(engine))
    original = engine.models.served_classifier
    try:
        response = client.post(
            "/api/v1/models/rollback",
            headers={"Authorization": "Bearer lab-admin"},
        )
        assert response.status_code == 200
        assert response.json()["served_classifier"] != original
    finally:
        engine.models.served_classifier = original
