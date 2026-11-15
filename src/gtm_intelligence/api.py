"""HTTP API. Training is an admin action. Read routes are tenant scoped."""

from __future__ import annotations

import hmac
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel
from starlette.responses import Response

from gtm_intelligence.agent import explain_account
from gtm_intelligence.engine import Engine
from gtm_intelligence.gates import report as gate_report

REQUESTS = Counter("gtm_requests_total", "API requests", ["path"])
LATENCY = Histogram("gtm_request_seconds", "API latency", ["path"])

_USERS = {
    "lab-analyst": ("SYN-USER-ANALYST", "SYN-TENANT-NORTHSTAR", "analyst"),
    "lab-admin": ("SYN-USER-ADMIN", "SYN-TENANT-NORTHSTAR", "admin"),
    "lab-other": ("SYN-USER-OTHER", "SYN-TENANT-SOUTHBEND", "analyst"),
}


class AskBody(BaseModel):
    as_of: str
    question: str


class TrainBody(BaseModel):
    confirm: bool = False


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="Synthetic GTM ranking", version="0.1.0")
    app.state.engine = engine

    @app.get("/api/v1/health")
    def health() -> dict[str, str]:
        return gate_report()

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/api/v1/models/metrics")
    def model_metrics(authorization: str | None = Header(default=None)) -> dict[str, object]:
        _principal(authorization)
        REQUESTS.labels("/api/v1/models/metrics").inc()
        return {"model_version": engine.version(), "report": engine.models.report}

    @app.get("/api/v1/models/drift")
    def drift(authorization: str | None = Header(default=None)) -> dict[str, object]:
        _principal(authorization)
        return engine.drift()

    @app.post("/api/v1/models/train")
    def train(
        body: TrainBody,
        authorization: str | None = Header(default=None),
    ) -> dict[str, str]:
        actor = _principal(authorization, admin=True)
        if not body.confirm:
            raise HTTPException(status_code=400, detail="confirm true to retrain")
        from gtm_intelligence.modeling import train_models

        engine.models = train_models(engine.snapshots)
        engine._prepare_attribution()
        engine.audit.append({"action": "train", "actor": actor[0]})
        return {"model_version": engine.version()}

    @app.post("/api/v1/models/rollback")
    def rollback(authorization: str | None = Header(default=None)) -> dict[str, str]:
        actor = _principal(authorization, admin=True)
        served = engine.rollback(actor[0])
        return {"served_classifier": served, "model_version": engine.version()}

    @app.get("/api/v1/accounts/{account_id}/predict")
    def predict(
        account_id: str,
        as_of: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, object]:
        tenant = _principal(authorization)[1]
        return _call(engine.predict, account_id, as_of, tenant)

    @app.get("/api/v1/accounts/rank")
    def rank(
        territory_id: str,
        as_of: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, object]:
        tenant = _principal(authorization)[1]
        return {"accounts": engine.rank(territory_id, as_of, tenant)}

    @app.get("/api/v1/accounts/{account_id}/explain")
    def explain(
        account_id: str,
        as_of: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, object]:
        tenant = _principal(authorization)[1]
        return _call(engine.explain, account_id, as_of, tenant)

    @app.post("/api/v1/accounts/{account_id}/ask")
    def ask(
        account_id: str,
        body: AskBody,
        authorization: str | None = Header(default=None),
    ) -> dict[str, object]:
        tenant = _principal(authorization)[1]
        if not body.question.strip():
            raise HTTPException(status_code=400, detail="question is empty")
        return _call(
            lambda account, as_of, tenant_id: explain_account(
                engine, account, as_of, tenant_id, body.question
            ),
            account_id,
            body.as_of,
            tenant,
        )

    return app


def _principal(header: str | None, admin: bool = False) -> tuple[str, str, str]:
    if header is None or not header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    offered = header.removeprefix("Bearer ").strip()
    for token, record in _USERS.items():
        if len(offered) == len(token) and hmac.compare_digest(offered, token):
            if admin and record[2] != "admin":
                raise HTTPException(status_code=403, detail="admin role required")
            return record
    raise HTTPException(status_code=401, detail="unknown token")


def _call(func: Any, account_id: str, as_of: str, tenant: str) -> dict[str, object]:
    try:
        with LATENCY.labels(func.__name__).time():
            result: dict[str, object] = func(account_id, as_of, tenant)
        REQUESTS.labels(func.__name__).inc()
        return result
    except KeyError:
        raise HTTPException(status_code=404, detail="account not found") from None
