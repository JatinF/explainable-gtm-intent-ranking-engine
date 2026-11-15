"""In-memory study: snapshots, models, retrieval, and tenant checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from gtm_intelligence.constants import (
    DATASET_ID,
    FEATURE_COLUMNS,
    NOTICE,
    Profile,
    day_number,
)
from gtm_intelligence.decision import RETRIEVAL_K
from gtm_intelligence.explain import supported_features, top_features, tree_contributions
from gtm_intelligence.features import build_snapshots, matrix
from gtm_intelligence.modeling import TrainedModels, train_models
from gtm_intelligence.retrieval import (
    BM25,
    EMBEDDING_NAME,
    PRETRAINED_TRANSFORMER,
    cosine,
    embed,
    hybrid,
    ranked_ids,
    recall_mrr,
)
from gtm_intelligence.synthetic import Bundle, generate


@dataclass
class Engine:
    bundle: Bundle
    snapshots: pl.DataFrame
    models: TrainedModels
    audit: list[dict[str, object]] = field(default_factory=list)
    attribution_method: str = "uncomputed"
    _contributions: np.ndarray | None = None
    _contribution_index: dict[tuple[str, str], int] = field(default_factory=dict)

    @classmethod
    def build(cls, profile: Profile) -> Engine:
        bundle = generate(profile)
        snapshots = build_snapshots(bundle)
        models = train_models(snapshots)
        engine = cls(bundle=bundle, snapshots=snapshots, models=models)
        engine._prepare_attribution()
        engine.audit.append({"action": "train", "served_classifier": models.served_classifier})
        return engine

    def _prepare_attribution(self) -> None:
        test = self.snapshots.filter(pl.col("split") == "test").sort(["account_id", "as_of"])
        if test.height == 0:
            return
        step = max(1, test.height // 200)
        sample = test[::step].head(200)
        values, method = tree_contributions(self.models.boosted_tree, matrix(sample))
        self._contributions = values
        self._contribution_index = {
            (str(row["account_id"]), str(row["as_of"])): position
            for position, row in enumerate(sample.iter_rows(named=True))
        }
        self.attribution_method = method

    def rollback(self, actor: str) -> str:
        current = self.models.served_classifier
        self.models.served_classifier = "logistic" if current == "lightgbm" else "lightgbm"
        self.audit.append(
            {
                "action": "rollback",
                "actor": actor,
                "from": current,
                "to": self.models.served_classifier,
            }
        )
        return self.models.served_classifier

    def version(self) -> str:
        return f"{DATASET_ID}-{self.models.served_classifier}-{self.models.served_ranker}"

    def _account(self, account_id: str) -> dict[str, Any]:
        found = self.bundle.accounts.filter(pl.col("account_id") == account_id)
        if found.height != 1:
            raise KeyError(account_id)
        return found.row(0, named=True)

    def _require_tenant(self, account_id: str, tenant_id: str) -> dict[str, Any]:
        account = self._account(account_id)
        if account["tenant_id"] != tenant_id:
            raise KeyError(account_id)
        return account

    def _snapshot_row(self, account_id: str, as_of: str, tenant_id: str) -> dict[str, Any]:
        self._require_tenant(account_id, tenant_id)
        found = self.snapshots.filter(
            (pl.col("account_id") == account_id) & (pl.col("as_of") == as_of)
        )
        if found.height != 1:
            raise KeyError(account_id)
        return found.row(0, named=True)

    def predict(self, account_id: str, as_of: str, tenant_id: str) -> dict[str, object]:
        row = self._snapshot_row(account_id, as_of, tenant_id)
        features = matrix(self.snapshots.filter(
            (pl.col("account_id") == account_id) & (pl.col("as_of") == as_of)
        ))
        probability = self._probability(features)[0]
        rank_score = self._rank_scores(features)[0]
        territory = self.rank(str(row["territory_id"]), as_of, tenant_id)
        position = next(item["rank"] for item in territory if item["account_id"] == account_id)
        return {
            "account_id": account_id,
            "tenant_id": tenant_id,
            "as_of": as_of,
            "model_version": self.version(),
            "propensity_probability": probability,
            "probability_note": "calibrated classifier probability",
            "rank_score": rank_score,
            "rank_score_note": "ordering score, not a probability",
            "rank": position,
            "eligible": len(territory),
            "territory_id": row["territory_id"],
            "notice": NOTICE,
        }

    def rank(self, territory_id: str, as_of: str, tenant_id: str) -> list[dict[str, object]]:
        frame = self.snapshots.filter(
            (pl.col("territory_id") == territory_id)
            & (pl.col("as_of") == as_of)
            & (pl.col("tenant_id") == tenant_id)
        ).sort("account_id")
        if frame.height == 0:
            return []
        features = matrix(frame)
        scores = self._rank_scores(features)
        order = np.argsort(-scores, kind="mergesort")
        ranked: list[dict[str, object]] = []
        identifiers = frame.get_column("account_id").to_list()
        for place, index in enumerate(order, start=1):
            ranked.append(
                {
                    "rank": place,
                    "account_id": identifiers[int(index)],
                    "rank_score": float(scores[int(index)]),
                    "rank_score_note": "ordering score, not a probability",
                    "model_version": self.version(),
                }
            )
        return ranked

    def evidence(self, account_id: str, as_of: str, tenant_id: str) -> list[dict[str, object]]:
        account = self._require_tenant(account_id, tenant_id)
        as_of_day = day_number(_parse_date(as_of))
        index = int(account["account_index"])
        rows: list[dict[str, object]] = []
        documents = self.bundle.documents.filter(
            (pl.col("account_index") == index) & (pl.col("day") <= as_of_day)
        )
        for item in documents.iter_rows(named=True):
            rows.append(
                {
                    "evidence_id": item["document_id"],
                    "kind": "document",
                    "timestamp": item["timestamp"],
                    "text": item["text"],
                }
            )
        events = self.bundle.events.filter(
            (pl.col("account_index") == index) & (pl.col("day") <= as_of_day) & (pl.col("kind") == 2)
        )
        for item in events.head(5).iter_rows(named=True):
            rows.append(
                {
                    "evidence_id": item["event_id"],
                    "kind": "pricing_page",
                    "timestamp": item["timestamp"],
                    "text": "pricing page view",
                }
            )
        intent = self.bundle.intent.filter(
            (pl.col("account_index") == index)
            & (pl.col("day") <= as_of_day)
            & (pl.col("day") > as_of_day - 30)
        )
        for item in intent.head(5).iter_rows(named=True):
            rows.append(
                {
                    "evidence_id": item["intent_id"],
                    "kind": "intent",
                    "timestamp": item["timestamp"],
                    "text": f"{item['topic']} intensity {item['intensity']}",
                }
            )
        return rows

    def explain(self, account_id: str, as_of: str, tenant_id: str) -> dict[str, object]:
        row = self._snapshot_row(account_id, as_of, tenant_id)
        features = matrix(
            self.snapshots.filter((pl.col("account_id") == account_id) & (pl.col("as_of") == as_of))
        )[0]
        contributions = self._contribution_row(account_id, as_of, features)
        evidence = self.evidence(account_id, as_of, tenant_id)
        evidence_ids = [str(item["evidence_id"]) for item in evidence]
        attributed = top_features(contributions, features)
        kept, abstain = supported_features(attributed, evidence_ids)
        prediction = self.predict(account_id, as_of, tenant_id)
        return {
            **prediction,
            "attribution_method": self.attribution_method,
            "attribution_note": "Feature attribution is not causal proof.",
            "features": kept,
            "evidence_ids": evidence_ids if not abstain else [],
            "abstained": abstain,
            "label_in_features": "label" in FEATURE_COLUMNS,
            "employee_count": row["employee_count"],
        }

    def drift(self) -> dict[str, object]:
        train = self.snapshots.filter(pl.col("split") == "train")
        test = self.snapshots.filter(pl.col("split") == "test")
        train_x = matrix(train)
        test_x = matrix(test)
        scale = np.std(train_x, axis=0) + 1e-6
        delta = np.abs(test_x.mean(axis=0) - train_x.mean(axis=0)) / scale
        index = int(np.argmax(delta))
        return {
            "method": "mean shift divided by training standard deviation",
            "feature": FEATURE_COLUMNS[index],
            "value": float(delta[index]),
            "hosted_monitor": "not-run",
        }

    def evaluate_retrieval(self, limit_accounts: int | None = None) -> dict[str, object]:
        as_of_day = day_number(_parse_date("2026-09-02"))
        documents = self.bundle.documents.filter(pl.col("day") <= as_of_day).sort("document_id")
        accounts = self.bundle.accounts.filter(pl.col("tenant_id") == "SYN-TENANT-NORTHSTAR").sort(
            "account_id"
        )
        if limit_accounts is not None:
            step = max(1, accounts.height // limit_accounts)
            accounts = accounts[::step].head(limit_accounts)
        texts = documents.get_column("text").to_list()
        identifiers = documents.get_column("document_id").to_list()
        lexical = BM25()
        lexical.fit(texts)
        embedded = np.vstack([embed(text) for text in texts])
        totals = {
            "bm25": [0.0, 0.0],
            "embedding": [0.0, 0.0],
            "hybrid": [0.0, 0.0],
        }
        queries = 0
        for account in accounts.iter_rows(named=True):
            owned = documents.filter(pl.col("account_index") == account["account_index"])
            for kind, query_name in (("L", "lexical"), ("P", "paraphrase")):
                match = owned.filter(pl.col("document_id").str.ends_with(kind))
                if match.height != 1:
                    continue
                query = str(match.row(0, named=True)["query"])
                relevant = {str(match.row(0, named=True)["document_id"])}
                bm25_scores = lexical.scores(query)
                embed_scores = cosine(embed(query), embedded)
                mixed = hybrid(bm25_scores, embed_scores)
                for name, scores in (
                    ("bm25", bm25_scores),
                    ("embedding", embed_scores),
                    ("hybrid", mixed),
                ):
                    recall, reciprocal = recall_mrr(
                        ranked_ids(scores, identifiers, RETRIEVAL_K), relevant, RETRIEVAL_K
                    )
                    totals[name][0] += recall
                    totals[name][1] += reciprocal
                queries += 1
        if queries == 0:
            raise RuntimeError("retrieval evaluation had no queries")
        return {
            "queries": queries,
            "k": RETRIEVAL_K,
            "embedding": EMBEDDING_NAME,
            "pretrained_transformer": PRETRAINED_TRANSFORMER,
            "bm25": _mean_pair(totals["bm25"], queries),
            "hashed_embedding": _mean_pair(totals["embedding"], queries),
            "hybrid": _mean_pair(totals["hybrid"], queries),
        }

    def _probability(self, features: np.ndarray) -> np.ndarray:
        if self.models.served_classifier == "lightgbm":
            return np.asarray(self.models.boosted.predict_proba(features)[:, 1], dtype=np.float64)
        scaled = self.models.scaler.transform(features)
        return np.asarray(self.models.logistic.predict_proba(scaled)[:, 1], dtype=np.float64)

    def _rank_scores(self, features: np.ndarray) -> np.ndarray:
        if self.models.served_ranker == "lambdamart":
            predicted = self.models.ranker.predict(features)
            return np.asarray(predicted, dtype=np.float64)
        column = (
            "website_visits_30d" if self.models.baseline_name == "popularity" else "last_activity_days_ago"
        )
        position = FEATURE_COLUMNS.index(column)
        values = features[:, position]
        if column == "last_activity_days_ago":
            return -values
        return values

    def _contribution_row(self, account_id: str, as_of: str, features: np.ndarray) -> np.ndarray:
        key = (account_id, as_of)
        if self._contributions is not None and key in self._contribution_index:
            return np.asarray(self._contributions[self._contribution_index[key]], dtype=np.float64)
        values, method = tree_contributions(self.models.boosted_tree, features.reshape(1, -1))
        self.attribution_method = method
        return np.asarray(values[0], dtype=np.float64)


def _mean_pair(total: list[float], queries: int) -> dict[str, float]:
    return {"recall_at_5": total[0] / queries, "mrr": total[1] / queries}


def _parse_date(value: str) -> Any:
    from datetime import date

    return date.fromisoformat(value)
