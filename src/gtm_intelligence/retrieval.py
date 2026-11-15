"""BM25, hashed token embeddings, and a hybrid of the two. No hosted embedding API."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DIMENSIONS = 128
EMBEDDING_NAME = "hashed-token-v1"
PRETRAINED_TRANSFORMER = "not-run"


def tokenize(text: str) -> list[str]:
    cleaned = "".join(character.lower() if character.isalnum() else " " for character in text)
    return [token for token in cleaned.split() if token]


def stable_hash(token: str) -> int:
    value = 2166136261
    for character in token:
        value ^= ord(character)
        value = (value * 16777619) & 0xFFFFFFFF
    return value


def embed(text: str, dimensions: int = DIMENSIONS) -> np.ndarray:
    vector = np.zeros(dimensions, dtype=np.float64)
    for token in tokenize(text):
        vector[stable_hash(token) % dimensions] += 1.0
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return vector


@dataclass
class BM25:
    k1: float = 1.2
    b: float = 0.75

    def __post_init__(self) -> None:
        self._docs: list[list[str]] = []
        self._df: dict[str, int] = {}
        self._avgdl = 0.0

    def fit(self, texts: list[str]) -> None:
        self._docs = [tokenize(text) for text in texts]
        self._df = {}
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._lengths = np.zeros(len(self._docs), dtype=np.float64)
        total = 0
        for index, tokens in enumerate(self._docs):
            total += len(tokens)
            self._lengths[index] = float(len(tokens))
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for token, frequency in counts.items():
                self._df[token] = self._df.get(token, 0) + 1
                self._postings.setdefault(token, []).append((index, frequency))
        self._avgdl = total / max(len(self._docs), 1)

    def scores(self, query: str) -> np.ndarray:
        tokens = tokenize(query)
        found = np.zeros(len(self._docs), dtype=np.float64)
        count = len(self._docs)
        average = max(self._avgdl, 1e-9)
        for token in tokens:
            postings = self._postings.get(token, [])
            document_frequency = self._df.get(token, 0)
            if document_frequency == 0:
                continue
            idf = math.log(1 + (count - document_frequency + 0.5) / (document_frequency + 0.5))
            for index, frequency in postings:
                length = self._lengths[index]
                denom = frequency + self.k1 * (1 - self.b + self.b * length / average)
                found[index] += idf * frequency * (self.k1 + 1) / denom
        return found


def cosine(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix @ query, dtype=np.float64)


def _unit_scale(values: np.ndarray) -> np.ndarray:
    low = float(values.min()) if values.size else 0.0
    high = float(values.max()) if values.size else 0.0
    if high - low < 1e-12:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def hybrid(lexical: np.ndarray, semantic: np.ndarray) -> np.ndarray:
    return 0.5 * _unit_scale(lexical) + 0.5 * _unit_scale(semantic)


def ranked_ids(scores: np.ndarray, document_ids: list[str], k: int) -> list[str]:
    order = np.argsort(-scores, kind="mergesort")[:k]
    return [document_ids[int(index)] for index in order]


def recall_mrr(ranked: list[str], relevant: set[str], k: int) -> tuple[float, float]:
    if not relevant:
        return 0.0, 0.0
    hit = [document_id for document_id in ranked[:k] if document_id in relevant]
    recall = len(hit) / len(relevant)
    reciprocal = 0.0
    for position, document_id in enumerate(ranked, start=1):
        if document_id in relevant:
            reciprocal = 1.0 / position
            break
    return recall, reciprocal
