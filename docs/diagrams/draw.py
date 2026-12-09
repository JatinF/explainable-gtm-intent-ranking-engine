"""Architecture diagram definitions.

Writes docs/diagrams/sketch-*.svg. Edit the specs here, never the SVGs.
Output is deterministic (seeded jitter).
"""

from pathlib import Path

from sketch import write_all

OUT = Path(__file__).resolve().parent

DIAGRAMS = {
    "sketch-architecture": {
        "title": "GTM intent ranking: propensity, ranking and cited explanations",
        "subtitle": "SYNTHETIC_GTM_NOT_A_VENDOR_SYSTEM. Dataset gtm-v1-seed-17. No language "
        "model is called. A rank score is not a probability.",
        "rows": [
            {
                "label": "Synthetic data",
                "color": "gray",
                "boxes": [
                    ("acc", "Accounts + activity", "5,000 accounts · 500,000 events\n"
                     "100,000 intent rows", "white"),
                    ("notes", "Account notes", "10,000 notes", "white"),
                ],
            },
            {
                "label": "Features",
                "color": "blue",
                "boxes": [
                    ("feat", "Point-in-time features", "no future leakage", "blue"),
                ],
            },
            {
                "label": "Served models and retrieval",
                "color": "green",
                "boxes": [
                    ("prop", "Calibrated propensity", "LightGBM · AP 0.419\nvs logistic 0.377",
                     "green"),
                    ("rank", "Territory ranker", "LambdaMART · NDCG@10 0.685\nvs recency "
                     "0.292", "green"),
                    ("ret", "Retrieval", "BM25 · hashed embedding · hybrid", "blue"),
                ],
            },
            {
                "label": None,
                "boxes": [
                    ("exp", "Cited explanation", "scores + note citations", "orange"),
                ],
            },
        ],
        "edges": [
            ("acc", "feat", None),
            ("notes", "ret", None),
            ("feat", "prop", None),
            ("feat", "rank", None),
            ("prop", "exp", None),
            ("rank", "exp", None),
            ("ret", "exp", "Recall@5 0.004", {"dash": True}),
        ],
        "notes": [
            "Retrieval over all 10,000 notes rarely finds the account note. Deployment "
            "decision NO-GO.",
        ],
    },
}

if __name__ == "__main__":
    write_all(DIAGRAMS, OUT)
