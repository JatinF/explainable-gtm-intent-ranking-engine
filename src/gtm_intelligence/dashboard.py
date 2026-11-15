"""Static report. This is not a product analytics workspace."""

from __future__ import annotations


def render(summary: dict[str, object]) -> str:
    classifier = summary["classifier"]
    ranking = summary["ranking_test"]
    retrieval = summary["retrieval"]
    assert isinstance(classifier, dict)
    assert isinstance(ranking, dict)
    assert isinstance(retrieval, dict)
    logistic = classifier["logistic"]
    boosted = classifier["lightgbm"]
    assert isinstance(logistic, dict)
    assert isinstance(boosted, dict)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Synthetic GTM ranking</title>
<style>
body {{ margin: 0; font-family: "Segoe UI", sans-serif; background: #f4f7fb; color: #102033; }}
header {{ background: #101820; color: white; padding: 24px 32px; }}
header p {{ color: #d7e2ea; }}
main {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; padding: 24px; }}
article {{ background: white; border: 1px solid #e1e8ef; box-shadow: 0 1px 2px #d9e3ec; padding: 16px; }}
.span {{ grid-column: 1 / -1; }}
h1 {{ margin: 0 0 8px; font-size: 22px; }}
h2 {{ margin: 0 0 8px; color: #0f5c6b; font-size: 16px; }}
</style>
</head>
<body>
<header>
<h1>Synthetic account ranking</h1>
<p>{summary["notice"]} · deployment {summary["deployment"]}</p>
</header>
<main>
<article><h2>Served models</h2>
<p>Classifier {summary["served_classifier"]}</p>
<p>Ranker {summary["served_ranker"]}</p>
<p>Dataset {summary["dataset_id"]} · profile {summary["profile"]}</p></article>
<article><h2>Holdout average precision</h2>
<p>Logistic {logistic["average_precision"]}</p>
<p>LightGBM {boosted["average_precision"]}</p></article>
<article><h2>Holdout NDCG@10</h2>
<p>Popularity {_ndcg(ranking, "popularity")}</p>
<p>Recency {_ndcg(ranking, "recency")}</p>
<p>LambdaMART {_ndcg(ranking, "lambdamart")}</p></article>
<article><h2>Retrieval Recall@5</h2>
<p>BM25 {_recall(retrieval, "bm25")}</p>
<p>Hashed embedding {_recall(retrieval, "hashed_embedding")}</p>
<p>Hybrid {_recall(retrieval, "hybrid")}</p>
<p>Pretrained transformer {retrieval["pretrained_transformer"]}</p></article>
<article class="span"><h2>Not run</h2>
<p>Hosted language model not-run. Postgres not-run. Kubernetes not-run. CRM not-run. Price none. Tokens 0.</p>
</article>
</main>
</body>
</html>
"""


def _ndcg(ranking: dict[str, object], name: str) -> object:
    block = ranking[name]
    assert isinstance(block, dict)
    return block["ndcg_at_10"]


def _recall(retrieval: dict[str, object], name: str) -> object:
    block = retrieval[name]
    assert isinstance(block, dict)
    return block["recall_at_5"]
