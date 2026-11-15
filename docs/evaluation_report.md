# Evaluation report

Dataset `gtm-v1-seed-17`, profile `full`.
The promotion rule was frozen before this run.

| Metric | Logistic baseline | LightGBM |
| --- | --- | --- |
| Average precision | 0.3768778240 | 0.4187304357 |
| ROC AUC | 0.5756539275 | 0.5155426544 |
| Brier score | 0.1863431399 | 0.1962129636 |
| ECE | 0.0907846728 | 0.1531857714 |

| Ranking | Popularity | Recency | LambdaMART |
| --- | --- | --- | --- |
| NDCG@10 | 0.2630770403 | 0.2918773514 | 0.6850249556 |
| Precision@10 | 0.2760000000 | 0.2870000000 | 0.6780000000 |

| Retrieval | BM25 | Hashed embedding | Hybrid |
| --- | --- | --- | --- |
| Recall@5 | 0.0040404040 | 0.0040404040 | 0.0040404040 |
| MRR | 0.0018451178 | 0.0018451178 | 0.0018451178 |

Prediction p95 `0.0025908000` seconds on single-row `predict_proba`, 200 calls.
Model inference cost: none. No hosted model was called. Tokens 0.
Served classifier `lightgbm`. Served ranker `lambdamart`.
A pretrained sentence transformer was not-run. Embeddings are hashed tokens.
