# Explainable GTM intent ranking

Independent synthetic study of account propensity, learning to rank, and cited explanations. It is not affiliated with 6sense and it is not a customer system. Notice `SYNTHETIC_GTM_NOT_A_VENDOR_SYSTEM`. Deployment decision: **NO-GO**.

A language-model client is not called. A rank score is not a probability. The promotion rule was frozen before the scores below.

![Synthetic path](docs/diagrams/architecture.svg)

![GTM intent ranking: synthetic accounts and notes, point-in-time features, LightGBM propensity, LambdaMART ranker and note retrieval feeding a cited explanation.](docs/diagrams/sketch-architecture.svg)

## What the measurement decided

Dataset `gtm-v1-seed-17`, profile `full`: 5,000 accounts, 25,000 contacts, 500,000 events, 100,000 intent rows, 15,000 opportunities, 10,000 notes, and 113,850 northstar snapshots. Southbend accounts stay out of the model matrix.

The served classifier is `lightgbm`. Test average precision is 0.41873043571694873 against logistic 0.3768778239792795. The Brier score is worse for LightGBM, 0.1962129636003244 against 0.18634313985245887, and it still sits inside the frozen tolerance of 0.01. ROC AUC is 0.5155426543954629 against 0.5756539274592065, and ECE is 0.15318577140086775 against 0.09078467283206568. The block-bootstrap average-precision intervals overlap: LightGBM 0.3864684919022561 to 0.45349602810431877, logistic 0.346616213324567 to 0.41283621540912213. The rule uses the point estimates.

The served ranker is `lambdamart`. Validation chose the recency baseline. Test NDCG@10 is 0.6850249556470015 for LambdaMART, 0.29187735141370985 for recency, and 0.26307704031387064 for popularity. The same latent factor drives the synthetic meetings and the behavior features, so this lift is not an external-world result.

Global retrieval over 10,000 notes does not find the account note. Recall@5 is 0.00404040404040404 for BM25, the hashed embedding, and the hybrid. A pretrained sentence transformer was not-run.

Single-row LightGBM `predict_proba` p95 is 0.002590800024336204 seconds over 200 calls. Inference cost is none. Tokens are 0. Price is none.

Hardware from the CIM query in that run: 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz, 4 cores, 8 logical processors, Python 3.12.10, Windows. Free physical memory was 7636204 KB of 32916868 KB. Wall time for the study was 153.0597192000132 seconds.

The full tables are in [docs/evaluation_report.md](docs/evaluation_report.md) and [benchmarks/latest.json](benchmarks/latest.json). The static report is [docs/dashboard.html](docs/dashboard.html).

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_benchmark.py --profile full --write-docs
.\.venv\Scripts\python.exe -m gtm_intelligence gates
```

`gates` prints the not-run table and does not open a socket. Pytest uses the tiny profile. The `ci` benchmark profile is smaller than the table above and is not a substitute for it.

Local pytest: 14 passed. Ruff was clean. Mypy was clean on 17 source files.

GitHub Actions on `546c8a7ad9045500c29bdbb06b3955d2f11b4e5e`: ci run 43659567924 (test check 132645619015, docker-build check 132645618777), ml-evaluation run 43659567925 (evaluate check 132645618752), and security run 43659567964 (scan check 132645619085). Each annotation list was empty. A local Docker build was not run. The image proof is the docker-build check. The ml-evaluation job wrote a CI-profile file under the runner temp directory and left `benchmarks/latest.json` unchanged.

## Layout

| Path | Role |
| --- | --- |
| `src/gtm_intelligence` | Generator, features, models, API, MCP |
| `configs` | Frozen margins and the data calendar |
| `benchmarks/latest.json` | The measurement above |
| `docs` | Architecture, model card, evaluation, demo |

## Limitations

Deployment decision: **NO-GO**.

Postgres, a CRM, Kubernetes, a hosted language model, and a pretrained transformer were not run. MLflow 3.18 wrote a local file store only after `MLFLOW_ALLOW_FILE_STORE=true`. Logistic regression emits `Unknown solver options: iprint` on this SciPy build. The estimator was not changed. Details are in [docs/model-card.md](docs/model-card.md) and [docs/demo.md](docs/demo.md).

This repository was written in a Grok Build session. See [docs/ai-sdlc.md](docs/ai-sdlc.md).

### To reach GO

Each item is a gate this repository has not passed yet. Tick it only with a recorded run.

- [ ] Run against Postgres and a CRM instead of synthetic files.
- [ ] Deploy on Kubernetes.
- [ ] Run a pretrained sentence transformer and raise note Recall@5 above 0.004.
- [ ] Generate explanations with a hosted language model and check every citation.

## License

MIT. Copyright 2026 Jatinder Singh.
