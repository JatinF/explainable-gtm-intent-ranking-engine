# Model card

## What the models estimate

The classifier estimates the probability of a qualifying meeting in the next 30 days. The ranker produces an ordering score for accounts in one territory on one `as_of` date. Those two numbers are different fields. A rank score is not a probability.

## Training

Chronological splits: before 2026-07-01, then through 2026-08-04, then the remaining snapshots through 2026-09-02. Logistic regression uses a scaler fit on the training split. Calibration uses the validation split only. The boosted tree and the ranker fit on the training split. Hyperparameters are in `configs/training.yaml` and `decision.py`. Class weight is unset. The solver warning `Unknown solver options: iprint` comes from scikit-learn 1.5.2 on the installed SciPy and was not patched.

## Promotion

LightGBM is served only when test average precision beats logistic regression by 0.02, Brier score is not worse by more than 0.01, and single-row p95 latency is at most 1 second. LambdaMART is served only when test NDCG@10 beats the validation-chosen baseline by 0.02. The measured choice is in `docs/evaluation_report.md`.

## Limits

The population is synthetic. SHAP is attribution, not a cause. A hashed token embedding is not a sentence transformer. No production monitor is attached.
