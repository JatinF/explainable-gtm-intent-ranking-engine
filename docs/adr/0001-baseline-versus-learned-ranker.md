# ADR 0001: When learned ranking replaces a simple baseline

## Status

Accepted before the measured run. The numeric result is filled from `benchmarks/latest.json`.

## Decision

Keep popularity or recency unless LambdaMART's test NDCG@10 exceeds the validation-chosen baseline by 0.02. Keep logistic regression unless LightGBM's test average precision exceeds it by 0.02, Brier score is not worse by more than 0.01, and single-row p95 latency is at most 1 second.

A ranking score is not reported as a probability.

## Result

<!-- result:start -->

Validation selected `recency`.
Served ranker `lambdamart`.
Served classifier `lightgbm`.
Test NDCG@10 popularity 0.2630770403, recency 0.2918773514, LambdaMART 0.6850249556.

<!-- result:end -->
