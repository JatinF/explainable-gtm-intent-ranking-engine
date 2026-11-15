# Architecture

The study builds synthetic accounts, contacts, engagement, intent, opportunities, and notes. Every model feature is computed at an `as_of` date from rows on or before that date. The label is a qualifying meeting in the next 30 days, and that label is not a feature.

Logistic regression is the probability baseline. LightGBM is the second classifier. Both probabilities are calibrated on the validation split. LambdaMART ranks accounts inside a territory-week. Popularity and recency are the ranking baselines. The validation split chooses which simple baseline the test comparison uses.

SHAP values describe the tree score. They are not causal. The explanation graph is LangGraph with two deterministic steps, load and draft. It repeats the model probability and evidence identifiers. It does not call a language model.

FastAPI serves the same objects the tests call. The MCP server exposes the read-only tools and does not expose training or rollback.

Postgres, a hosted model, a pretrained transformer, a CRM, and Kubernetes were not run.
