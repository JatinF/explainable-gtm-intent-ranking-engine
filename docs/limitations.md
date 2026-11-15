# Limitations

- The accounts are synthetic. Meetings and behavior share a latent factor, so ranker lift is not evidence about a real buyer population.
- LightGBM won the frozen rule on average precision and the Brier tolerance. Its ROC AUC and ECE were worse than logistic regression, and the average-precision intervals overlap.
- Retrieval over the whole note corpus has Recall@5 0.00404040404040404. The notes share a template. Hashed embeddings did not improve that. A sentence transformer was not-run.
- `meetings_before` drifts by 2.0087484698679794 training standard deviations into the test split because later snapshots have a longer history. No hosted drift monitor ran.
- SHAP attributions from `shap.TreeExplainer` are not causes.
- The explanation graph does not call a language model. It repeats computed fields.
- Fixture bearer tokens authorize nothing outside this process. `SYN-ACC-0100` is hidden from the Northstar analyst.
- Postgres, Kubernetes, and a CRM were not run.
- A local Docker build was not run. Image proof is GitHub Actions docker-build check 132645618777 in ci run 43659567924 on `546c8a7ad9045500c29bdbb06b3955d2f11b4e5e`. That annotation list was empty.
- MLflow file-store logging required `MLFLOW_ALLOW_FILE_STORE=true` on MLflow 3.18.
- scikit-learn 1.5.2 prints `Unknown solver options: iprint` with the installed SciPy. The logistic estimator was not edited.
