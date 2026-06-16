# 02 · Classical Machine Learning

A regression pipeline that predicts a game's eventual review footprint, `log1p(num_reviews_total)`, from **pre-launch metadata plus the top-20 community tags** (98 features after encoding).

## Models & evaluation

Three regressors are grid-searched over their key hyperparameters and scored on **10 seeded train/validation splits** (repeated holdout), using RMSE on the log target:

| Model | Validation RMSE | Notes |
|---|---|---|
| ElasticNet | 1.4517 | Linear baseline (L1/L2 grid). |
| RandomForest | 1.2998 | Depth / split / estimator grid. |
| **HistGradientBoosting** | **1.2673** | Best; learning-rate / depth / iteration grid. |

Permutation importance consistently highlights the **Indie** genre, the **Story Rich** and **Singleplayer** tags, **Casual**, and a few platform/feature flags (Steam Cloud, Mac, First-Person) as the strongest pre-launch drivers.

![feature importance](../docs/figures/ml_feature_importance.jpg)

## Run it

```bash
# from the repository root
python data_pipeline/prepare_data.py --pipeline ml   # builds ml_*_seed_00..09 (if not already done)
python 02_machine_learning/run_pipeline.py
```

Per-model results are appended to `performance_data/<ModelName>.csv` (git-ignored), one row per (seed × hyperparameter set) with `mse`, `rmse`, and `mae`.

## Files

- `run_pipeline.py` — grids, training, evaluation, and result logging. Paths come from the repo-root `config.py`.
- `processed_data/` — generated `ml_{train,val,test}_seed_NN.csv` (git-ignored).
- `performance_data/` — grid-search result CSVs (git-ignored).

## Why all 20 tags here

This track assumes a game's full tag profile is available and asks how far metadata + tags can go. The deep-learning track ([`../03_deep_learning/`](../03_deep_learning/)) deliberately restricts itself to a realistic **top-5** early-access signal, the contrast between the two is part of the point.
