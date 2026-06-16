# 03 · Deep Learning (multi-modal PyTorch)

A from-scratch multi-modal network that predicts the same target as the ML track, but fuses three different views of a game and restricts community tags to a realistic **top-5 early-access signal**.

## Architecture

Three modalities are encoded and fused:

1. **Tabular** — continuous pre-launch features (price, platforms, language counts, developer count, …).
2. **Categorical sequences** — categories, genres, developers, publishers, and the top-5 tags, each passed through a learned `nn.Embedding`, a from-scratch **scaled-dot-product self-attention** block, and masked mean-pooling over the (padded) sequence.
3. **Text** — DistilBERT `[CLS]` embeddings (768-dim) of each game's `detailed_description`, **precomputed** once and cached to `.pt` so the large hyperparameter search doesn't re-run the transformer every epoch.

Several fusion designs are compared:

| Architecture | Idea |
|---|---|
| `BaselineEarlyFuse` / `BaselineLateFuse` | Concatenate modalities early vs. late. |
| `AttentionEarlyFuse` | Add the self-attention encoder over categorical sequences. |
| `AttentionNoSkips` | Same, ablating residual/skip connections. |
| `CatResidual` | Concatenate residual signals at alternating layers. |
| `ResidualInertia` | Momentum-style residual: carry a delta `x − x_prev` between blocks. |

## Results

| Architecture | Best regression RMSE |
|---|---|
| **ResidualInertia** | **1.2395** |
| CatResidual | 1.2411 |

Both edge past the best classical model. **Classification** topped out around **F1 ≈ 0.64** — an apparent informational ceiling for separating breakthroughs from the long tail this early — and the text embeddings added comparatively little over metadata + tags. Both results are reported as-is rather than tuned around.

![training curve](../docs/figures/dl_residualinertia_rmse.jpg)

## Run it

```bash
# from the repository root
python data_pipeline/prepare_data.py --pipeline dl --dl-seed 0   # build dl_*_seed_00.parquet
python 03_deep_learning/src/compute_text_embeddings.py            # cache DistilBERT embeddings (.pt)

# train one architecture (regression)
python 03_deep_learning/src/run_training_pipeline.py \
    --model_arch ResidualInertia --objective regression \
    --num_epochs 50 --num_classes 1 --model_seed 0

# or classification (binary)
python 03_deep_learning/src/run_training_pipeline.py \
    --model_arch ResidualInertia --objective classification \
    --num_epochs 50 --num_classes 2 --model_seed 0
```

`--model_seed` controls weight-init reproducibility; `--data_seed` (default 0) selects which materialized dataset to train on. Per-run metrics are appended to `runs/<date>_<objective>_<arch>.csv` (git-ignored). A GPU is recommended; the code falls back to MPS/CPU.

## `src/` modules

| File | Role |
|---|---|
| `models.py` | The fusion architectures and the self-attention / embedding blocks. |
| `data.py` | `Dataset` + loader that joins the parquet features with the cached text-embedding tensor and exposes `get_feature_dim()`. |
| `train.py` | Training loop, criterion/metric selection, LR scheduling, RNG seeding. |
| `utils.py` | Hyperparameter configs per architecture, device selection, metrics. |
| `compute_text_embeddings.py` | One-time DistilBERT `[CLS]` embedding precompute. |
| `run_training_pipeline.py` | CLI launcher tying it together; paths from the repo-root `config.py`. |
