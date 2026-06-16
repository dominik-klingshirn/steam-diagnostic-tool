# Steam Diagnostic Tool

**Can you predict how well a game will be received *before* it launches — using only the information a developer actually has pre-release?**

This repository attacks that question three ways from a single dataset: an interactive **Tableau** dashboard for market exploration, a **classical machine-learning** pipeline, and a **multi-modal deep-learning** model. All three frame the same idea — a *pre-launch diagnostic tool* for game developers — and all three share one data pipeline, one target, and one definition of success, so their results are directly comparable.

![Market diagnostic dashboard](docs/figures/dashboard_hero.png)

---

## The premise

A studio finishing a game controls its **metadata** — the categories and genres it ships with — but not how the **community** will describe it. The community speaks in *tags*. The recurring question across all three projects: **how much signal lives in developer-set metadata versus community-driven tags, and can either anticipate commercial reception?**

"Reception" is operationalized as the size of a game's review footprint, the most consistently available public proxy for traction in the dataset.

| Shared design choice | Value |
|---|---|
| Dataset | [Steam Games Dataset (2025)](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset) by Artemiy Ermilov (~44k games) |
| "Breakthrough" label | `target_class = 1` if a game reaches **≥ 500 total reviews** |
| Regression target | `target_reg = log1p(num_reviews_total)` |
| Primary metric | RMSE on the log-transformed target |
| Split | Stratified 80 / 10 / 10 on the breakthrough label |

Every post-launch signal (review counts, scores, playtime, CCU, owner estimates, etc.) is stripped in the very first cleaning step, so no model can peek at the future it is supposed to predict. See [`data_pipeline/`](data_pipeline/) for the exact leakage policy.

---

## Repository layout

```
steam-diagnostic-tool/
├── config.py                 # single source of truth for all paths
├── data/                     # raw Kaggle CSV goes here (git-ignored)
├── data_pipeline/
│   └── prepare_data.py       # ONE shared pipeline -> ML + DL datasets
├── 01_visualization/         # Tableau dashboard + screenshots
├── 02_machine_learning/      # ElasticNet / RandomForest / HistGradientBoosting
├── 03_deep_learning/         # multi-modal PyTorch fusion model
└── docs/
    ├── papers/               # the two written reports (PDF)
    └── figures/              # figures used in this README
```

The two modeling tracks live in separate folders but read from **one pipeline**. `prepare_data.py` writes the ML datasets into `02_machine_learning/processed_data/` and the DL datasets into `03_deep_learning/processed_data/`; every script resolves its paths through the repo-root [`config.py`](config.py), so there are no absolute paths and nothing to wire up by hand.

---

## The three lenses

### 1 · Visualization — *where are the opportunities?* ([details](01_visualization/))

An interactive Tableau dashboard for **market exploration**. Selecting a community tag re-computes every panel around it, turning the dashboard into a hypothesis tool rather than a static report. It surfaces a market-opportunity quadrant (release volume vs. breakthrough rate), baseline category-success rates, and a category × genre synergy heatmap (sparse cells suppressed to avoid reading noise as signal). The quadrant view is what makes low-competition, high-success micro-niches pop out.

| Default view | Filtered to a tag |
|---|---|
| ![Dashboard](01_visualization/screenshots/dashboard_main.png) | ![Filtered](01_visualization/screenshots/dashboard_filtered_adventure.png) |

### 2 · Classical ML — *how far does metadata + all the tags get you?* ([details](02_machine_learning/))

A regression pipeline predicting `log1p(reviews)` from pre-launch metadata plus the **top-20 community tags** as multi-hot features (98 features total). Three models are grid-searched and evaluated across **10 seeded train/validation splits**:

| Model | Validation RMSE |
|---|---|
| ElasticNet | 1.4517 |
| RandomForest | 1.2998 |
| **HistGradientBoosting** | **1.2673** |

Permutation importance points consistently at the *Indie* genre, *Story Rich* and *Singleplayer* tags, *Casual*, and a handful of platform/feature flags (Steam Cloud, Mac, First-Person) as the strongest pre-launch drivers.

![Feature importance](docs/figures/ml_feature_importance.jpg)

### 3 · Deep Learning — *can a richer model and an early-access window do better?* ([details](03_deep_learning/))

A multi-modal PyTorch network that fuses three views of a game:

1. **Tabular** continuous features (price, platforms, language counts, …);
2. **Categorical sequences** (categories, genres, developers, publishers, tags) through learned embeddings + a from-scratch scaled-dot-product **self-attention** block with masked mean-pooling;
3. **Text** — DistilBERT `[CLS]` embeddings of each game's description (precomputed for fast grid search).

Two things set this track apart from the ML one. First, **modality 3 has no classical equivalent** — there's no natural way to feed a game's description into ElasticNet or a gradient-booster, so only the deep model gets to read the text. Second, and deliberately, the DL model uses only each game's **top-5 tags**, not all 20: this simulates the realistic use case — a studio runs a short **early-access / beta** window, collects the handful of tags the community actually applies that week, and feeds those (plus metadata) into the model to forecast reception. Top-5 is the signal a pre-release title would genuinely have.

Several architectures were compared (early/late fusion baselines, attention variants, and two residual designs). The best:

| Model | Best regression RMSE |
|---|---|
| **ResidualInertia** | **1.2395** |
| CatResidual | 1.2411 |

![Training curve](docs/figures/dl_residualinertia_rmse.jpg)

Classification topped out around **F1 ≈ 0.64**, an apparent informational ceiling for separating breakthroughs from the long tail at this stage; the text embeddings added comparatively little over metadata + tags. Both findings are reported as-is.

---

## Reproducing the results

> Requires Python 3.10+. A GPU is recommended for track 3 but not for tracks 1–2.

```bash
git clone https://github.com/dominik-klingshirn/steam-diagnostic-tool.git
cd steam-diagnostic-tool
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
```

**1 · Get the data.** Download the Kaggle dataset and place the cleaned CSV at `data/games_march2025_cleaned.csv` (see [`data/README.md`](data/README.md)).

**2 · Build the datasets** (one command produces both tracks' inputs):

```bash
python data_pipeline/prepare_data.py          # ML seeds 0-9 + DL seed 0
```

**3 · Classical ML:**

```bash
python 02_machine_learning/run_pipeline.py
```

**4 · Deep learning:**

```bash
python 03_deep_learning/src/compute_text_embeddings.py
python 03_deep_learning/src/run_training_pipeline.py \
    --model_arch ResidualInertia --objective regression \
    --num_epochs 50 --num_classes 1 --model_seed 0
```

---

## Results at a glance

| Track | Best model | Tags used | Validation RMSE |
|---|---|---|---|
| Classical ML | HistGradientBoosting | top-20 (multi-hot) | 1.2673 |
| Deep Learning | ResidualInertia | top-5 (sequence) | 1.2395 |

**Read this honestly:** the classical numbers are averaged over 10 seeded splits, while the deep-learning numbers are best-epoch on a single seed-0 split. The two are *comparable in spirit, not a clean apples-to-apples win.* The more interesting takeaway is that a model restricted to a realistic 5-tag early-access signal stays competitive with one given all 20 tags — which is the point of a tool meant to be used *before* launch.

---

## Author

**Dominik Klingshirn** — Youngstown State University
GitHub: [@dominik-klingshirn](https://github.com/dominik-klingshirn)
Contact: dominikklingshirn20@gmail.com · [LinkedIn](https://www.linkedin.com/in/dominik-klingshirn/)

The two written reports for the ML and DL projects are in [`docs/papers/`](docs/papers/). Released under the [MIT License](LICENSE).
