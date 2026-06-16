# `data_pipeline/`

One shared pipeline ([`prepare_data.py`](prepare_data.py)) turns the raw Kaggle CSV into the inputs for **both** modeling tracks. 

## What it does

```
raw CSV
  └─ clean + filter + drop all post-launch columns   (shared)
       ├─ ML branch: tags → top-20 multi-hot indicators
       │    └─ engineer → targets → split → multi-hot encode → scale
       │         └─ 02_machine_learning/processed_data/ml_{split}_seed_NN.csv
       └─ DL branch: tags → each game's top-5 (ordered)
            └─ engineer → targets → embed-encode → split → scale
                 └─ 03_deep_learning/processed_data/dl_{split}_seed_NN.parquet
```

The two branches share the same filtering, the same anti-leakage drop list, the same engineered features (`num_supported_languages`, `has_full_audio`, `num_developers`), the same `target_class` (≥ 500 reviews) and `target_reg` (`log1p(reviews)`), the same stratified 80/10/10 split, and the same scaling.

## Where the two branches diverge

They share everything above; they differ in two intentional places.

**1. Community tags**

| | Tag representation | Why |
|---|---|---|
| **ML** | Top-**20** tags as multi-hot columns | Maximizes signal; assumes a game's full tag profile is known. |
| **DL** | Each game's top-**5** tags as an ordered sequence (for embeddings) | Simulates the real diagnostic use case — a short early-access/beta window yields only a handful of community tags. Top-5 is what a pre-release title would actually have. |

**2. The text description**

| | `detailed_description` | Why |
|---|---|---|
| **ML** | Dropped | Classical models have no way to ingest the raw text, so the ML track has no text modality at all. |
| **DL** | Kept in the parquet | Embedded with DistilBERT (`compute_text_embeddings.py`) and fused as a third modality alongside the tabular and sequence inputs. |

## Leakage policy

Anything that could only be known *after* launch is removed in the first cleaning step (`_clean_core`): review counts and percentages, recommendations, user/metacritic scores, owner estimates, peak CCU, all playtime fields, vote totals, discounts, and recent-review fields. The DL materialization repeats the most dangerous drops defensively with `errors="ignore"`, so the function is safe regardless of the raw CSV's exact columns.

## Usage

```bash
# from the repository root
python data_pipeline/prepare_data.py                 # ML seeds 0-9 + DL seed 0  (default)
python data_pipeline/prepare_data.py --pipeline ml   # ML seeds 0-9 only
python data_pipeline/prepare_data.py --pipeline dl --dl-seed 0
python data_pipeline/prepare_data.py --ml-seeds 0-4  # a subset of ML seeds
```

Outputs are written into each track's `processed_data/` folder (both git-ignored) using a single naming convention with zero-padded seeds: `ml_train_seed_00.csv`, `dl_val_seed_00.parquet`, and so on.
