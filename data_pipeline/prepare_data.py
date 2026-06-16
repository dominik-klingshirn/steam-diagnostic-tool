"""
Shared data-preparation pipeline for the Steam Diagnostic Tool.

A single Kaggle CSV feeds three projects (visualization, classical ML, deep
learning). This module is the one place where raw Steam data is cleaned,
leakage-pruned, feature-engineered, and materialized into the two modeling
datasets:

  * ML  -> wide, multi-hot CSVs   (02_machine_learning/processed_data/)
  * DL  -> padded-sequence parquet (03_deep_learning/processed_data/)

Both tracks share the same core: the same filtering, the same anti-leakage drop
list (every post-launch signal removed), the same engineered features, the same
target definitions, the same stratified split, and the same scaling. They diverge
in two intentional places:

  1. Community tags.
       * ML keeps the top-20 most frequent tags as multi-hot indicator columns.
       * DL keeps only each game's top-5 tags as an ordered sequence for its
         embedding layers. This simulates the intended use case: a developer runs
         a short early-access / beta period, collects the handful of tags the
         community actually applies in that window, and feeds those (plus
         pre-launch metadata) into the model to forecast reception. Top-5 is the
         realistic signal a pre-release game would have; all 20 is not.

  2. The text description.
       * DL retains `detailed_description` in its parquet so it can be turned into
         DistilBERT [CLS] embeddings downstream (see compute_text_embeddings.py)
         and fused as a third modality alongside the tabular and sequence inputs.
       * ML drops `detailed_description` entirely — classical models have no
         equivalent way to consume the raw text, so the ML track has no text
         modality at all.

Targets (shared):
  * target_class : 1.0 if a game reaches >= 500 total reviews, else 0.0 (the
                   "breakthrough" threshold used across all three projects).
  * target_reg   : log1p(num_reviews_total), the regression target.

Run:
  python data_pipeline/prepare_data.py                  # ML seeds 0-9 + DL seed 0
  python data_pipeline/prepare_data.py --pipeline ml    # ML seeds 0-9
  python data_pipeline/prepare_data.py --pipeline dl --dl-seed 0
  python data_pipeline/prepare_data.py --ml-seeds 0-4   # ML seeds 0..4 only
"""
from __future__ import annotations

import sys
import ast
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer

# Make the repo-root config importable regardless of where this is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# How many times a category/tag/etc. must occur globally to earn its own
# embedding id in the DL vocabulary (rarer values map to <UNK>).
FREQUENCY_THRESHOLD = 10

# Sequence lengths for the DL embedding features. `tags` is 5 here because each
# game keeps only its top-5 tags (see module docstring); this matches the
# materialized parquet and the embed_feats config in the DL model code.
DL_TOKEN_LENGTHS = {
    "categories": 8,
    "genres": 5,
    "developers": 2,
    "publishers": 2,
    "tags": 5,
}


# ----------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------
def normalize_to_dict(x):
    """Coerce the messy `tags` field (dict / list-of-dicts / stringified) to a dict."""
    if isinstance(x, dict):
        return x

    if isinstance(x, list):
        if len(x) == 0:
            return {}
        if all(isinstance(item, dict) for item in x):
            merged = {}
            for d in x:
                merged.update(d)
            return merged
        return {}

    if isinstance(x, str):
        try:
            parsed = ast.literal_eval(x.strip())
        except (SyntaxError, ValueError):
            return {}
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            if len(parsed) == 0:
                return {}
            if all(isinstance(item, dict) for item in parsed):
                merged = {}
                for d in parsed:
                    merged.update(d)
                return merged
            return {}
        return {}

    return {}


def remove_empty_lists(x):
    """Replace empty / junk publisher lists with a single 'Unknown' token."""
    if not isinstance(x, list) or len(x) == 0:
        return ["Unknown"]
    first_item = str(x[0]).strip().lower()
    if first_item in ["", "none", "nan"]:
        return ["Unknown"]
    return x


def build_vocab_dict(series: pd.Series, count_threshold: int) -> tuple[dict, Counter]:
    """
    Build an id lookup for an embedding feature based on global frequency.
    0 is reserved for <PAD>, 1 for <UNK>; values below the threshold map to <UNK>.
    Returns (vocab_dict, global_counts).
    """
    all_cats = series.dropna().explode().astype(str).str.strip()
    counts = Counter(all_cats)

    vocab_dict = {"<PAD>": 0, "<UNK>": 1}
    current_id = 2
    for cat, count in counts.items():
        if count >= count_threshold:
            vocab_dict[cat] = current_id
            current_id += 1
    return vocab_dict, counts


def encode_and_pad(tag_list, vocab_dict: dict, global_counts: dict, max_len: int) -> list[int]:
    """Map a list/dict of values to a frequency-sorted, zero-padded list of ids."""
    if isinstance(tag_list, float) or tag_list is None:
        return [0] * max_len
    if isinstance(tag_list, dict):
        tag_list = list(tag_list.keys())
    if not isinstance(tag_list, list):
        return [0] * max_len

    tokens = [str(t).strip() for t in tag_list]
    tokens_sorted = sorted(tokens, key=lambda t: global_counts.get(t, 0), reverse=True)
    token_ids = [vocab_dict.get(t, 1) for t in tokens_sorted][:max_len]
    return token_ids + [0] * (max_len - len(token_ids))


# Post-launch signals + noisy/redundant metadata removed for BOTH tracks at the
# very first step. Predicting eventual reception from anything in this list would
# be leakage, so none of it ever reaches a model.
_LEAKAGE_AND_NOISE_DROPS = [
    # Post-launch leakage
    "positive", "negative", "pct_pos_total", "pct_pos_recent", "reviews",
    "recommendations", "user_score", "score_rank", "metacritic_score",
    "estimated_owners", "peak_ccu", "average_playtime_forever",
    "average_playtime_2weeks", "median_playtime_forever", "median_playtime_2weeks",
    "discount", "num_reviews_recent", "release_date",
    "total_votes", "pct_pos_votes",
    # Noisy or redundant metadata
    "about_the_game", "short_description", "notes", "required_age",
    "header_image", "screenshots", "movies", "website", "support_url",
    "support_email", "metacritic_url", "packages",
]

_LIST_COLS = ["genres", "categories", "developers", "publishers",
              "supported_languages", "full_audio_languages"]


def _clean_core(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Filtering, leakage/noise drops, and type coercion common to both tracks."""
    df = dataframe.copy()

    # Drop the long tail of near-empty entries and one known bad appid.
    df = df[df["num_reviews_total"] >= 10]
    df = df[df["appid"] != 2504210]

    df = df.drop(columns=_LEAKAGE_AND_NOISE_DROPS, errors="ignore")

    df[["windows", "mac", "linux"]] = df[["windows", "mac", "linux"]].astype(float)

    for col in _LIST_COLS:
        df[col] = df[col].apply(lambda x: ast.literal_eval(x) if pd.notnull(x) else [])
    return df


def _sanitize_and_require(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with empty tag/category/genre fields, fix publishers, require text."""
    empty_indicators = ["[]", "{}", "", "['']", "None", "nan"]
    for col in ["tags", "categories", "genres"]:
        df[col] = df[col].replace(to_replace=empty_indicators, value=np.nan)
        df = df.dropna(subset=[col])
        df = df[df[col].apply(lambda x: len(x) > 0 if isinstance(x, (dict, list)) else False)]

    df["publishers"] = df["publishers"].apply(remove_empty_lists)

    # The DL text branch (DistilBERT) needs a description; require it for both
    # tracks so the ML and DL datasets describe the same population of games.
    df = df.dropna(subset=["detailed_description", "supported_languages"])
    df = df[df["supported_languages"].apply(lambda x: len(x) > 0 if isinstance(x, list) else False)]
    return df


def establish_base_ml(dataframe: pd.DataFrame) -> pd.DataFrame:
    """ML base table: tags become the top-20 most frequent multi-hot indicators."""
    df = _clean_core(dataframe)
    df["tags"] = df["tags"].apply(lambda x: ast.literal_eval(x) if pd.notnull(x) else {}).apply(normalize_to_dict)
    df = _sanitize_and_require(df)

    tag_counter = Counter()
    for t_dict in df["tags"]:
        tag_counter.update(t_dict.keys())
    top_20_tags = [tag for tag, _ in tag_counter.most_common(20)]
    for tag in top_20_tags:
        df[f"tag_{tag.replace(' ', '_')}"] = df["tags"].apply(lambda x: 1.0 if tag in x else 0.0)

    return df.drop(columns="tags").copy()


def establish_base_dl(dataframe: pd.DataFrame) -> pd.DataFrame:
    """DL base table: tags pruned to each game's top-5 (by community vote count)."""
    df = _clean_core(dataframe)
    df["tags"] = df["tags"].apply(lambda x: ast.literal_eval(x) if pd.notnull(x) else {}).apply(normalize_to_dict)
    # Keep only the 5 highest-voted tags per game; discard the vote counts.
    df["tags"] = df["tags"].apply(
        lambda d: [k for k, _ in sorted(d.items(), key=lambda item: item[1], reverse=True)[:5]]
        if isinstance(d, dict) else []
    )
    df = _sanitize_and_require(df)
    return df.copy()


def engineer_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Turn high-cardinality / list fields into valid pre-launch counts and flags."""
    df = dataframe.copy()
    df["num_supported_languages"] = df["supported_languages"].apply(len).astype(float)
    df["has_full_audio"] = (df["full_audio_languages"].apply(len) > 0).astype(float)
    df["num_developers"] = df["developers"].apply(len).astype(float)
    return df.drop(columns=["full_audio_languages", "supported_languages"], errors="ignore").copy()


def define_targets(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Define the shared classification and regression targets."""
    df = dataframe.copy()
    # Classification: did the game break through the 500-review threshold?
    df["target_class"] = (df["num_reviews_total"] >= 500).astype(float)
    # Regression: log-transformed magnitude of the community footprint.
    df["target_reg"] = np.log1p(df["num_reviews_total"])
    return df.dropna(subset=["target_class", "target_reg"]).copy()


def split_data(dataframe: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 80/10/10 train/val/test split on the breakthrough indicator."""
    df = dataframe.copy()
    df_train, df_temp = train_test_split(df, test_size=0.2, stratify=df["target_class"], random_state=seed)
    df_val, df_test = train_test_split(df_temp, test_size=0.5, stratify=df_temp["target_class"], random_state=seed)
    return df_train.copy(), df_val.copy(), df_test.copy()


def encode_features_ml(train_df, val_df, test_df):
    """Multi-hot encode genres and categories (fit on train, applied to val/test)."""
    df_train, df_val, df_test = train_df.copy(), val_df.copy(), test_df.copy()

    for field, prefix in [("genres", "genre"), ("categories", "cat")]:
        mlb = MultiLabelBinarizer()
        enc_train = pd.DataFrame(mlb.fit_transform(df_train[field]),
                                 columns=[f"{prefix}_{c}" for c in mlb.classes_], index=df_train.index)
        enc_val = pd.DataFrame(mlb.transform(df_val[field]),
                               columns=[f"{prefix}_{c}" for c in mlb.classes_], index=df_val.index)
        enc_test = pd.DataFrame(mlb.transform(df_test[field]),
                                columns=[f"{prefix}_{c}" for c in mlb.classes_], index=df_test.index)
        df_train = pd.concat([df_train, enc_train], axis=1)
        df_val = pd.concat([df_val, enc_val], axis=1)
        df_test = pd.concat([df_test, enc_test], axis=1)

    drop_cols = ["genres", "categories"]
    return (df_train.drop(columns=drop_cols),
            df_val.drop(columns=drop_cols),
            df_test.drop(columns=drop_cols))


def encode_embed_features_dl(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Turn each embedding feature into `seq_len` padded integer-id columns."""
    df = dataframe.copy()
    for feat, length in DL_TOKEN_LENGTHS.items():
        vocab_dict, counts = build_vocab_dict(df[feat], FREQUENCY_THRESHOLD)
        encoded = df[feat].apply(lambda x: encode_and_pad(x, vocab_dict, counts, length))
        for i in range(length):
            df[f"{feat}_{i}"] = encoded.apply(lambda seq: seq[i])
        df = df.drop(columns=[feat])
    return df


def scale_features(train_df, val_df, test_df):
    """Log1p the skewed columns, then standard-scale (fit on train only)."""
    df_train, df_val, df_test = train_df.copy(), val_df.copy(), test_df.copy()

    cols_to_scale = ["price", "dlc_count", "achievements", "num_supported_languages", "num_developers"]
    skewed_cols = ["price", "dlc_count", "achievements"]

    for dataset in [df_train, df_val, df_test]:
        for col in skewed_cols:
            dataset[col] = np.log1p(dataset[col])

    scaler = StandardScaler()
    df_train[cols_to_scale] = scaler.fit_transform(df_train[cols_to_scale])
    df_val[cols_to_scale] = scaler.transform(df_val[cols_to_scale])
    df_test[cols_to_scale] = scaler.transform(df_test[cols_to_scale])
    return df_train.copy(), df_val.copy(), df_test.copy()


# ----------------------------------------------------------------------------
# Materialization
# ----------------------------------------------------------------------------
def generate_ml_datasets(seed: int) -> None:
    """Build and save the ML train/val/test CSVs for one seed."""
    print(f"[ML ] seed {seed:02d}: loading + cleaning")
    df = pd.read_csv(config.RAW_DATA_CSV)
    df = establish_base_ml(df)
    df = engineer_features(df)
    df = define_targets(df)

    train, val, test = split_data(df, seed)
    train, val, test = encode_features_ml(train, val, test)
    train, val, test = scale_features(train, val, test)

    # Identifiers and the raw target are dropped; both targets are kept in the
    # CSV (the regression pipeline drops target_class itself).
    ml_drop = ["detailed_description", "appid", "name", "developers", "publishers", "num_reviews_total"]
    splits = {"train": train, "val": val, "test": test}
    for name, frame in splits.items():
        out = frame.drop(columns=ml_drop, errors="ignore")
        out.to_csv(config.ml_dataset_path(name, seed), index=False)
    print(f"[ML ] seed {seed:02d}: train {splits['train'].drop(columns=ml_drop, errors='ignore').shape} -> saved")


def generate_dl_datasets(seed: int) -> None:
    """Build and save the DL train/val/test parquet files for one seed."""
    print(f"[DL ] seed {seed:02d}: loading + cleaning")
    df = pd.read_csv(config.RAW_DATA_CSV)
    df = establish_base_dl(df)
    df = engineer_features(df)
    df = define_targets(df)
    # Vocabularies are built on the full frame (the id space, not the targets),
    # then the frame is split and scaled.
    df = encode_embed_features_dl(df)

    train, val, test = split_data(df, seed)
    train, val, test = scale_features(train, val, test)

    # Drop identifiers and the raw target. The post-launch columns are already
    # gone (removed in _clean_core); they are listed here too, harmlessly, so the
    # intent is explicit and the function is safe no matter what the raw CSV holds.
    dl_drop = ["appid", "name", "num_reviews_total",
               "total_votes", "pct_pos_votes", "pct_pos_total", "peak_ccu", "estimated_owners"]
    splits = {"train": train, "val": val, "test": test}
    for name, frame in splits.items():
        out = frame.drop(columns=dl_drop, errors="ignore")
        out.to_parquet(config.dl_dataset_path(name, seed), index=False)
    print(f"[DL ] seed {seed:02d}: train {splits['train'].drop(columns=dl_drop, errors='ignore').shape} -> saved")
    print("[DL ] next step: python 03_deep_learning/src/compute_text_embeddings.py")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def _parse_seed_spec(spec: str) -> list[int]:
    """Parse '0-9' or '0,3,7' or '4' into a list of ints."""
    spec = spec.strip()
    if "-" in spec:
        lo, hi = spec.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in spec.split(",") if s != ""]


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared Steam data pipeline (ML + DL).")
    parser.add_argument("--pipeline", choices=["ml", "dl", "both"], default="both",
                        help="Which datasets to build (default: both).")
    parser.add_argument("--ml-seeds", type=str, default="0-9",
                        help="ML seeds, e.g. '0-9' or '0,3,7' (default: 0-9).")
    parser.add_argument("--dl-seed", type=int, default=0,
                        help="DL seed (the DL track uses a single seed; default: 0).")
    args = parser.parse_args()

    if not config.RAW_DATA_CSV.exists():
        raise FileNotFoundError(
            f"Raw data not found at {config.RAW_DATA_CSV}.\n"
            "See data/README.md for how to download the Kaggle dataset."
        )

    config.ensure_dirs()

    if args.pipeline in ("ml", "both"):
        for s in _parse_seed_spec(args.ml_seeds):
            generate_ml_datasets(s)
    if args.pipeline in ("dl", "both"):
        generate_dl_datasets(args.dl_seed)

    print("Done.")


if __name__ == "__main__":
    main()
