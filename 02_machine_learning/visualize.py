"""
Reproduce the static analysis figures for the ML track:

  * a category x genre "commercial breakthrough" heatmap for a chosen community
    tag (the matplotlib counterpart of the dashboard's synergy view), and
  * the permutation feature-importance chart for the best HistGradientBoosting
    regressor.

This is the distilled, config-driven version of
notebooks/ml/EDA_processing_visualizations.ipynb. The cleaning step reuses the
shared pipeline's functions so the visualized population matches the modeled one
(no duplicated cleaning logic).

Run from the repository root:
    python 02_machine_learning/visualize.py                    # both figures
    python 02_machine_learning/visualize.py --heatmap --tag Atmospheric
    python 02_machine_learning/visualize.py --feature-importance
"""
from __future__ import annotations
import sys
import ast
import argparse
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # headless: render to file, no display needed
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
import config  # noqa: E402
# Reuse the shared pipeline's cleaning helpers instead of re-implementing them.
sys.path.insert(0, str(REPO_ROOT / "data_pipeline"))
import prepare_data as prep  # noqa: E402

FIGURES_DIR = REPO_ROOT / "docs" / "figures"


def prepare_visualization_data(raw_df: pd.DataFrame):
    """Replicate the training-data cleaning, but keep num_reviews_total for success rates."""
    df = prep._clean_core(raw_df)
    df["tags"] = df["tags"].apply(lambda x: ast.literal_eval(x) if pd.notnull(x) else {}).apply(prep.normalize_to_dict)
    df = prep._sanitize_and_require(df)
    df["tags"] = df["tags"].apply(lambda d: list(d.keys()) if isinstance(d, dict) else [])

    top_genres = [g for g, _ in Counter(g for sub in df["genres"] for g in sub).most_common(10) if g != "Free To Play"]
    top_cats = [c for c, _ in Counter(c for sub in df["categories"] for c in sub).most_common(10)]
    top_tags = [t for t, _ in Counter(t for sub in df["tags"] for t in sub).most_common(10)]
    return df, top_cats, top_genres, top_tags


def breakthrough_heatmap(df, tag, top_cats, top_genres, save_path: Path):
    """Category x genre breakthrough rate (>500 reviews) for games carrying `tag`."""
    df = df.copy()
    df_tag = df[df["tags"].apply(lambda x: tag in x)].copy()
    df_tag["is_success"] = (df_tag["num_reviews_total"] > 500).astype(int)

    exploded = df_tag.explode("genres").explode("categories")
    exploded = exploded[exploded["genres"].isin(top_genres) & exploded["categories"].isin(top_cats)]

    agg = exploded.groupby(["categories", "genres"]).agg(
        success_rate=("is_success", "mean"),
        cohort_size=("is_success", "count"),
    ).reset_index()
    # Suppress statistically thin cells so noise isn't read as signal.
    agg.loc[agg["cohort_size"] < 30, "success_rate"] = np.nan
    pivot = agg.pivot(index="categories", columns="genres", values="success_rate")

    sns.set_theme(style="white")
    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="coolwarm",
                cbar_kws={"label": "Commercial Breakthrough Rate (>500 Reviews)"},
                linewidths=.5, vmax=0.7, vmin=0.0, mask=pivot.isnull())
    plt.suptitle(f"Commercial Breakthrough by Tag Intersection: '{tag}'", fontsize=20)
    plt.title("Intersections with < 30 games excluded", fontsize=16, pad=20)
    plt.xlabel("Top genres", fontsize=14, labelpad=10)
    plt.ylabel("Top categories", fontsize=14, labelpad=10)
    plt.xticks(rotation=45, ha="right", fontsize=11)
    plt.yticks(fontsize=11)
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved heatmap -> {save_path}")


def feature_importance(save_path: Path, seed: int = 0):
    """Permutation importance for the best HistGradientBoosting regressor."""
    train = pd.read_csv(config.ml_dataset_path("train", seed))
    val = pd.read_csv(config.ml_dataset_path("val", seed))
    data = pd.concat([train, val], ignore_index=True)

    y = data["target_reg"]
    X = data.drop(columns=["target_reg", "target_class"], errors="ignore")

    model = HistGradientBoostingRegressor(learning_rate=0.1, max_depth=7, max_iter=300, random_state=0)
    model.fit(X, y)

    result = permutation_importance(model, X, y, n_repeats=10, random_state=0, n_jobs=-1)
    fi = (pd.DataFrame({"Feature": X.columns, "Importance": result.importances_mean})
          .sort_values("Importance", ascending=False).head(15))
    fi["Feature"] = fi["Feature"].str.replace("_", " ").str.title()

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    sns.barplot(data=fi, x="Importance", y="Feature", hue="Feature", palette="magma", legend=False)
    plt.title("HistGradientBoosting: Top 15 Pre-Launch Drivers", fontsize=16, fontweight="bold", pad=15)
    plt.xlabel("Permutation Feature Importance (impact on RMSE)", fontsize=14, labelpad=10)
    plt.ylabel("Game Feature", fontsize=14, labelpad=10)
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved feature importance -> {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the ML track's static figures.")
    parser.add_argument("--heatmap", action="store_true", help="Generate the breakthrough heatmap.")
    parser.add_argument("--feature-importance", action="store_true", help="Generate the feature-importance chart.")
    parser.add_argument("--tag", default=None, help="Tag for the heatmap (default: the most common tag).")
    parser.add_argument("--seed", type=int, default=0, help="Dataset seed for feature importance (default: 0).")
    args = parser.parse_args()

    # Default: produce both figures.
    do_heatmap = args.heatmap or not (args.heatmap or args.feature_importance)
    do_fi = args.feature_importance or not (args.heatmap or args.feature_importance)

    if do_heatmap:
        if not config.RAW_DATA_CSV.exists():
            print("Raw data not found; see data/README.md. Skipping heatmap.")
        else:
            df, top_cats, top_genres, top_tags = prepare_visualization_data(pd.read_csv(config.RAW_DATA_CSV))
            tag = args.tag or (top_tags[0] if top_tags else None)
            if tag is None:
                print("No tags available for the heatmap.")
            else:
                breakthrough_heatmap(df, tag, top_cats, top_genres,
                                     FIGURES_DIR / "ml_breakthrough_heatmap.png")

    if do_fi:
        if not config.ml_dataset_path("train", args.seed).exists():
            print("ML datasets not found; run prepare_data.py --pipeline ml first. Skipping feature importance.")
        else:
            feature_importance(FIGURES_DIR / "ml_feature_importance.png", seed=args.seed)


if __name__ == "__main__":
    main()
