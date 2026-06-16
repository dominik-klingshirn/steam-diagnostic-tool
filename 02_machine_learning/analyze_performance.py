"""
Analyze the classical-ML grid-search results: select the best configuration per
model (the "run selection" used for the report) and plot model stability across
the 10 seeded splits.

This is the distilled, config-driven version of notebooks/ml/analyzing_performance.ipynb.
It reads the per-model CSVs that run_pipeline.py writes into performance_data/.

Run from the repository root (after run_pipeline.py has produced results):
    python 02_machine_learning/analyze_performance.py                  # regression, RMSE
    python 02_machine_learning/analyze_performance.py --metric mae
    python 02_machine_learning/analyze_performance.py --objective classification --metric f1
"""
from __future__ import annotations
import sys
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: render to file, no display needed
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

FIGURES_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"

# Result-CSV filenames written by run_pipeline.py (regression) and, if you also
# run a classification sweep, the classifier equivalents.
MODEL_FILES = {
    "regression": ["ElasticNet.csv", "RandomForestRegressor.csv", "HistGradientBoostingRegressor.csv"],
    "classification": ["LogisticRegression.csv", "RandomForestClassifier.csv", "HistGradientBoostingClassifier.csv"],
}
# Metrics where lower is better (regression) vs. higher is better (classification).
LOWER_IS_BETTER = {"rmse", "mse", "mae"}
METRIC_LABELS = {"rmse": "RMSE", "mse": "MSE", "mae": "MAE",
                 "f1": "F1 Score", "precision": "Precision", "recall": "Recall"}


def _clean_model_name(filename: str) -> str:
    return filename.replace("Regressor.csv", "").replace("Classifier.csv", "").replace(".csv", "")


def _param_columns(df: pd.DataFrame, last_metric_col: str) -> list[str]:
    """Hyperparameter columns are everything after the last metric column."""
    return df.columns[df.columns.get_loc(last_metric_col) + 1:].tolist()


def collect_best_runs(objective: str, metric: str) -> pd.DataFrame:
    """For each model, find the best config (mean metric over seeds) and return its per-seed rows."""
    last_metric_col = "mae" if objective == "regression" else "recall"
    minimize = metric in LOWER_IS_BETTER

    best_all = pd.DataFrame()
    for filename in MODEL_FILES[objective]:
        path = config.ML_RESULTS_DIR / filename
        if not path.exists():
            print(f"  (skipping {filename} — not found)")
            continue

        df = pd.read_csv(path)
        param_cols = _param_columns(df, last_metric_col)
        # Mean metric across seeds for every hyperparameter combination.
        cv = df.groupby(param_cols, dropna=False)[metric].mean().reset_index()
        best_params = cv.loc[cv[metric].idxmin() if minimize else cv[metric].idxmax(), param_cols]

        mean_val = cv[metric].min() if minimize else cv[metric].max()
        print(f"--- {_clean_model_name(filename)} ---")
        print(f"Best mean {METRIC_LABELS.get(metric, metric)}: {mean_val:.4f}")
        print(best_params.dropna().to_string())
        print("=" * 40)

        # All per-seed rows for that winning configuration.
        best_rows = df.merge(best_params.to_frame().T, on=param_cols)
        best_rows["Algorithm"] = _clean_model_name(filename)
        best_all = pd.concat([best_all, best_rows], ignore_index=True)

    return best_all


def plot_model_stability(best_all: pd.DataFrame, metric: str, objective: str, save_path: Path) -> None:
    """Boxplot + swarmplot of each model's best-config metric across the seeded splits."""
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    palette = sns.color_palette("husl", n_colors=best_all["Algorithm"].nunique())

    sns.boxplot(data=best_all, x="Algorithm", y=metric, hue="Algorithm",
                palette=palette, width=0.5, showfliers=False, boxprops={"alpha": 0.6})
    sns.swarmplot(data=best_all, x="Algorithm", y=metric, color="black", size=8, alpha=0.8)

    plt.suptitle("Model Stability Across Seeded Splits", fontsize=20, fontweight="bold")
    plt.title(f"{objective.capitalize()} (best configurations)", fontsize=16)
    plt.xlabel("Algorithm", fontsize=14, labelpad=10)
    plt.ylabel(METRIC_LABELS.get(metric, metric), fontsize=14, labelpad=10)
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved figure -> {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Select best ML configs and plot stability.")
    parser.add_argument("--objective", choices=["regression", "classification"], default="regression")
    parser.add_argument("--metric", default=None, help="Metric to optimize/plot (default: rmse / f1).")
    parser.add_argument("--out", type=Path, default=None, help="Output PNG path.")
    args = parser.parse_args()

    metric = args.metric or ("rmse" if args.objective == "regression" else "f1")
    out = args.out or (FIGURES_DIR / f"ml_model_stability_{metric}.png")

    best_all = collect_best_runs(args.objective, metric)
    if best_all.empty:
        print("No result CSVs found in", config.ML_RESULTS_DIR, "— run run_pipeline.py first.")
        return
    plot_model_stability(best_all, metric, args.objective, out)


if __name__ == "__main__":
    main()
