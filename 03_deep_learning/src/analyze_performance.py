"""
Analyze the deep-learning training logs: for each architecture, find the best
configuration (by validation metric), pull that configuration's full per-epoch
curve, and plot the architectures' convergence together (marking each one's best
epoch).

This is the distilled, config-driven version of
notebooks/dl/analyzing_performance.ipynb. It reads the run CSVs that
run_training_pipeline.py appends into runs/ (named <date>_<objective>_<arch>.csv).

Run from the repository root (after some training runs exist):
    python 03_deep_learning/analyze_performance.py                       # regression, val_rmse
    python 03_deep_learning/analyze_performance.py --objective classification --metric val_f1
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

LOWER_IS_BETTER = {"val_rmse", "val_mse", "val_mae"}
METRIC_LABELS = {
    "val_rmse": "Validation RMSE", "val_mse": "Validation MSE", "val_mae": "Validation MAE",
    "val_f1": "Validation F1 Score", "val_precision": "Validation Precision", "val_recall": "Validation Recall",
}
# Columns that together identify one hyperparameter configuration.
CONFIG_KEYS = ["config_num_blocks", "config_dropout_p", "config_width"]


def collect_best_runs(objective: str, metric: str) -> pd.DataFrame:
    """For each architecture's run CSV, return every epoch of its best configuration."""
    minimize = metric in LOWER_IS_BETTER
    run_files = sorted(config.DL_RUNS_DIR.glob(f"*_{objective}_*.csv"))
    if not run_files:
        return pd.DataFrame()

    master = pd.DataFrame()
    for path in run_files:
        df = pd.read_csv(path)
        if metric not in df.columns:
            print(f"  (skipping {path.name} — no '{metric}' column)")
            continue

        keys = [k for k in CONFIG_KEYS if k in df.columns]
        best_idx = df[metric].idxmin() if minimize else df[metric].idxmax()
        best_row = df.loc[best_idx]
        # All epochs belonging to that winning configuration.
        mask = pd.Series(True, index=df.index)
        for k in keys:
            mask &= (df[k] == best_row[k])
        best_run = df[mask].copy()

        arch = best_row.get("model_architecture", path.stem)
        best_run["model_architecture"] = arch
        master = pd.concat([master, best_run], ignore_index=True)

    return master


def report_best(master: pd.DataFrame, metric: str) -> None:
    minimize = metric in LOWER_IS_BETTER
    agg = master.groupby("model_architecture")[metric].min() if minimize else master.groupby("model_architecture")[metric].max()
    print(f"Best {METRIC_LABELS.get(metric, metric)} per architecture:")
    print(agg.sort_values(ascending=minimize).to_string())
    print("=" * 40)


def plot_learning_curves(master: pd.DataFrame, metric: str, objective: str, save_path: Path) -> None:
    """Validation metric vs. epoch for each architecture, with a star at its best epoch."""
    minimize = metric in LOWER_IS_BETTER
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))

    archs = master["model_architecture"].unique()
    palette = sns.color_palette("husl", n_colors=len(archs))
    sns.lineplot(data=master, x="epoch", y=metric, hue="model_architecture", linewidth=2.5, palette=palette)

    for idx, arch in enumerate(archs):
        arch_data = master[master["model_architecture"] == arch]
        best_idx = arch_data[metric].idxmin() if minimize else arch_data[metric].idxmax()
        best = arch_data.loc[best_idx]
        plt.plot(best["epoch"], best[metric], marker="*", markersize=15,
                 color=palette[idx], markeredgecolor="black")

    plt.title(f"{objective.capitalize()} Convergence by Architecture", fontsize=16, fontweight="bold", pad=15)
    plt.xlabel("Training Epoch", fontsize=14)
    plt.ylabel(METRIC_LABELS.get(metric, metric), fontsize=14)
    plt.legend(title="Architecture", fontsize=11, title_fontsize=12, bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved figure -> {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Select best DL runs and plot learning curves.")
    parser.add_argument("--objective", choices=["regression", "classification"], default="regression")
    parser.add_argument("--metric", default=None, help="Metric column (default: val_rmse / val_f1).")
    parser.add_argument("--out", type=Path, default=None, help="Output PNG path.")
    args = parser.parse_args()

    metric = args.metric or ("val_rmse" if args.objective == "regression" else "val_f1")
    out = args.out or (FIGURES_DIR / f"dl_learning_curves_{metric.replace('val_', '')}.png")

    master = collect_best_runs(args.objective, metric)
    if master.empty:
        print("No run CSVs found in", config.DL_RUNS_DIR, "— train some models first.")
        return
    report_best(master, metric)
    plot_learning_curves(master, metric, args.objective, out)


if __name__ == "__main__":
    main()
