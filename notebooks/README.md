# `notebooks/`

The original exploratory notebooks used to produce the figures in the reports and
posters, and to select which model runs to report. They're kept here for
**provenance** — they show how the analysis was actually done.

Outputs have been cleared and the author's local file paths rewritten to
repo-relative ones, so they're light and readable. For day-to-day use, prefer the
**distilled, config-driven scripts**, which are the runnable equivalents:

| Notebook | Runnable script | What it does |
|---|---|---|
| `ml/analyzing_performance.ipynb` | [`02_machine_learning/analyze_performance.py`](../02_machine_learning/analyze_performance.py) | Selects the best hyperparameter config per model (mean metric across the 10 seeds) and plots model stability. |
| `ml/EDA_processing_visualizations.ipynb` | [`02_machine_learning/visualize.py`](../02_machine_learning/visualize.py) | Category × genre breakthrough heatmap and the HistGradientBoosting feature-importance chart. |
| `dl/analyzing_performance.ipynb` | [`03_deep_learning/analyze_performance.py`](../03_deep_learning/analyze_performance.py) | Collects each architecture's best run from the training logs and plots learning curves. |

The scripts read paths from the repo-root `config.py` and reuse the shared data
pipeline's cleaning helpers, so they run unchanged after cloning. The notebooks
are snapshots and may still reference the as-submitted folder names in prose.
