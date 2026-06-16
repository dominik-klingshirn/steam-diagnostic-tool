"""
Central path configuration for the whole repository.

Every script (the shared data pipeline, the ML pipeline, and the DL training
pipeline) imports its paths from here, so there are no hard-coded absolute paths
anywhere in the codebase. All paths are resolved relative to the repository root,
so the project runs unchanged on any machine after cloning.

Scripts that live inside the numbered sub-folders import this module by adding the
repository root to ``sys.path`` first, e.g.::

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
    import config

Layout
------
data/                         raw Kaggle CSV (git-ignored, you download it)
02_machine_learning/
    processed_data/           generated ML datasets        (git-ignored)
    performance_data/         ML grid-search results       (git-ignored)
03_deep_learning/
    processed_data/           generated DL parquet + .pt    (git-ignored)
    runs/                     DL training logs (CSV)        (git-ignored)
"""
from __future__ import annotations
from pathlib import Path

# --- repository root (this file lives at the top level) ---
REPO_ROOT = Path(__file__).resolve().parent

# --- raw data ---
DATA_DIR = REPO_ROOT / "data"
# The cleaned CSV the pipeline expects. See data/README.md for how to obtain it.
RAW_DATA_CSV = DATA_DIR / "games_march2025_cleaned.csv"

# --- machine-learning track ---
ML_DIR = REPO_ROOT / "02_machine_learning"
ML_DATA_DIR = ML_DIR / "processed_data"
ML_RESULTS_DIR = ML_DIR / "performance_data"

# --- deep-learning track ---
DL_DIR = REPO_ROOT / "03_deep_learning"
DL_DATA_DIR = DL_DIR / "processed_data"
DL_RUNS_DIR = DL_DIR / "runs"

# Directories that scripts write into; created on demand.
_WRITABLE_DIRS = [ML_DATA_DIR, ML_RESULTS_DIR, DL_DATA_DIR, DL_RUNS_DIR]


def ensure_dirs() -> None:
    """Create the output directories if they don't already exist."""
    for d in _WRITABLE_DIRS:
        d.mkdir(parents=True, exist_ok=True)


# --- dataset filename helpers (single, consistent naming convention) ---
# Seeds are always zero-padded to two digits: ml_train_seed_00.csv, dl_val_seed_00.parquet, ...
def ml_dataset_path(split: str, seed: int) -> Path:
    return ML_DATA_DIR / f"ml_{split}_seed_{seed:02d}.csv"


def dl_dataset_path(split: str, seed: int) -> Path:
    return DL_DATA_DIR / f"dl_{split}_seed_{seed:02d}.parquet"


def dl_embeddings_path(split: str) -> Path:
    # Text embeddings correspond to the DL split they were computed from (seed 0 track).
    return DL_DATA_DIR / f"text_embeddings_{split}.pt"
