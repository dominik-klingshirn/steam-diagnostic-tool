"""
Classical ML pipeline: predict log1p(total_reviews) from pre-launch metadata and
the top-20 community tags.

Three regressors (ElasticNet, RandomForest, HistGradientBoosting) are grid-searched
over key hyperparameters and evaluated across 10 seeded train/validation splits
(repeated holdout) using RMSE on the log-transformed target. Results are appended
to one CSV per model in 02_machine_learning/performance_data/.

Run from the repository root (after building the ML datasets):
    python data_pipeline/prepare_data.py --pipeline ml
    python 02_machine_learning/run_pipeline.py
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, root_mean_squared_error

# Make the repo-root config importable regardless of where this is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

N_SEEDS = 10  # number of seeded train/val splits to evaluate over


def generate_hypers() -> Dict[str, List[Dict[str, Any]]]:
    """Build the hyperparameter grids searched for each regressor."""
    en_param_list = []
    for l1_ratio in [0.1, 0.5, 0.9, 1.0]:
        for alpha in [0.1, 0.5, 0.9, 1.0]:
            en_param_list.append({'l1_ratio': l1_ratio, 'alpha': alpha, 'random_state': 0})

    rf_param_list = []
    for n_estimators in [100, 300, 500]:
        for max_depth in [15, 25, None]:
            for min_samples_split in [2, 5, 10]:
                rf_param_list.append({
                    'n_estimators': n_estimators,
                    'max_depth': max_depth,
                    'min_samples_split': min_samples_split,
                    'n_jobs': -1,
                    'random_state': 0,
                })

    hgb_param_list = []
    for learning_rate in [0.01, 0.05, 0.1]:
        for max_depth in [1, 3, 5, 7, None]:
            for max_iter in [300, 500]:
                hgb_param_list.append({
                    'learning_rate': learning_rate,
                    'max_depth': max_depth,
                    'max_iter': max_iter,
                    'random_state': 0,
                })

    return {
        'ElasticNet': en_param_list,
        'RandomForestRegressor': rf_param_list,
        'HistGradientBoostingRegressor': hgb_param_list,
    }


_MODELS = {
    'ElasticNet': ElasticNet,
    'RandomForestRegressor': RandomForestRegressor,
    'HistGradientBoostingRegressor': HistGradientBoostingRegressor,
}


def train_eval_model(train_df: pd.DataFrame, val_df: pd.DataFrame, model_name: str,
                     seed_id: int, param_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fit `model_name` for each hyperparameter set and score on the validation split."""
    X_train = train_df.drop(columns=['target_reg']).values
    y_train = train_df['target_reg'].values
    X_val = val_df.drop(columns=['target_reg']).values
    y_val = val_df['target_reg'].values

    print(f"  {model_name} | seed {seed_id:02d} | X_train {X_train.shape}")

    results = []
    model_cls = _MODELS[model_name]
    for params in param_list:
        model = model_cls(**params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        row = {
            'seed_id': seed_id,
            'model': model_name,
            'mse': mean_squared_error(y_val, y_pred),
            'rmse': root_mean_squared_error(y_val, y_pred),
            'mae': mean_absolute_error(y_val, y_pred),
        }
        row.update({k: str(v) for k, v in params.items()})
        results.append(row)
        del model

    return results


def run_pipeline() -> None:
    all_params = generate_hypers()
    config.ensure_dirs()

    for seed_id in range(N_SEEDS):
        train_df = pd.read_csv(config.ml_dataset_path("train", seed_id))
        val_df = pd.read_csv(config.ml_dataset_path("val", seed_id))

        # The ML task is regression-only; drop the (unused) classification target.
        train_df = train_df.drop(columns='target_class', errors='ignore')
        val_df = val_df.drop(columns='target_class', errors='ignore')

        for model_name in _MODELS:
            results = train_eval_model(train_df, val_df, model_name, seed_id, all_params[model_name])
            results_df = pd.DataFrame(results)
            save_path = config.ML_RESULTS_DIR / f"{model_name}.csv"
            results_df.to_csv(save_path, header=not save_path.exists(), mode='a', index=False)


if __name__ == "__main__":
    run_pipeline()
