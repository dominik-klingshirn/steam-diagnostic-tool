from __future__ import annotations
import sys
import argparse
from pathlib import Path
from datetime import datetime

import torch
import pandas as pd

# Make the repo-root config importable regardless of where this is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

# -- project imports --
from data import create_loader
from train import train_loop
from utils import get_configs

"""
Run from the repository root. Paths are taken from config.py, and --data_seed
selects which materialized dataset (dl_*_seed_NN.parquet) to train on.

Regression:
    python 03_deep_learning/src/run_training_pipeline.py --model_arch ResidualInertia --objective regression --num_epochs 50 --num_classes 1 --model_seed 0
    python 03_deep_learning/src/run_training_pipeline.py --model_arch CatResidual    --objective regression --num_epochs 50 --num_classes 1 --model_seed 0
    python 03_deep_learning/src/run_training_pipeline.py --model_arch BaselineEarlyFuse --objective regression --num_epochs 50 --num_classes 1 --model_seed 0

Classification (binary, num_classes = 2):
    python 03_deep_learning/src/run_training_pipeline.py --model_arch ResidualInertia --objective classification --num_epochs 50 --num_classes 2 --model_seed 0
    python 03_deep_learning/src/run_training_pipeline.py --model_arch CatResidual    --objective classification --num_epochs 50 --num_classes 2 --model_seed 0
    python 03_deep_learning/src/run_training_pipeline.py --model_arch BaselineEarlyFuse --objective classification --num_epochs 50 --num_classes 2 --model_seed 0
"""


def training_pipeline(
        model_arch: str,
        objective: str,
        num_epochs: int,
        num_classes: int | None = None,
        model_seed: int | None = None,
        data_seed: int = 0):

    # Paths come from the repo-root config (no hard-coded absolute paths).
    base_save_path = config.DL_RUNS_DIR
    config.ensure_dirs()

    # Grab hyperparameters we are testing for the passed architecture
    configs = get_configs(model_arch, num_classes)

    ############ For Logging On To Console #####################################
    print("Embedded Feature: (max_idx, seq_len, embed_dim)")
    for param, param_val in configs[0].items():
        if isinstance(param_val, dict):
            for key, val in param_val.items():
                print(f"    {key}: {val}")
    ############################################################################

    #### Create DataLoaders ###
    # For tabular / seq embed features
    train_path = config.dl_dataset_path("train", data_seed)
    val_path = config.dl_dataset_path("val", data_seed)
    # For pre-computed text embeddings
    train_tensor_path = config.dl_embeddings_path("train")
    val_tensor_path = config.dl_embeddings_path("val")

    train_loader = create_loader(
        file_path=train_path,
        tensor_path=train_tensor_path,
        embed_feats=configs[0]['embed_feats'],
        objective=objective
        )
    val_loader = create_loader(
        file_path=val_path,
        tensor_path=val_tensor_path,
        embed_feats=configs[0]['embed_feats'],
        objective=objective
        )

    # Loop through all passed configs for the current loaded train/val dataset
    for config_ in configs:

        ############ For Logging On To Console #####################################
        print("Hyperparameters:: ")
        for param, param_val in config_.items():
            if isinstance(param_val, (int, float)):
                print(f"    {param}: {param_val}")
        ###########################################################################

        # Collect all train and val loss from current hypers
        results = train_loop(
            model_arch=model_arch,
            train_loader=train_loader,
            val_loader=val_loader,
            objective=objective,
            num_epochs=num_epochs,
            config=config_,
            model_seed=model_seed,
            num_classes=num_classes,
            del_model=True)  # del model after hitting num_epoch, releases memory for ablation studies

        # Grab current date for file name
        date_str = datetime.now().strftime('%Y-%m-%d')

        # Convert results to DataFrame, save to CSV
        results_df = pd.DataFrame(results)
        results_df['model_seed'] = model_seed
        save_path = base_save_path / f"{date_str}_{objective}_{model_arch}.csv"
        results_df.to_csv(save_path, header=not save_path.exists(), mode='a', index=False)

        del results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Hyperparameter tuning for a specific model architecture.')
    parser.add_argument('--model_arch', type=str, required=True, help='Name of model architecture to tune')
    parser.add_argument('--objective', type=str, required=True, help="Objective type: 'classification' or 'regression'")
    parser.add_argument('--num_epochs', type=int, required=True, help="Number of epochs to train")
    parser.add_argument('--num_classes', type=int, required=False, default=None, help="Number of classes for the classification objective")
    parser.add_argument('--model_seed', type=int, required=False, default=None, help="Seed for model weight initialization (reproducibility)")
    parser.add_argument('--data_seed', type=int, required=False, default=0, help="Which materialized dataset seed to train on (default: 0)")
    args = parser.parse_args()

    training_pipeline(
        model_arch=args.model_arch,
        objective=args.objective,
        num_epochs=args.num_epochs,
        num_classes=args.num_classes,
        model_seed=args.model_seed,
        data_seed=args.data_seed)
