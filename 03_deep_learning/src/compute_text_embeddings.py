"""
Precompute DistilBERT [CLS] embeddings for each game's `detailed_description`.

These are materialized once to a .pt tensor file per split so that the large
hyperparameter grid search over the fusion models does not pay the transformer
forward-pass cost on every epoch. Run this AFTER the DL datasets exist:

    python data_pipeline/prepare_data.py --pipeline dl --dl-seed 0
    python 03_deep_learning/src/compute_text_embeddings.py
"""
from __future__ import annotations
import sys
import argparse
from pathlib import Path

import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, DistilBertModel

# Make the repo-root config importable regardless of where this is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402


def extract_and_save_embeddings(parquet_path: Path, save_path: Path, batch_size: int = 128):
    df = pd.read_parquet(parquet_path)
    descriptions = df['detailed_description'].astype(str).tolist()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased', use_fast=True)
    model = DistilBertModel.from_pretrained('distilbert-base-uncased').to(device)
    model.eval()  # inference mode for speed

    all_embeddings = []
    for i in tqdm(range(0, len(descriptions), batch_size), desc=save_path.name):
        batch_texts = descriptions[i: i + batch_size]
        encoded = tokenizer(
            batch_texts,
            add_special_tokens=True,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            # [CLS] token (index 0) per item
            cls_embeddings = outputs.last_hidden_state[:, 0, :]
            all_embeddings.append(cls_embeddings.cpu())  # move off-GPU immediately

    final_tensor = torch.cat(all_embeddings, dim=0)  # [num_rows, 768]
    torch.save(final_tensor, save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute DistilBERT description embeddings.")
    parser.add_argument("--data_seed", type=int, default=0, help="DL dataset seed to read (default: 0).")
    args = parser.parse_args()

    config.ensure_dirs()
    for split in ["train", "val", "test"]:
        extract_and_save_embeddings(
            parquet_path=config.dl_dataset_path(split, args.data_seed),
            save_path=config.dl_embeddings_path(split),
        )
    print("Text embeddings saved.")
