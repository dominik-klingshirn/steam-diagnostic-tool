from __future__ import annotations
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader


"""
        feature_name : ( max_idx, seq_len ,embed_dim)

            embed_feats = {
                    "categories" : (42, 8, 6)
                    "genres"     : (19, 5, 4)
                    "developers" : (332, 2, 8)
                    "publishers" : (498, 2, 8)
                    "tags"       : (409, 5, 8)
                    }
"""
class MakeDataset(Dataset): 
    def __init__(self,
                 parquet_path: str|Path,
                 tensor_path: str|Path,
                 embed_feats:dict[str,tuple[int,int,int]],
                 objective='classification'):

        # Load tabular/ seq embed features
        self.data = pd.read_parquet(parquet_path)
        # Load pre-computed text embeddings
        self.text_embeddings = torch.load(tensor_path)

        self.objective = objective

        # Columns for embedding layers must by torch.long type
        all_prefixes = {}
        for feat, ( _, seq_len ,_) in embed_feats.items():
            feat_prefixes = [f"{feat}_{i}" for i in range(seq_len)]
            all_prefixes[feat] = feat_prefixes
        
        self.categories = torch.tensor(self.data[all_prefixes['categories']].values, dtype= torch.long)
        self.genres = torch.tensor(self.data[all_prefixes['genres']].values, dtype= torch.long)
        self.tags = torch.tensor(self.data[all_prefixes['tags']].values, dtype= torch.long)
        self.developers = torch.tensor(self.data[all_prefixes['developers']].values, dtype= torch.long)
        self.publishers = torch.tensor(self.data[all_prefixes['publishers']].values, dtype= torch.long)

        
        # Select the target and drop both target columns from the feature matrix.
        # (All post-launch leakage was already removed upstream in the data
        #  pipeline's establish_base step, so only the targets need dropping here.)
        if self.objective == 'classification':
            # Binary "breakthrough" label: 1.0 if the game reached >= 500 reviews.
            self.y = torch.tensor(self.data['target_class'].values, dtype=torch.long)
            cols_to_drop = ['target_class', 'target_reg']

        elif self.objective == 'regression':
            # Continuous target: log1p(total reviews).
            self.y = torch.tensor(self.data['target_reg'].values, dtype=torch.float32)
            cols_to_drop = ['target_class', 'target_reg']

        else:
            raise ValueError("Objective must be 'classification' or 'regression'")
            
        # Dropping columns based on objective
        cols_to_drop = cols_to_drop + \
            (all_prefixes['categories'] + all_prefixes['genres'] + all_prefixes['tags'] + all_prefixes['developers'] + all_prefixes['publishers'])
        
        
        features_df = self.data.drop(columns=cols_to_drop)
        
        # Grab the 'continous' branch features
        features_df = features_df.select_dtypes(include=['number', 'bool'])
        
        # Fill any unexpected NaNs with 0 just to be safe, then convert to tensor
        self.X_continuous = torch.tensor(features_df.fillna(0).values, dtype=torch.float32)


        self.length = len(self.data)
        # Deleteing the raw text dataframe to free up RAM immediately
        del self.data

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Returns: (Dense Features, Emedding Features, Test Feature), Target
        # For Text Branch
        text_feat = self.text_embeddings[idx]
        # For Sequence Embeddings Branch
        embed_feats_dict = {
            "categories" : self.categories[idx],
            "genres"     : self.genres[idx],
            "tags"       : self.tags[idx],
            "developers" : self.developers[idx],
            "publishers" : self.publishers[idx]
            }

        return (self.X_continuous[idx],embed_feats_dict, text_feat ), self.y[idx]

    # Method for finding number of continous features for model init
    def get_feature_dim(self) -> int: 
        return self.X_continuous.shape[1]

def create_loader(file_path: str|Path, 
                  tensor_path: str|Path,
                  embed_feats:dict[str,tuple[int,int,int]],
                  objective:str='classification', 
                  **loader_args)-> DataLoader:
    """
    Creates a PyTorch Dataset object from file path passed, 
    Returns a PyTorch DataLoader object from the Dataset object
    """
    
    # All preprocessing/splitting was done when dataset was materialized
    dataset = MakeDataset(file_path,
                          tensor_path=tensor_path,
                          embed_feats=embed_feats,
                          objective=objective)

    default_loader_args = {"batch_size": 64, "num_workers": 4, "pin_memory": True}

    # Overwritting default values if any args were passed
    curr_args = default_loader_args | loader_args

    # Create Dataloader object 
    data_loader = DataLoader(dataset, shuffle=True, **curr_args)


    return data_loader
