from __future__ import annotations
import os
import torch
import torch.nn as nn
import random
import numpy as np
from numpy.random import default_rng
from torchmetrics import MetricCollection
from torchmetrics.classification import (MulticlassPrecision, MulticlassF1Score, MulticlassRecall,
                                         BinaryPrecision, BinaryF1Score, BinaryRecall )
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError
from sklearn.model_selection import ParameterGrid


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.mps.is_available():
        return "mps"
    else:
        return "cpu"

def set_rng(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return default_rng(seed)

def get_metrics( objective:str='regression',num_classes:int = 0, device:str ="cpu"):
    """Function to build the right metric suite."""

    if objective == 'regression': 
        return MetricCollection({
            'mse': MeanSquaredError(),
            'rmse': MeanSquaredError(squared=False), 
            'mae': MeanAbsoluteError()
            }).to(device)

    if objective == 'classification': 
        if num_classes < 2 :
            raise ValueError("Must have at least 2 classes for a Classification problem")
        
        elif num_classes == 2 :
            return MetricCollection({
                'f1': BinaryF1Score(), 
                'precision': BinaryPrecision(),
                'recall': BinaryRecall()
                }).to(device)

        else:
            return MetricCollection({
                'f1': MulticlassF1Score(num_classes=num_classes),
                'precision': MulticlassPrecision(num_classes=num_classes),
                'recall':MulticlassRecall(num_classes=num_classes)
                }).to(device)

def get_criterion(objective: str = 'regression', num_classes: int = 0):
    """Function to build the right loss function."""
    
    if objective == 'regression':
        return nn.MSELoss()

    if objective == 'classification':
        if num_classes < 2:
            raise ValueError("Must have at least 2 classes for Classification")
        
        elif num_classes == 2:
            return nn.BCEWithLogitsLoss()
        
        else:
            return nn.CrossEntropyLoss()

    raise ValueError("Objective must be 'regression' or 'classification'")

def get_configs(model_arch: str, num_classes:int = 0) -> ParameterGrid:
    """
    Return an iterable grid of hyperparameter for corresponding 
    model architecture passed
    """

    # Max IDs + 1 to prevent IndexError, already included
    # feature_name : ( max_idx, seq_len, embed_dim)
    embed_feats_dict = {
            "categories" : (42, 8, 6),
            "genres"     : (19, 5, 4),
            "developers" : (332, 2, 8),
            "publishers" : (498, 2, 8),
            "tags"       : (409, 5, 8)
            }

    # Total Input Length  =  numerical features + sum(embedding dimensions)


    if model_arch == "BaselineEarlyFuse":
        grid = [{
            'width': [64, 128, 256, 512],
            'num_blocks': [1, 2, 3, 4, 5],     
            'dropout_p': [0.0, 0.1, 0.3, 0.5],
            'embed_feats': [embed_feats_dict],
            'num_classes': [num_classes]                
        }]
    elif model_arch == "BaselineLateFuse":
        grid = [{
            'width': [64, 128, 256, 512],
            'num_blocks': [1, 2, 3, 4, 5],     
            'dropout_p': [0.0, 0.1, 0.3, 0.5],
            'embed_feats': [embed_feats_dict],
            'tabular_block_return_dim':[128],
            'text_block_return_dim':[128],
            'num_classes': [num_classes]                
        }]
    elif model_arch == "AttentionEarlyFuse":
        grid = [{
            'width': [64, 128, 256, 512],
            'num_blocks': [1, 2, 3, 4, 5],     
            'dropout_p': [0.0, 0.1, 0.3, 0.5],
            'embed_feats': [embed_feats_dict],
            'num_classes': [num_classes]                
        }]
    elif model_arch == "CatResidual":
        if num_classes ==1: # Regression
            grid = [{
                'width': [256],
                'num_blocks': [2, 3, 4],     
                'dropout_p': [0.2, 0.3, 0.5],
                'embed_feats': [embed_feats_dict],
                'num_classes': [num_classes]                
            }]
        else: # Classification
            grid = [{
                'width': [128, 256],
                'num_blocks': [4,5,6],     
                'dropout_p': [0.1,0.2],
                'embed_feats': [embed_feats_dict],
                'num_classes': [num_classes]                
            }]
    
    elif model_arch == "ResidualInertia":
        if num_classes ==1: # Regression
            grid = [{
                'width': [256],
                'num_blocks': [2, 3, 4],     
                'dropout_p': [0.2, 0.3, 0.5],
                'embed_feats': [embed_feats_dict],
                'num_classes': [num_classes]                
            }]
        else: # Classification
            grid = [{
                'width': [128, 256],
                'num_blocks': [4,5,6],     
                'dropout_p': [0.1,0.2],
                'embed_feats': [embed_feats_dict],
                'num_classes': [num_classes]                
            }]
    elif model_arch == "AttentionNoSkips":
        if num_classes ==1: # Regression
            grid = [{
                'width': [256],
                'num_blocks': [2, 3, 4],     
                'dropout_p': [0.2, 0.3, 0.5],
                'embed_feats': [embed_feats_dict],
                'num_classes': [num_classes]                
            }]
        else: # Classification
            grid = [{
                'width': [128, 256],
                'num_blocks': [4,5,6],     
                'dropout_p': [0.1,0.2],
                'embed_feats': [embed_feats_dict],
                'num_classes': [num_classes]                
            }]
    else:
        ValueError(f"Configuration for Model Architecture {model_arch} not found in 'get_configs'")
    
    configs = ParameterGrid(grid)

    return configs
        
    


