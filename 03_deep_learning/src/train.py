from __future__ import annotations
import torch
import torch.nn as nn
from typing import Any
from datetime import datetime
from torch.optim import Optimizer
from torchmetrics import MetricCollection
from torch.utils.data import DataLoader
from torch.nn.modules.loss import _Loss
from torch.optim.lr_scheduler import ReduceLROnPlateau


# -- project imports --
from utils import get_metrics, get_device, get_criterion, set_rng
from models import BaselineEarlyFuse, BaselineLateFuse,AttentionEarlyFuse,CatResidual, ResidualInertia, AttentionNoSkips
"""
---- For Type Hints ---
Input Data	    torch.Tensor	
Model	        torch.nn.Module	
Dataset	        torch.utils.data.Dataset	
DataLoader	    torch.utils.data.DataLoader	
Optimizer	    torch.optim.Optimizer	
Loss Function	torch.nn.modules.loss._Loss	
Loss Value	    torch.Tensor or float
"""

def train_one_epoch(
        model: nn.Module,
        loader:DataLoader, 
        optimizer:Optimizer, 
        criterion: _Loss, 
        device:torch.device,
        objective: str,
        num_classes: int | None=None) -> float:

    if objective == 'classification' and not num_classes:
        print("You must specify number of classes for classification")
        return None
    
    model.train()
    total_loss = 0.0
    
    for (x_cont, embed_feats_dict,text_feat), y in loader:
        # Send all inputs and target to device
        x_cont, y = x_cont.to(device), y.to(device)
        embed_input_dict = { key:value.to(device) for key, value in embed_feats_dict.items()}
        text_feat = text_feat.to(device)

        optimizer.zero_grad(set_to_none=True) 
        
        logits = model(x_cont, embed_input_dict, text_feat)
        
        if objective == 'regression':
            # Target must be float, output must be [batch]
            loss = criterion(logits.squeeze(dim=-1), y.float())
        elif num_classes == 2:
            loss = criterion(logits.squeeze(dim=-1), y.float())
        else:
            # Multi-class: Target must be long, output is [batch, 10]
            loss = criterion(logits, y.long())
            
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    return total_loss / len(loader)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: _Loss,
    device: torch.device,
    metrics: MetricCollection,
    objective: str,
    num_classes: int | None = None,
) -> dict[str, torch.Tensor | float]:
    
    if objective != "regression" and (num_classes is None or num_classes < 2):
        raise ValueError("Must have at least 2 classes for classification")

    model.eval()
    metrics.reset()
    metrics.to(device)

    total_loss = 0.0

    with torch.no_grad():
        for (x_cont, embed_feats_dict,text_feat), y in loader:
            # Send all inputs and target to device
            x_cont, y = x_cont.to(device), y.to(device)
            embed_input_dict = { key:value.to(device) for key, value in embed_feats_dict.items()}
            text_feat = text_feat.to(device)

            output = model(x_cont, embed_input_dict, text_feat)

            if objective == "regression":
                loss = criterion(output.squeeze(dim=-1), y.float())
                metrics.update(output.squeeze(dim=-1), y)
            elif num_classes == 2:
                loss = criterion(output.squeeze(dim=-1), y.float())
                metrics.update(output.squeeze(dim=-1), y)
            else:
                loss = criterion(output, y.long())
                metrics.update(output, y)

            total_loss += loss.item() / len(loader)

    computed = metrics.compute()
    final_metrics: dict[str, torch.Tensor | float] = {"loss": total_loss}
    final_metrics.update(computed)
    return final_metrics


def train_loop(
        model_arch: str,
        train_loader:DataLoader,
        val_loader:DataLoader, 
        objective: str,
        num_epochs: int,
        config:dict[str,Any],
        num_classes: int | None=None,
        model_seed:int | None = None,
        del_model: bool= False) -> list[dict[str,Any]]:
    """
    Loops through train_one_epoch() and evaluate() for num_epochs times for one set of hyperparameters
    Returns a list of dictionaries
    Intention is each dictionary will be one row of a CSV for logging (saving handled outside of function)
    """

    ################################## Begin Initializations ###########################################
    prev_lr = 1 # Just a placeholder to compare against, see LR scheduler below
    best_f1_epoch= 1
    best_prec_epoch = 1
    best_recall_epoch =  1

    device = get_device()
    # Curating Metrics/Loss Function Based on Objective and Number of Classes, if Objective is 'classification'
    metrics =get_metrics(objective= objective, num_classes=num_classes, device=device)
    criterion =get_criterion(objective=objective, num_classes=num_classes)
    
    # Available architectures
    model_classes:dict[str, nn.Module] = {
        'BaselineEarlyFuse': BaselineEarlyFuse,
        'BaselineLateFuse':BaselineLateFuse,
        'AttentionEarlyFuse':AttentionEarlyFuse,
        'CatResidual':CatResidual, 
        'ResidualInertia':ResidualInertia,
        'AttentionNoSkips': AttentionNoSkips
    }

    # Fix seed for RNG of weight initialization if model_seed is passed
    if model_seed:
        set_rng(model_seed)

    # Adding length of continuous features to input length parameter
    config['num_cont_feats'] = train_loader.dataset.get_feature_dim()

    # Initialize Choosen Model with the Configs passed
    model:nn.Module = model_classes[model_arch](**config)
    model.to(device)

    # Initialize Optimizer
    optimizer = torch.optim.Adam(model.parameters())

    # Initialize Learning Rate Scheduler
    scheduler = ReduceLROnPlateau(
        optimizer=optimizer,
        mode = 'min',
        factor = 0.1,
        patience = 5
    )

    ################## Initialization Complete, Loop through training/validation for num_epochs########################
    # Collect All Train and Val Loss 
    model_results = []

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(
            model=model, 
            loader=train_loader, 
            optimizer=optimizer, 
            criterion=criterion, 
            device=device, 
            objective=objective,
            num_classes=num_classes if num_classes is not None else None
            )
        
        val_results = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            metrics=metrics,
            objective=objective,
            num_classes=num_classes if num_classes is not None else None
            )
        
        ############ For Logging On To Console #####################################
        if objective == 'classification':
        
            if epoch ==0:
                print(f"Epoch: {epoch}/{num_epochs}")
                print(f"    | Train Loss:{round(train_loss,4)} | Validation Loss:{round(val_results['loss'],4)}")
                prev_val =val_results['loss']
                best_f1= val_results["f1"]
                best_prec= val_results["precision"]
                best_recall= val_results["recall"]
            else:
                print(f"Epoch: {epoch}/{num_epochs}")
                print(f"    | Train Loss:{round(train_loss,4)} | Validation Loss:{round(val_results['loss'],4)} 𝚫: {(val_results['loss']-prev_val)/prev_val:%}")
                prev_val =val_results['loss']

                if val_results.get("f1", 0) > best_f1:
                    print(f"    New Best F1:{val_results['f1']:4f} 𝚫: +{((val_results['f1']-best_f1)/best_f1):%}")
                    best_f1= val_results["f1"]
                    

                elif val_results.get("prec",0) > best_prec:
                    print(f"    New Best Precision :{val_results['precision']:4f} 𝚫: +{((val_results['precision']-best_prec)/best_prec):%}")
                    best_prec= val_results["precision"]
                    

                elif val_results.get("recall",0) > best_recall:
                    print(f"    New Best Recall :{val_results['recall']:4f} 𝚫: +{((val_results['recall']-best_recall)/best_recall):%}")
                    best_recall= val_results["recall"]
                  
        else: # Regression objective
            if epoch ==0:
                print(f"Epoch: {epoch}/{num_epochs}")
                print(f"    | Train Loss:{round(train_loss,4)} | Validation Loss:{round(val_results['loss'],4)}")
                prev_val =val_results['loss']
                best_mse = val_results["mse"]
        
            else:
                print(f"Epoch: {epoch}/{num_epochs}")
                print(f"    | Train Loss:{round(train_loss,4)} | Validation Loss:{round(val_results['loss'],4)} 𝚫: {(val_results['loss']-prev_val)/prev_val:%}")
                prev_val =val_results['loss']

                if val_results.get("mse", float('inf')) < best_mse:
                    print(f"    New Best MSE:{val_results['mse']:4f} 𝚫: {((val_results['mse']-best_mse)/best_mse):%}")
                    best_mse = val_results["mse"]

        ##############################################################################

        # Step LR scheduler using Validation Loss
        scheduler.step(val_results['loss'])

        cur_lr = scheduler.get_last_lr()[0]

        if cur_lr < prev_lr:
            print(f"Learning Rate Change | New Learning Rate {cur_lr} | Previous Learning Rate {prev_lr}")
            prev_lr = cur_lr

        curr_time = datetime.now()
        time = curr_time.strftime('%H:%M:%S')
        # Collecting Logging Data, row dict = 1 row in CSV
        row = {
            'model_architecture': model_arch,
            'model_seed':model_seed if model_seed else None,
            'epoch': epoch,
            'epoch_end_time': time,
            'train_loss': train_loss
        }
        row.update({
            f"val_{key}" : value.item() if torch.is_tensor(value) else value 
            for key, value in val_results.items()
        })
        row.update({
            f"config_{key}" : value 
            for key, value in config.items()
        })
        model_results.append(row)

    if del_model:
        del model

    return model_results
