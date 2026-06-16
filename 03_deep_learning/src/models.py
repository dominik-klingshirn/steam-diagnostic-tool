from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


"""
# feature_name : ( max_idx, seq_len ,embed_dim)
    embed_feats_dict = {
            "categories" : (42, 8, 6),
            "genres"     : (19, 5, 4),
            "developers" : (332, 2, 8),
            "publishers" : (498, 2, 8),
            "tags"       : (409, 5, 8)
            }
"""
class TextBlock(nn.Module):
    """
    This is class is dedicated to the branch of the network that handles the 
    embedding vector returned from the 'detailed_description' feature text

    """
    def __init__(self, output_dim:int=128):
        super().__init__()
        self.output_dim = output_dim

        self.block= nn.Sequential(                                           
            nn.Linear(768, self.output_dim), nn.ReLU(), nn.Dropout(p= 0.3)
        )
    
    def forward(self, x):
        return self.block(x)
    
class TabularBlock(nn.Module):
    """
    This is class is dedicated to the branch of the network that handles the 
    tabular/continous features 
    e.g. Price, DLC Count, Number of Developers , etc.
    """

    def __init__(self, num_cont_feats:int, output_dim:int=128):
        super().__init__()
        self.output_dim = output_dim
        self.block= nn.Sequential(
            nn.Linear(num_cont_feats, self.output_dim), nn.ReLU(),nn.Dropout(p= 0.1)  
            )
    
    def forward(self, x):
        return self.block(x)

class LayerBlock(nn.Module):

    def __init__(self, width, dropout_p: float = 0.0):
        super().__init__()
        self.block= nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(p= dropout_p), # FC layer 1
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(p= dropout_p)  # FC layer 2
        )
    
    def forward(self, x):
        return self.block(x)

class CatBlock(nn.Module):

    def __init__(self, width, dropout_p: float = 0.0):
        super().__init__()
        self.block= nn.Sequential(
            nn.Linear(2 * width, 2 * width), nn.ReLU(), nn.Dropout(p= dropout_p), # FC layer 1
            nn.Linear(2 * width, width), nn.ReLU(), nn.Dropout(p= dropout_p)  # FC layer 2
        )
    
    def forward(self, x):
        return self.block(x)

class SelfAttention(nn.Module):
    def __init__(self,input_dim:int, attention_dim:int):
        super(SelfAttention,self).__init__()
        self.wq = nn.Linear(input_dim, attention_dim, bias = False) # Shape: (input_dim, attention_dim)
        self.wk = nn.Linear(input_dim, attention_dim, bias = False)
        self.wv = nn.Linear(input_dim, attention_dim, bias = False)
        self.attention_dim = attention_dim

    def forward(self,x, mask=None):  
        Q = self.wq(x)    # Projecting input to Query Space, Key Space, and Value Space
        K = self.wk(x)    # Input Shape : (batch size , sequence length , embedding_dim )
        V = self.wv(x)    # Shape after Projection: (batch size, sequence length, attention_dim)
                                                                 # (batch size, seq len, attn_dim) matmul (batch size, attn_dim, seq len)
        raw_scores = torch.matmul(Q, K.transpose(-2,-1))         # transpose K so inner dims match, resulting tensor shape is of outer dims, ignoring batch size dim
        scaled_scores = raw_scores / (self.attention_dim ** 0.5) # scaling by root of key space dim, like original paper
        if mask is not None:
            # Needed for removing the 0 padding to avoid problems during Softmax, to avoid getting non-zero probabilities for 'nothing' tokens/embeddings
            scaled_scores = scaled_scores.masked_fill(mask == 0, float('-inf')) 

        normalized_scores = F.softmax(scaled_scores, dim = -1)   # normalizing, converting to a probability distribution
        context_vector = torch.matmul(normalized_scores, V)      # creating new vector that is a weighted sum of the Value vectors based on normalized scores

        return context_vector # Shape: (batch size, seq len, attention dim)


class BaselineEarlyFuse(nn.Module):

    def __init__(self, 
                 width:int, 
                 num_cont_feats:int, 
                 embed_feats:dict[str,tuple[int,int,int]],
                 dropout_p: float = 0.0, 
                 num_blocks:int = 1, 
                 num_classes:int = 1):
        super().__init__()
        # embed_feats= A Dictionary  Keys=feature name: values=tuple(max_idx,seq_len,embed_dim) 
        # for features requiring embedding layers
        self.embed_feats = embed_feats

        # Determine dimension of input layer
        total_embed_dim = sum(params[2] for params in self.embed_feats.values())
        self.input_length = int(num_cont_feats) + total_embed_dim + 768 # For embebbed vector from DistilBERT


        ################# Initializing Layers ######################
        # Input layer, output matches width set for block layers
        self.input = nn.Linear(self.input_length,width)
        
        # Keys will be name of feature (e.g. 'categories'). Values are the actual Embedding layers.
        self.embed_layers = nn.ModuleDict({
            feat_name: nn.Embedding(num_embeddings=max_idx, embedding_dim=embed_dim, padding_idx=0)
                for feat_name, (max_idx, _, embed_dim) in self.embed_feats.items()
        })
        # Dynamically set structure based on 
        self.blocks = nn.ModuleList([
            LayerBlock(width,dropout_p) for _ in range(num_blocks)
        ])
        # Output layer, input matches width, output matches number of classes
        self.final_layer_output_dim =1 if num_classes == 2 else num_classes
        self.output = nn.Linear(width,self.final_layer_output_dim)

    def forward(self, x_num, embed_feats_dict, text_feat):

        ############### Sequence Embedded Features Branch #################
        pooled_embeddings = []
        # Loop through embedding layers dictionary
        for feat_name, embed_layer in self.embed_layers.items():
            
            # Get raw sequence of encoded values to find the padding (0s)
            raw_seq = embed_feats_dict[feat_name]  # Shape: [Batch Size, Seq_Len] ie. [64, Seq_len]
            
            # Pass through embedding layer
            embedded_seq = embed_layer(raw_seq) # Shape: [64, Seq_Len, Embed_Dim]
            
            # Create a mask to ignore the <PAD> zeros during averaging
            valid_mask = (raw_seq != 0).unsqueeze(-1).float() # Shape: [64, Seq_Len, 1]
            
            # Sum only the valid embeddings
            summed_embeds = (embedded_seq * valid_mask).sum(dim=1) 
            
            # Count valid tokens (clip to 1 to avoid dividing by zero)
            valid_counts = valid_mask.sum(dim=1).clip(min=1.0)
            
            # Mean Pool: Collapse [64, Seq_Len, Embed_Dim] -> [64, Embed_Dim]
            pooled_feat = summed_embeds / valid_counts
            
            pooled_embeddings.append(pooled_feat)


        # Concate Numerical feats with embeddings and tokenized text, input layer will project input_length → width
        x = torch.cat([x_num] + pooled_embeddings + [text_feat], dim=-1)
        x = self.input(x)

        # Loop through all blocks 
        for block in self.blocks:
            x = block(x)

        return self.output(x)

class BaselineLateFuse(nn.Module):

    def __init__(self, 
                 width:int, 
                 num_cont_feats:int, 
                 embed_feats:dict[str,tuple[int,int,int]],
                 dropout_p: float = 0.0, 
                 num_blocks:int = 1, 
                 num_classes:int = 1,
                 text_block_return_dim:int =128,
                 tabular_block_return_dim:int=128):
        super().__init__()
        # embed_feats= A Dictionary  Keys=feature name: values=tuple(max_idx,seq_len,embed_dim) 
        # for features requiring embedding layers
        self.embed_feats = embed_feats

        # Determine dimension of input layer
        total_embed_dim = sum(params[2] for params in self.embed_feats.values())
        self.seq_input_dim = total_embed_dim 

        ################# Initializing Layers ######################
        # Tabular/Continous Features Branch
        self.tabular_block = TabularBlock(num_cont_feats,tabular_block_return_dim)    

        # Description Text Branch
        self.text_block = TextBlock(text_block_return_dim)                      

        # Embedded Sequence Features Branch
        self.seq_input = nn.Linear(self.seq_input_dim, width)
        # Keys will be name of feature (e.g. 'categories'). Values are the actual Embedding layers.
        self.embed_layers = nn.ModuleDict({
            feat_name: nn.Embedding(num_embeddings=max_idx, embedding_dim=embed_dim, padding_idx=0)
                for feat_name, (max_idx, _, embed_dim) in self.embed_feats.items()
        })
        # Dynamically set structure based on 
        self.seq_blocks = nn.ModuleList([
            LayerBlock(width,dropout_p) for _ in range(num_blocks)
        ])
        # Output layer: 128 + 128 + width -> 1 if num_classes == 2 else num_classes
        self.final_layer_input_dim = self.text_block.output_dim + self.tabular_block.output_dim + width
        self.final_layer_output_dim =1 if num_classes == 2 else num_classes

        self.output = nn.Linear(self.final_layer_input_dim ,self.final_layer_output_dim )

    def forward(self, x_cont, embed_feats_dict, text_feat):
        # Tabular Branch
        x_num = self.tabular_block(x_cont) 
        # Description Text Branch
        x_text = self.text_block(text_feat) 


        ############### Embedded Sequence Features Branch #################
        pooled_embeddings = []
        # Loop through embedding layers dictionary
        for feat_name, embed_layer in self.embed_layers.items():
            raw_seq = embed_feats_dict[feat_name]                  # Get raw sequence of encoded values to find the padding (0s)
            embedded_seq = embed_layer(raw_seq)                    # Pass through embedding layer
            valid_mask = (raw_seq != 0).unsqueeze(-1).float()      # Create a mask to ignore the <PAD> zeros during averaging
            summed_embeds = (embedded_seq * valid_mask).sum(dim=1) # Sum only the valid embeddings
            valid_counts = valid_mask.sum(dim=1).clip(min=1.0)     # Count valid tokens (clip to 1 to avoid dividing by zero)
            pooled_feat = summed_embeds / valid_counts             # Mean Pool: Collapse [64, Seq_Len, Embed_Dim] -> [64, Embed_Dim]
            pooled_embeddings.append(pooled_feat)

        x_seq = torch.cat(pooled_embeddings, dim =-1)
        x_seq = self.seq_input(x_seq)

        # Loop through all blocks 
        for block in self.seq_blocks:
            x_seq = block(x_seq)

        # Fuse data representation from all 3 branches
        x = torch.cat([x_num,x_seq,x_text], dim=-1)

        return self.output(x)

class AttentionEarlyFuse(nn.Module):
    def __init__(self, 
                 width:int, 
                 num_cont_feats:int, 
                 embed_feats:dict[str,tuple[int,int,int]],
                 dropout_p: float = 0.0, 
                 num_blocks:int = 1, 
                 num_classes:int = 1):
        super().__init__()
        self.embed_feats = embed_feats

        # In this architecture, the attention_dim matches the embed_dim for simplicity
        total_embed_dim = sum(params[2] for params in self.embed_feats.values())
        self.input_length = int(num_cont_feats) + total_embed_dim + 768

        self.input = nn.Linear(self.input_length, width)
        
        self.embed_layers = nn.ModuleDict({
            feat_name: nn.Embedding(num_embeddings=max_idx, embedding_dim=embed_dim, padding_idx=0)
                for feat_name, (max_idx, _, embed_dim) in self.embed_feats.items()
        })
        
        # Create a Self-Attention layer for each embedded feature
        self.attention_layers = nn.ModuleDict({
            feat_name: SelfAttention(input_dim=embed_dim, attention_dim=embed_dim)
                for feat_name, (_, _, embed_dim) in self.embed_feats.items()
        })

        self.blocks = nn.ModuleList([
            LayerBlock(width, dropout_p) for _ in range(num_blocks)
        ])
        
        self.final_layer_output_dim =1 if num_classes == 2 else num_classes
        self.output = nn.Linear(width,self.final_layer_output_dim)

    def forward(self, x_num, embed_feats_dict, text_feat):
        pooled_embeddings = []
        
        for feat_name, embed_layer in self.embed_layers.items():
            raw_seq = embed_feats_dict[feat_name]  # Shape: [64, Seq_Len]
            embedded_seq = embed_layer(raw_seq)    # Shape: [64, Seq_Len, Embed_Dim]
            
            # Create masks
            # For pooling after attention layer: [64, Seq_Len, 1]
            valid_mask_pool = (raw_seq != 0).unsqueeze(-1).float() 
            # For attention in the attention layer: [64, 1, Seq_Len]
            valid_mask_attn = (raw_seq != 0).unsqueeze(1)          
            
            # Pass embedded sequence through its specific attention layer
            attn_layer = self.attention_layers[feat_name]
            context_seq = attn_layer(embedded_seq, mask=valid_mask_attn)
            
            # Mean Pool the Contextualized sequence
            summed_embeds = (context_seq * valid_mask_pool).sum(dim=1) 
            valid_counts = valid_mask_pool.sum(dim=1).clip(min=1.0)
            pooled_feat = summed_embeds / valid_counts
            
            pooled_embeddings.append(pooled_feat)

        # Combine and pull through rst of network
        x = torch.cat([x_num] + pooled_embeddings + [text_feat], dim=-1)
        x = self.input(x)

        for block in self.blocks:
            x = block(x)

        return self.output(x)

class CatResidual(nn.Module):

    def __init__(self, 
                 width:int, 
                 num_cont_feats:int, 
                 embed_feats:dict[str,tuple[int,int,int]],
                 dropout_p: float = 0.0, 
                 num_blocks:int = 1, 
                 num_classes:int = 1,
                 text_block_return_dim:int =128,
                 tabular_block_return_dim:int=128):
        
        super().__init__()
        # Dictionary  Keys=feature name: values=tuple(max_idx,seq_len,embed_dim) 
        # for features requiring embedding layers
        self.embed_feats = embed_feats

       # Determine dimension of input layer
        total_embed_dim = sum(params[2] for params in self.embed_feats.values())
        self.seq_input_dim = total_embed_dim 

        ################# Initializing Layers ######################
        # Tabular/Continous Features Branch
        self.tabular_block = TabularBlock(num_cont_feats,tabular_block_return_dim)    

        # Description Text Branch
        self.text_block = TextBlock(text_block_return_dim)                      

        # Embedded Sequence Features Branch
        
        # Keys will be name of feature (e.g. 'categories'). Values are the actual Embedding layers.
        self.embed_layers = nn.ModuleDict({
            feat_name: nn.Embedding(num_embeddings=max_idx, embedding_dim=embed_dim, padding_idx=0)
                for feat_name, (max_idx, _, embed_dim) in self.embed_feats.items()
        })
        # Create a Self-Attention layer for each embedded feature
        self.attn1_layers = nn.ModuleDict({
            feat_name: SelfAttention(input_dim=embed_dim, attention_dim=embed_dim)
                for feat_name, (_, _, embed_dim) in self.embed_feats.items()
        })
        self.attn2_layers = nn.ModuleDict({
            feat_name: SelfAttention(input_dim=embed_dim, attention_dim=embed_dim)
                for feat_name, (_, _, embed_dim) in self.embed_feats.items()
        })
        # Linear Layer takes pooled context vectors -> feeds into rest of network
        self.seq_input = nn.Linear(self.seq_input_dim, width)

        # Dynamically set structure based on arguments passed 
        self.seq_blocks = nn.ModuleList([
            LayerBlock(width,dropout_p) if i%2==0 else CatBlock(width,dropout_p)
            for i in range(num_blocks)
        ])
        # Output layer: 128 + 128 + width -> 1 if num_classes == 2 else num_classes
        self.final_layer_input_dim = self.text_block.output_dim + self.tabular_block.output_dim + width
        self.final_layer_output_dim =1 if num_classes == 2 else num_classes

        self.output = nn.Linear(self.final_layer_input_dim ,self.final_layer_output_dim )

    def forward(self, x_cont, embed_feats_dict, text_feat):
            # Tabular Branch
            x_num = self.tabular_block(x_cont) 
            # Description Text Branch
            x_text = self.text_block(text_feat) 
            
            ############### Sequence Embedded Features Branch #################
            pooled_embeddings = []
            for feat_name, embed_layer in self.embed_layers.items():
                
                raw_seq = embed_feats_dict[feat_name]  # Shape: [64, Seq_Len]
                embedded_seq = embed_layer(raw_seq)    # Shape: [64, Seq_Len, Embed_Dim]
                
                valid_mask_pool = (raw_seq != 0).unsqueeze(-1).float() 
                valid_mask_attn = (raw_seq != 0).unsqueeze(1)   
                
                # Pass through Attn 1, then pass that output into Attn 2
                context_seq = self.attn1_layers[feat_name](embedded_seq, mask=valid_mask_attn)
                context_seq = self.attn2_layers[feat_name](context_seq, mask=valid_mask_attn)

                # Mean Pool the Contextualized sequence
                summed_embeds = (context_seq * valid_mask_pool).sum(dim=1) 
                valid_counts = valid_mask_pool.sum(dim=1).clip(min=1.0)
                pooled_feat = summed_embeds / valid_counts
                
                pooled_embeddings.append(pooled_feat)

            x_seq = torch.cat(pooled_embeddings, dim =-1)
            x_seq = self.seq_input(x_seq)

            ############### The Skip Connection Loop #################
            x_prev = x_seq
            for i, block in enumerate(self.seq_blocks):
                
                #  Concat on Odd numbers
                if i % 2 != 0:  
                    delta = x_seq - x_prev
                    # Update x_prev to the current state BEFORE making x_seq 2w wide
                    x_prev = x_seq 
                    x_seq = torch.cat([x_seq, delta], dim=-1)  
                
                # CatBlock handles 2w→w; LayerBlock w→w
                x_seq = block(x_seq)  

            # Fuse data representation from all 3 branches
            x = torch.cat([x_num, x_seq, x_text], dim=-1)
            
            return self.output(x)

class ResidualInertia(nn.Module):

    def __init__(self, 
                 width:int, 
                 num_cont_feats:int, 
                 embed_feats:dict[str,tuple[int,int,int]],
                 dropout_p: float = 0.0, 
                 num_blocks:int = 1, 
                 num_classes:int = 1,
                 text_block_return_dim:int =128,
                 tabular_block_return_dim:int=128):
        
        super().__init__()
        # embed_feats= A Dictionary  Keys=feature name: values=tuple(max_idx,seq_len,embed_dim) 
        # for features requiring embedding layers
        self.embed_feats = embed_feats

        # Determine dimension of input layer
        total_embed_dim = sum(params[2] for params in self.embed_feats.values())
        self.seq_input_dim = total_embed_dim 

        ################# Initializing Layers ######################
        # Tabular/Continous Features Branch
        self.tabular_block = TabularBlock(num_cont_feats,tabular_block_return_dim)    

        # Description Text Branch
        self.text_block = TextBlock(text_block_return_dim)                      

        # Embedded Sequence Features Branch
        
        # Keys will be name of feature (e.g. 'categories'). Values are the actual Embedding layers.
        self.embed_layers = nn.ModuleDict({
            feat_name: nn.Embedding(num_embeddings=max_idx, embedding_dim=embed_dim, padding_idx=0)
                for feat_name, (max_idx, _, embed_dim) in self.embed_feats.items()
        })
        # Create a Self-Attention layer for each embedded feature
        self.attn1_layers = nn.ModuleDict({
            feat_name: SelfAttention(input_dim=embed_dim, attention_dim=embed_dim)
                for feat_name, (_, _, embed_dim) in self.embed_feats.items()
        })
        self.attn2_layers = nn.ModuleDict({
            feat_name: SelfAttention(input_dim=embed_dim, attention_dim=embed_dim)
                for feat_name, (_, _, embed_dim) in self.embed_feats.items()
        })
        # Linear Layer takes pooled context vectors -> feeds into rest of network
        self.seq_input = nn.Linear(self.seq_input_dim, width)
        # Dynamically set structure based on arguments passed
        self.seq_blocks = nn.ModuleList([
            LayerBlock(width,dropout_p) for _ in range(num_blocks)
        ])
        # Output layer: 128 + 128 + width -> 1 if num_classes == 2 else num_classes
        self.final_layer_output_dim = 1 if num_classes == 2 else num_classes
    
        fused_dim = tabular_block_return_dim + width + text_block_return_dim
        self.output = nn.Linear(fused_dim, self.final_layer_output_dim)

    def forward(self, x_cont, embed_feats_dict,text_feat):
        # Tabular Branch
        x_num = self.tabular_block(x_cont) 
        # Description Text Branch
        x_text = self.text_block(text_feat) 
        ############### Sequence Embedded Features Branch #################
        pooled_embeddings = []
        # Loop through embedding layers dictionary
        for feat_name, embed_layer in self.embed_layers.items():
            
            # Get raw sequence to find the padding (0s)
            raw_seq = embed_feats_dict[feat_name]  # Shape: [64, Seq_Len]
            # Pass through embedding layer
            embedded_seq = embed_layer(raw_seq) # Shape: [64, Seq_Len, Embed_Dim]
            
            # Create a masks to ignore the <PAD> zeros during averaging and during attention layer as to not include <PAD> in conext vector
            valid_mask_pool = (raw_seq != 0).unsqueeze(-1).float() # For pooling after attention layer: [64, Seq_Len, 1]
            valid_mask_attn = (raw_seq != 0).unsqueeze(1)          # For attention in the attention layer: [64, 1, Seq_Len]
            
            # Pass through Attn 1, then pass that output into Attn 2
            context_seq = self.attn1_layers[feat_name](embedded_seq, mask=valid_mask_attn)
            context_seq = self.attn2_layers[feat_name](context_seq, mask=valid_mask_attn)

            # Mean Pool the Contextualized sequence
            summed_embeds = (context_seq * valid_mask_pool).sum(dim=1) 
            valid_counts = valid_mask_pool.sum(dim=1).clip(min=1.0)
            pooled_feat = summed_embeds / valid_counts
            
            pooled_embeddings.append(pooled_feat)

        x_seq = torch.cat(pooled_embeddings, dim =-1)
        x_seq = self.seq_input(x_seq)
        ############### The Skip Connection Loop #################
        x_prev = x_seq
        for block in self.seq_blocks:
            # Residual from previous LayerBlock
            delta = x_seq - x_prev
            # Set x as x_prev for next residual calculation
            x_prev = x_seq
            # Adding Residual to Input
            x_seq = block(x_seq + delta)  
    
        # Fuse data representation from all 3 branches
        x = torch.cat([x_num,x_seq,x_text], dim=-1)

        return self.output(x)
    
class AttentionNoSkips(nn.Module):

    def __init__(self, 
                 width:int, 
                 num_cont_feats:int, 
                 embed_feats:dict[str,tuple[int,int,int]],
                 dropout_p: float = 0.0, 
                 num_blocks:int = 1, 
                 num_classes:int = 1,
                 text_block_return_dim:int =128,
                 tabular_block_return_dim:int=128):
        
        super().__init__()
        # embed_feats= A Dictionary  Keys=feature name: values=tuple(max_idx,seq_len,embed_dim) 
        # for features requiring embedding layers
        self.embed_feats = embed_feats

        # Determine dimension of input layer
        total_embed_dim = sum(params[2] for params in self.embed_feats.values())
        self.seq_input_dim = total_embed_dim 

        ################# Initializing Layers ######################
        # Tabular/Continous Features Branch
        self.tabular_block = TabularBlock(num_cont_feats,tabular_block_return_dim)    

        # Description Text Branch
        self.text_block = TextBlock(text_block_return_dim)                      

        # Embedded Sequence Features Branch
        
        # Keys will be name of feature (e.g. 'categories'). Values are the actual Embedding layers.
        self.embed_layers = nn.ModuleDict({
            feat_name: nn.Embedding(num_embeddings=max_idx, embedding_dim=embed_dim, padding_idx=0)
                for feat_name, (max_idx, _, embed_dim) in self.embed_feats.items()
        })
        # Create a Self-Attention layer for each embedded feature
        self.attn1_layers = nn.ModuleDict({
            feat_name: SelfAttention(input_dim=embed_dim, attention_dim=embed_dim)
                for feat_name, (_, _, embed_dim) in self.embed_feats.items()
        })
        self.attn2_layers = nn.ModuleDict({
            feat_name: SelfAttention(input_dim=embed_dim, attention_dim=embed_dim)
                for feat_name, (_, _, embed_dim) in self.embed_feats.items()
        })
        # Linear Layer takes pooled context vectors -> feeds into rest of network
        self.seq_input = nn.Linear(self.seq_input_dim, width)
        # Dynamically set structure based on arguments passed
        self.seq_blocks = nn.ModuleList([
            LayerBlock(width,dropout_p) for _ in range(num_blocks)
        ])
        # Output layer: 128 + 128 + width -> 1 if num_classes == 2 else num_classes
        self.final_layer_output_dim = 1 if num_classes == 2 else num_classes
    
        fused_dim = tabular_block_return_dim + width + text_block_return_dim
        self.output = nn.Linear(fused_dim, self.final_layer_output_dim)

    def forward(self, x_cont, embed_feats_dict,text_feat):
        # Tabular Branch
        x_num = self.tabular_block(x_cont) 
        # Description Text Branch
        x_text = self.text_block(text_feat) 
        ############### Sequence Embedded Features Branch #################
        pooled_embeddings = []
        # Loop through embedding layers dictionary
        for feat_name, embed_layer in self.embed_layers.items():
            
            # Get raw sequence to find the padding (0s)
            raw_seq = embed_feats_dict[feat_name]  # Shape: [64, Seq_Len]
            # Pass through embedding layer
            embedded_seq = embed_layer(raw_seq) # Shape: [64, Seq_Len, Embed_Dim]
            
            # Create a masks to ignore the <PAD> zeros during averaging and during attention layer as to not include <PAD> in conext vector
            valid_mask_pool = (raw_seq != 0).unsqueeze(-1).float() # For pooling after attention layer: [64, Seq_Len, 1]
            valid_mask_attn = (raw_seq != 0).unsqueeze(1)          # For attention in the attention layer: [64, 1, Seq_Len]
            
            # Pass through Attn 1, then pass that output into Attn 2
            context_seq = self.attn1_layers[feat_name](embedded_seq, mask=valid_mask_attn)
            context_seq = self.attn2_layers[feat_name](context_seq, mask=valid_mask_attn)

            # Mean Pool the Contextualized sequence
            summed_embeds = (context_seq * valid_mask_pool).sum(dim=1) 
            valid_counts = valid_mask_pool.sum(dim=1).clip(min=1.0)
            pooled_feat = summed_embeds / valid_counts
            
            pooled_embeddings.append(pooled_feat)

        x_seq = torch.cat(pooled_embeddings, dim =-1)
        x_seq = self.seq_input(x_seq)
        ############### The No Skip Connection Loop #################
    
        for block in self.seq_blocks:
            x_seq = block(x_seq)
    
        # Fuse data representation from all 3 branches
        x = torch.cat([x_num,x_seq,x_text], dim=-1)

        return self.output(x)



class ForInertiaVisual(nn.Module):

    def __init__(self, 
                 width:int, 
                 num_cont_feats:int, 
                 embed_feats:dict[str,tuple[int,int,int]],
                 dropout_p: float = 0.0, 
                 num_blocks:int = 1, 
                 num_classes:int = 1,
                 text_block_return_dim:int =128,
                 tabular_block_return_dim:int=128):
        
        super().__init__()
        # embed_feats= A Dictionary  Keys=feature name: values=tuple(max_idx,seq_len,embed_dim) 
        # for features requiring embedding layers
        self.embed_feats = embed_feats

        # Determine dimension of input layer
        total_embed_dim = sum(params[2] for params in self.embed_feats.values())
        self.seq_input_dim = total_embed_dim 

        ################# Initializing Layers ######################
        # Tabular/Continous Features Branch
        self.tabular_block = TabularBlock(num_cont_feats,tabular_block_return_dim)    

        # Description Text Branch
        self.text_block = TextBlock(text_block_return_dim)                      

        # Embedded Sequence Features Branch
        
        # Keys will be name of feature (e.g. 'categories'). Values are the actual Embedding layers.
        self.embed_layers = nn.ModuleDict({
            feat_name: nn.Embedding(num_embeddings=max_idx, embedding_dim=embed_dim, padding_idx=0)
                for feat_name, (max_idx, _, embed_dim) in self.embed_feats.items()
        })
        # Create a Self-Attention layer for each embedded feature
        self.attn1_layers = nn.ModuleDict({
            feat_name: SelfAttention(input_dim=embed_dim, attention_dim=embed_dim)
                for feat_name, (_, _, embed_dim) in self.embed_feats.items()
        })

        # Linear Layer takes pooled context vectors -> feeds into rest of network
        self.seq_input = nn.Linear(self.seq_input_dim, width)
        # Dynamically set structure based on arguments passed
        self.seq_blocks = nn.ModuleList([
            LayerBlock(width,dropout_p) for _ in range(num_blocks)
        ])
        # Output layer: 128 + 128 + width -> 1 if num_classes == 2 else num_classes
        self.final_layer_output_dim = 1 if num_classes == 2 else num_classes
    
        fused_dim = tabular_block_return_dim + width + text_block_return_dim
        self.output = nn.Linear(fused_dim, self.final_layer_output_dim)

    def forward(self, x_cont, embed_feats_dict,text_feat):
        # Tabular Branch
        x_num = self.tabular_block(x_cont) 
        # Description Text Branch
        x_text = self.text_block(text_feat) 
        ############### Sequence Embedded Features Branch #################
        pooled_embeddings = []
        # Loop through embedding layers dictionary
        for feat_name, embed_layer in self.embed_layers.items():
            
            # Get raw sequence to find the padding (0s)
            raw_seq = embed_feats_dict[feat_name]  # Shape: [64, Seq_Len]
            # Pass through embedding layer
            embedded_seq = embed_layer(raw_seq) # Shape: [64, Seq_Len, Embed_Dim]
            
            # Create a masks to ignore the <PAD> zeros during averaging and during attention layer as to not include <PAD> in conext vector
            valid_mask_pool = (raw_seq != 0).unsqueeze(-1).float() # For pooling after attention layer: [64, Seq_Len, 1]
            valid_mask_attn = (raw_seq != 0).unsqueeze(1)          # For attention in the attention layer: [64, 1, Seq_Len]
            
            # Pass through Attn 1, then pass that output into Attn 2
            context_seq = self.attn1_layers[feat_name](embedded_seq, mask=valid_mask_attn)

            # Mean Pool the Contextualized sequence
            summed_embeds = (context_seq * valid_mask_pool).sum(dim=1) 
            valid_counts = valid_mask_pool.sum(dim=1).clip(min=1.0)
            pooled_feat = summed_embeds / valid_counts
            
            pooled_embeddings.append(pooled_feat)

        x_seq = torch.cat(pooled_embeddings, dim =-1)
        x_seq = self.seq_input(x_seq)
        ############### The Skip Connection Loop #################
        x_prev = x_seq
        for block in self.seq_blocks:
            # Residual from previous LayerBlock
            delta = x_seq - x_prev
            # Set x as x_prev for next residual calculation
            x_prev = x_seq
            # Adding Residual to Input
            x_seq = block(x_seq + delta)  
    
        # Fuse data representation from all 3 branches
        x = torch.cat([x_num,x_seq,x_text], dim=-1)

        return self.output(x)