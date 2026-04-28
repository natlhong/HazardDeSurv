import random
import numpy as np
import pandas as pd
import scipy
import torch
import os
from torch.utils.data import TensorDataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from src.models.MLP import *
from src.models.Model import *


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    

def create_data_loader(data_array, weights=None, batch_size=128, shuffle=False, num_workers=8, drop_last=False):
    t, x, a, e = data_array
    
    if weights is not None:
        dataset = TensorDataset(
            torch.tensor(t, dtype=torch.float32),
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(a, dtype=torch.long),
            torch.tensor(e, dtype=torch.long),
            weights
        )
    else:
        dataset = TensorDataset(
            torch.tensor(t, dtype=torch.float32),
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(a, dtype=torch.long),
            torch.tensor(e, dtype=torch.long)
        )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=True
    )
    return dataloader


def prepare_data_loaders(data, weights=None, train_shuffle=True, t_max=20, batch_size=128):
    
    assert data['time_to_event']['t_tr'].max() <= t_max, "t_max must be larger or equal to max observed time"

    if weights is not None:
        w_tr = weights['tr']
        w_vl = weights['vl']
        w_te = weights['te']
    else:
        w_tr = None
        w_vl = None
        w_te = None
    
    train_loader = create_data_loader([        
        data['time_to_event']['t_tr'] / t_max,        
        data['data_matrices']['x_tr'],
        data['treatment']['a_tr'],
        data['event']['e_tr']],
        weights=w_tr, shuffle=train_shuffle, batch_size=batch_size)

    val_loader = create_data_loader([
        data['time_to_event']['t_vl'] / t_max,        
        data['data_matrices']['x_vl'],
        data['treatment']['a_vl'],
        data['event']['e_vl']],
        weights=w_vl, batch_size=batch_size)

    test_loader = create_data_loader([
        data['time_to_event']['t_te'] / t_max,                
        data['data_matrices']['x_te'],
        data['treatment']['a_te'],
        data['event']['e_te']],
        weights=w_te, batch_size=batch_size)

    return train_loader, val_loader, test_loader


def initialise_trainer(params_path, file_name, refresh_rate, max_epochs=100, patience=10):

    earlystopping = EarlyStopping(monitor='Val Survival Loss', patience=patience, mode='min')
    checkpoint = ModelCheckpoint(monitor='Val Survival Loss', dirpath=params_path, filename=file_name, mode='min', save_top_k=1)
    progress_bar = TQDMProgressBar(refresh_rate=refresh_rate)

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        callbacks=[earlystopping, checkpoint, progress_bar],
        accelerator="cpu",
    )

    return trainer
