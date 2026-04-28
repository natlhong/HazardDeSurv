import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, EarlyStopping
from src.models.MLP import *
from src.models.DeSurv import *
from src.models.DeepSurv import *
from src.pycox.eval_surv import EvalSurv


class PropensityLightning(pl.LightningModule):
    """Train propensity model and compute stabilized IPW weights"""
    
    def __init__(self, input_dim, hidden_dim=[32, 16], learning_rate=1e-4):
        super().__init__()
        self.propensity_net = MLP(input_dim, hidden_dim, 1, nn.Sigmoid(), dropout_prob=0.0)
        self.learning_rate = learning_rate
        
    def forward(self, x):
        return self.propensity_net(x).squeeze()
    
    def training_step(self, batch):
        t, x, a, e = batch
        propensity = self(x)
        loss = F.binary_cross_entropy(propensity, a.float())
        self.log("Train Propensity Loss", loss, on_step=False, on_epoch=True, prog_bar=False)

        return loss
    
    def validation_step(self, batch):
        t, x, a, e = batch
        propensity = self(x)
        loss = F.binary_cross_entropy(propensity, a.float())
        self.log("Val Propensity Loss", loss, on_step=False, on_epoch=True, prog_bar=False)
        
        return loss
    
    def configure_optimizers(self):
        return torch.optim.AdamW(self.propensity_net.parameters(), lr=self.learning_rate)
    
    def compute_weights(self, dataloader, weight_clip=(0.01, 0.99)):
        self.eval()
        all_propensity = []
        all_treatment = []
        
        with torch.no_grad():
            for batch in dataloader:
                t, x, a, e = batch
                x = x.to(self.device)
                a = a.to(self.device)
                
                propensity = self(x)
                propensity = torch.clamp(propensity, weight_clip[0], weight_clip[1])
                
                all_propensity.append(propensity.cpu())
                all_treatment.append(a.cpu())
        
        propensity = torch.cat(all_propensity)
        treatment = torch.cat(all_treatment)
        
        # Compute marginal probability P(A=1)
        marginal_prob = treatment.float().mean()
        
        # Stabilized IPW weights
        weights = torch.where(
            treatment == 1,
            marginal_prob / propensity,             # Treated: P(A=1) / P(A=1|X)
            (1 - marginal_prob) / (1 - propensity)  # Control: P(A=0) / P(A=0|X)
        )
        
        return weights, propensity


        
class DeSurvLightning(pl.LightningModule):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        t_eval,
        framework,
        hidden_hr,
        hidden_time,
        hidden_cov,
        K,
        use_treatment=False,
        n_categories=1,
        learning_rate=1e-4,
        use_ipw=False,
    ):
        super().__init__()

        self.survival_model = DeSurv(
            input_dim, 
            hidden_dim, 
            framework, 
            hr_method,
            hidden_hr,
            hidden_time,
            hidden_cov,
            K, 
            n_categories
        )

        self.framework = framework
        self.n_categories = n_categories
        self.detach_gradient = detach_gradient
        self.use_treatment = use_treatment
        self.detach_gradient = False
        
        self.learning_rate = learning_rate
        self.t_eval = t_eval
        self.use_ipw = use_ipw
        self.test_step_outputs = []
        self.test_loglikelihood = None
        self.test_predictions = None
        self.test_hazardratios = None

    def preprocess_batch(self, batch, reorder=True):
        if len(batch) == 5:
            t, x, a, e, weights = batch
        else:
            t, x, a, e = batch
            weights = None
        
        if reorder:
            idx = torch.argsort(t)
            t, x, a, e = t[idx], x[idx], a[idx], e[idx]
            if weights is not None:
                weights = weights[idx]

        if self.use_treatment:
            a = a.float()
            a = a.unsqueeze(1) if a.dim() == 1 else a
            x = torch.cat((x, a), dim=1)
        
        return t, x, a, e, weights

        
    def training_step(self, batch):
        t, x, a, e, weights = self.preprocess_batch(batch)

        loss_per_sample = self.survival_model.get_loglikelihood(t, x, e, a)
        if self.use_ipw and weights is not None:
            loss = (weights * loss_per_sample).mean()
        else:
            loss = loss_per_sample.mean()
        self.log("Train Survival Loss", loss, on_step=False, on_epoch=True, prog_bar=False)
        return loss


    def validation_step(self, batch):
        t, x, a, e, weights = self.preprocess_batch(batch)
        
        loss = self.survival_model.forward(t, x, e, a)
        self.log('Val Survival Loss', loss, on_step=False, on_epoch=True, prog_bar=False)
                    
        return loss

    def test_step(self, batch):
        t, x, a, e, weights = self.preprocess_batch(batch, reorder=False)

        loglikelihood = self.survival_model.get_loglikelihood(t, x, e, a)
        
        t_eval = torch.tensor(np.concatenate([self.t_eval] * x.shape[0], 0), dtype=torch.float32)
        x_ = x.repeat_interleave(self.t_eval.size, dim=0)
        a_ = a.repeat_interleave(self.t_eval.size, dim=0)
        predictions = self.survival_model.predict(t_eval, x_, a_)

        if self.framework == "baseline":
            hazardratio = None
        else:
            hazardratio = {}
            for a_categorical in range(1, self.n_categories+1):
                hazardratio[a_categorical] = self.survival_model.get_hazardratio(t_eval, x_, a_categorical)
            
        self.test_step_outputs.append({
            "loglikelihood": loglikelihood, 
            "predictions": predictions,
            "hazardratio": hazardratio
        })

    def on_test_epoch_end(self):
        self.test_loglikelihood = torch.cat([x["loglikelihood"] for x in self.test_step_outputs])
        self.test_predictions = torch.cat([x["predictions"] for x in self.test_step_outputs])
        
        if self.framework != "baseline":
            self.test_hazardratios = {}
            for a_categorical in range(1, self.n_categories + 1):
                hazard_list = [x["hazardratio"][a_categorical] for x in self.test_step_outputs]
                self.test_hazardratios[a_categorical] = torch.cat(hazard_list)

        self.test_step_outputs.clear()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.survival_model.parameters(), lr=self.learning_rate, weight_decay=1e-4)



class DeSurvSubgroupLightning(pl.LightningModule):
    def __init__(
        self,
        input_dim,
        n_subgroups,
        hidden_dim,
        hidden_hr,
        hidden_subgroup,
        t_eval,
        learning_rate=1e-4,
        use_ipw=False
    ):
        super().__init__()
        
        self.survival_model = DeSurvSubgroup(
            input_dim, 
            n_subgroups,
            hidden_dim, 
            hidden_hr,
            hidden_subgroup
        )

        self.n_categories = 1
        self.n_subgroups = n_subgroups
        
        self.learning_rate = learning_rate
        self.t_eval = t_eval
        self.use_ipw = use_ipw
        self.test_step_outputs = []
        self.test_loglikelihood = None
        self.test_predictions = None
        self.test_hazardratios = None

    def preprocess_batch(self, batch, reorder=True):
        if len(batch) == 5:
            t, x, a, e, weights = batch
        else:
            t, x, a, e = batch
            weights = None
        
        if reorder:
            idx = torch.argsort(t)
            t, x, a, e = t[idx], x[idx], a[idx], e[idx]
            if weights is not None:
                weights = weights[idx]
        
        return t, x, a, e, weights

    def on_train_epoch_end(self):
        self.survival_model.anneal_temperature_step(
            self.current_epoch,
            self.trainer.max_epochs
        )
        self.log('Gumbel Temperature', self.survival_model._current_temperature)
        
    def training_step(self, batch):
        t, x, a, e, weights = self.preprocess_batch(batch)

        loss_per_sample = self.survival_model.get_loglikelihood(t, x, e, a)
        if self.use_ipw and weights is not None:
            loss = (weights * loss_per_sample).mean()
        else:
            loss = loss_per_sample.mean()
            
        self.log("Train Survival Loss", loss, on_step=False, on_epoch=True, prog_bar=False)
        return loss

    def validation_step(self, batch):
        t, x, a, e, weights = self.preprocess_batch(batch)
        
        loss = self.survival_model.forward(t, x, e, a)
        self.log('Val Survival Loss', loss, on_step=False, on_epoch=True, prog_bar=False)
                    
        return loss

    def test_step(self, batch):
        t, x, a, e, weights = self.preprocess_batch(batch, reorder=False)

        loglikelihood = self.survival_model.get_loglikelihood(t, x, e, a)
        
        t_eval = torch.tensor(np.concatenate([self.t_eval] * x.shape[0], 0), dtype=torch.float32)
        x_ = x.repeat_interleave(self.t_eval.size, dim=0)
        a_ = a.repeat_interleave(self.t_eval.size, dim=0)
        predictions = self.survival_model.predict(t_eval, x_, a_)

        hazardratio = {}
        for a_categorical in range(1, self.n_categories + 1):
            hazardratio[a_categorical] = self.survival_model.get_hazardratio(t_eval, x_, a_categorical)

        self.test_step_outputs.append({
            "loglikelihood": loglikelihood,
            "predictions": predictions,
            "hazardratio": hazardratio
        })

    def on_test_epoch_end(self):
        self.test_loglikelihood = torch.cat([x["loglikelihood"] for x in self.test_step_outputs])
        self.test_predictions = torch.cat([x["predictions"] for x in self.test_step_outputs])

        self.test_hazardratios = {}
        for a_categorical in range(1, self.n_categories + 1):
            hazard_list = [x["hazardratio"][a_categorical] for x in self.test_step_outputs]
            self.test_hazardratios[a_categorical] = torch.cat(hazard_list)

        self.test_step_outputs.clear()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.survival_model.parameters(), lr=self.learning_rate, weight_decay=1e-4)


class DeepSurvLightning(pl.LightningModule):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        t_eval,
        learning_rate=1e-4,
    ):
        super().__init__()
        
        self.survival_model = DeepSurv(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
        )
        
        self.learning_rate = learning_rate
        self.t_eval = t_eval
        
        self.test_step_outputs = []
        self.test_loglikelihood = None
        self.test_predictions = None
        self.test_hazardratios = None
        
    def preprocess_batch(self, batch, reorder=True):
        if len(batch) == 5:
            t, x, a, e, weights = batch
        else:
            t, x, a, e = batch
            weights = None
        
        if reorder:
            idx = torch.argsort(t)
            t, x, a, e = t[idx], x[idx], a[idx], e[idx]
            if weights is not None:
                weights = weights[idx]
        
        return t, x, a, e, weights
    
    def training_step(self, batch):
        t, x, a, e, weights = self.preprocess_batch(batch)
        
        loss = self.survival_model.forward(t, x, e, a)
        
        self.log("Train Survival Loss", loss, on_step=False, on_epoch=True, prog_bar=False)
        
        return loss
    
    def validation_step(self, batch):
        t, x, a, e, weights = self.preprocess_batch(batch)
        
        loss = self.survival_model.forward(t, x, e, a)
        self.log('Val Survival Loss', loss, on_step=False, on_epoch=True, prog_bar=False)
        
        return loss
    
    def on_test_start(self):
        """Compute baseline hazard before testing"""
        # We need to compute baseline hazard on training data
        # This should be set from outside before calling test
        pass
    
    def test_step(self, batch):
        t, x, a, e, weights = self.preprocess_batch(batch, reorder=False)
        
        loglikelihood = self.survival_model.get_loglikelihood(t, x, e, a)
        
        # Predictions at evaluation times
        t_eval = torch.tensor(np.concatenate([self.t_eval] * x.shape[0], 0), dtype=torch.float32)
        x_ = x.repeat_interleave(self.t_eval.size, dim=0)
        a_ = a.repeat_interleave(self.t_eval.size, dim=0)
        
        predictions = self.survival_model.predict(t_eval, x_, a_)
        
        # Hazard ratios for treatment vs control
        hazardratio_per_individual = self.survival_model.get_hazardratio(None, x)
        hazardratio = hazardratio_per_individual.repeat_interleave(self.t_eval.size, dim=0)
        
        self.test_step_outputs.append({
            "loglikelihood": loglikelihood,
            "predictions": predictions,
            "hazardratio": hazardratio
        })
    
    def on_test_epoch_end(self):
        self.test_loglikelihood = torch.cat([x["loglikelihood"] for x in self.test_step_outputs])
        self.test_predictions = torch.cat([x["predictions"] for x in self.test_step_outputs])
        self.test_hazardratios = {1: torch.cat([x["hazardratio"] for x in self.test_step_outputs])}
        
        self.test_step_outputs.clear()
    
    def configure_optimizers(self):
        return torch.optim.AdamW(self.survival_model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        