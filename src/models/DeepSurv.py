from src.models.MLP import *
import numpy as np
import torch
import torch.nn as nn


class DeepSurv(nn.Module):
    """
    Deep Survival Model using Cox Proportional Hazards (S-learner)
    Based on: https://github.com/jaredleekatzman/DeepSurv
    """
    def __init__(self, input_dim, hidden_dim, dropout_prob=0.0):
        super().__init__()
        
        # Network takes covariates + treatment as input
        self.risk_net = MLP(input_dim + 1, hidden_dim, 1, nn.Identity(), dropout_prob)
        
        # Baseline hazard will be estimated using Breslow estimator
        self.baseline_hazard = None
        self.baseline_cumulative_hazard = None
        self.unique_times = None
        
    def risk_score(self, x, a):
        """
        Compute risk score (log partial hazard)
        """
        if a.dim() == 1:
            a = a.unsqueeze(1)
        
        # Concatenate treatment to covariates
        x_with_treatment = torch.cat([x, a.float()], dim=1)
        
        return self.risk_net(x_with_treatment)
    
    def _compute_baseline_hazard(self, t, x, e, a):
        """Compute Breslow baseline hazard estimator"""
        with torch.no_grad():
            risk_scores = self.risk_score(x, a).squeeze()
            risk = torch.exp(risk_scores)
            
            # Sort by time
            sorted_idx = torch.argsort(t)
            t_sorted = t[sorted_idx]
            e_sorted = e[sorted_idx]
            risk_sorted = risk[sorted_idx]
            
            # Unique event times
            unique_times = t_sorted[e_sorted == 1].unique()
            
            if len(unique_times) == 0:
                raise ValueError("No events found in data - cannot compute baseline hazard")
            
            baseline_hazard = torch.zeros_like(unique_times)
            
            for i, time in enumerate(unique_times):
                # Number of events at this time
                events_at_time = ((t_sorted == time) & (e_sorted == 1)).sum().float()
                
                # Risk set: all subjects with t >= time
                at_risk = (t_sorted >= time).float()
                risk_set_sum = (at_risk * risk_sorted).sum()
                
                baseline_hazard[i] = events_at_time / (risk_set_sum + 1e-10)
            
            # Compute cumulative baseline hazard
            cumulative_baseline_hazard = torch.cumsum(baseline_hazard, dim=0)
            
            self.baseline_hazard = baseline_hazard.cpu().numpy()
            self.baseline_cumulative_hazard = cumulative_baseline_hazard.cpu().numpy()
            self.unique_times = unique_times.cpu().numpy()
    
    def predict(self, t, x, a):
        """
        Predict CDF: F(t|x,a) = 1 - S(t|x,a)
        """
        if self.baseline_cumulative_hazard is None:
            raise ValueError("Must fit baseline hazard first using _compute_baseline_hazard")
        
        risk_scores = self.risk_score(x, a).squeeze()
        risk = torch.exp(risk_scores)
        
        # Interpolate baseline cumulative hazard at requested times
        t_np = t.detach().cpu().numpy() if torch.is_tensor(t) else t
        
        if t_np.ndim == 0:
            t_np = np.array([t_np])
        
        # Linear interpolation
        cumulative_hazard_at_t = np.interp(
            t_np.flatten(), 
            self.unique_times, 
            self.baseline_cumulative_hazard,
            left=0.0,
            right=self.baseline_cumulative_hazard[-1]
        )
        
        cumulative_hazard_at_t = torch.tensor(
            cumulative_hazard_at_t, 
            dtype=torch.float32, 
            device=risk.device
        )
        
        # S(t|x,a) = exp(-H0(t) * exp(risk_score(x,a)))
        survival = torch.exp(-cumulative_hazard_at_t * risk)
        cdf = 1 - survival
        return cdf.unsqueeze(1) if cdf.dim() == 1 else cdf
    
    def get_hazardratio(self, t, x, a=None):
        """
        Compute hazard ratio for treated (a=1) vs control (a=0)
        """
        # Risk score for treated (a=1)
        a_treated = torch.ones((x.size(0), 1), device=x.device, dtype=torch.float32)
        risk_treated = self.risk_score(x, a_treated)
        
        # Risk score for control (a=0)
        a_control = torch.zeros((x.size(0), 1), device=x.device, dtype=torch.float32)
        risk_control = self.risk_score(x, a_control)
        
        # Hazard ratio: HR = exp(risk_treated - risk_control)
        hr = torch.exp(risk_treated - risk_control)
        
        return hr
    
    def get_loglikelihood(self, t, x, e, a, eps=1e-10):
        """
        Compute Cox partial log-likelihood
        """
        risk_scores = self.risk_score(x, a).squeeze()
        
        # Sort by time (descending for easier risk set computation)
        sorted_idx = torch.argsort(t, descending=True)
        t_sorted = t[sorted_idx]
        e_sorted = e[sorted_idx]
        risk_scores_sorted = risk_scores[sorted_idx]
        
        # Cumulative sum of exp(risk_scores) from bottom to top
        # This gives us the risk set sum for each individual
        exp_risk_scores = torch.exp(risk_scores_sorted)
        risk_set_sum = torch.cumsum(exp_risk_scores, dim=0)
        
        # Log-likelihood for events only
        log_risk_set = torch.log(risk_set_sum + eps)
        log_likelihood = (risk_scores_sorted - log_risk_set) * e_sorted
        
        # Unsort to match original order
        original_order = torch.argsort(sorted_idx)
        log_likelihood = log_likelihood[original_order]
        
        # Return negative log-likelihood per sample
        return -log_likelihood
    
    def forward(self, t, x, e, a, reduction="mean"):
        """
        Compute negative Cox partial log-likelihood loss
        """
        log_likelihood = self.get_loglikelihood(t, x, e, a)
        
        # Only consider events for the loss
        loss = log_likelihood[e == 1]
        
        if reduction == "mean":
            return loss.mean() if loss.numel() > 0 else torch.tensor(0.0, device=x.device)
        elif reduction == "sum":
            return loss.sum()
        else:
            raise ValueError(f"Invalid reduction type: '{reduction}'. Choose from 'mean' or 'sum'.")
