from src.models.MLP import *
import numpy as np
import torch
import torch.nn as nn


class DeSurv(nn.Module):
    """
    Deep Survival Model with Treatment-Aware Extensions
    - Original paper implementation: https://github.com/djdanks/DeSurv/blob/main/src/classes.py
    """
    def __init__(
        self, 
        input_dim, 
        hidden_dim, 
        framework,
        hidden_hr,
        hidden_time,
        hidden_cov,
        K,
        n_categories=1, 
        n=15, 
        dropout_prob=0
    ):
        super().__init__()

        self.framework = framework
        self.n_categories = n_categories

        # Neural networks
        self.basehazard = MLP(input_dim + 1, hidden_dim, 1, nn.Softplus(), dropout_prob)

        if framework == 'factorize':
            self.hazardratio_nets = nn.ModuleList([
                LowRankHR(input_dim, hidden_time, hidden_cov, K)
                for _ in range(n_categories)
            ])
            self._initialize_hr_networks()

        # Gauss-Legendre quadrature
        self.n = n
        u, w = np.polynomial.legendre.leggauss(n)
        self.u = nn.Parameter(torch.tensor(u, dtype=torch.float32)[None, :], requires_grad=False)
        self.w = nn.Parameter(torch.tensor(w, dtype=torch.float32)[None, :], requires_grad=False)


    def _initialize_hr_networks(self):
        """Initialize HR networks to output HR ≈ 1.0"""
        for i, hr_net in enumerate(self.hazardratio_nets):
            K = hr_net.K
            scale = 0.2 / np.sqrt(K)  # Adjust for rank
            
            if hasattr(hr_net.time_net, '__getitem__'):
                final_time = hr_net.time_net[-1]
                if isinstance(final_time, nn.Linear):
                    nn.init.normal_(final_time.weight, mean=0.0, std=scale)
                    nn.init.zeros_(final_time.bias)
            
            if hasattr(hr_net.cov_net, '__getitem__'):
                final_cov = hr_net.cov_net[-1]
                if isinstance(final_cov, nn.Linear):
                    nn.init.normal_(final_cov.weight, mean=0.0, std=scale)
                    nn.init.zeros_(final_cov.bias)

    def hazard_fx(self, t, x, a, detach_baseline=False):
        z = torch.cat((t, x), dim=1)
        if detach_baseline:
            with torch.no_grad():
                basehazard = self.basehazard(z)
        else:
            basehazard = self.basehazard(z)

        if self.framework == 'baseline':
            return basehazard
        elif self.framework == 'factorize':
            ratio = self.get_hazardratio(t, x, a)
            return basehazard * ratio
    
    def get_hazardratio(self, t, x, a):
        if t.dim() == 1: t = t.unsqueeze(1)
        if isinstance(a, int):
            a = torch.full((t.size(0), 1), a, device=t.device, dtype=torch.long)
        elif a.dim() == 1:
            a = a.unsqueeze(1)

        z = torch.cat((t, x), dim=1)

        if self.framework == 'factorize':
            hazardratio_k = torch.ones(t.shape[0], 1)
            for i in range(self.n_categories + 1):
                idx = (a.squeeze(-1) == i)
                if idx.any():
                    if i == 0:
                        hazardratio_k[idx] = torch.ones_like(t[idx])
                    else:
                        hazardratio_k[idx] = self.hazardratio_nets[i-1](z[idx])
            return hazardratio_k

    def predict(self, t, x, a, detach_baseline=False):
        if t.dim() == 1:
            t = t.unsqueeze(1)
        if torch.any(t > 1):
            raise ValueError("Time values must be in [0, 1]")
    
        tau = torch.matmul(t / 2, 1 + self.u)
        tau_flat = tau.flatten().unsqueeze(1)
        x_repped = x.repeat_interleave(self.n, dim=0)
        a_repped = a.repeat_interleave(self.n).unsqueeze(1) 
    
        f = self.hazard_fx(tau_flat, x_repped, a_repped, detach_baseline).reshape(*tau.shape, 1)
        integral = (t / 2) * (self.w.unsqueeze(2) * f).sum(dim=1)
    
        return 1 - torch.exp(-integral)
    
    def get_loglikelihood(self, t, x, e, a, detach_baseline=False):
        t = t.unsqueeze(1)
        a = a.unsqueeze(1)
        eps = 1e-10
        log_likelihoods = torch.zeros(t.size(0), device=t.device)
        cdf = self.predict(t, x, a, detach_baseline).squeeze(-1)
    
        ids_censored = torch.where(e == 0)[0]
        if ids_censored.numel() > 0:
            log_likelihoods[ids_censored] = torch.log(1 - cdf[ids_censored] + eps)
    
        ids_event = torch.where(e == 1)[0]
        if ids_event.numel() > 0:
            log_likelihoods[ids_event] = (
                torch.log(1 - cdf[ids_event] + eps) +
                torch.log(self.hazard_fx(t[ids_event], x[ids_event], a[ids_event], detach_baseline).squeeze(-1) + eps)
            )
    
        return -log_likelihoods
        
    def forward(self, t, x, e, a, reduction="mean", detach_baseline=False):
        log_likelihood = self.get_loglikelihood(t, x, e, a, detach_baseline)
    
        if reduction == "mean":
            return log_likelihood.mean()
        elif reduction == "sum":
            return log_likelihood.sum()
        else:
            raise ValueError(f"Invalid reduction type: '{reduction}'. Choose from 'mean' or 'sum'.")


class DeSurvSubgroup(nn.Module):
    """
    Deep Survival Model with Treatment-Aware Extensions
    - Original paper implementation: https://github.com/djdanks/DeSurv/blob/main/src/classes.py
    """
    def __init__(
        self, 
        input_dim,
        n_subgroups,
        hidden_dim, 
        hidden_hr,
        hidden_subgroup=[32, 16],
        gumbel_temperature=1.0,
        n=15, 
        dropout_prob=0,

    ):
        super().__init__()

        self.n_categories = 1
        self.n_subgroups = n_subgroups
        self.gumbel_temperature = gumbel_temperature
        self._current_temperature = gumbel_temperature

        # Neural networks
        self.basehazard = MLP(input_dim + 1, hidden_dim, 1, nn.Softplus(), dropout_prob)
        self.subgroup_net = SubgroupAssignment(input_dim, hidden_subgroup, n_subgroups)

        # One hazard ratio network per subgroup
        self.hazardratio_nets = nn.ModuleList([
            MLP(1, hidden_hr, 1, nn.Softplus(), dropout_prob)
            for _ in range(n_subgroups)
        ])

        self._initialize_hr_networks()

        # Gauss-Legendre quadrature
        self.n = n
        u, w = np.polynomial.legendre.leggauss(n)
        self.u = nn.Parameter(torch.tensor(u, dtype=torch.float32)[None, :], requires_grad=False)
        self.w = nn.Parameter(torch.tensor(w, dtype=torch.float32)[None, :], requires_grad=False)

    def anneal_temperature_step(self, epoch, total_epochs, min_temp=0.2):
        self._current_temperature = max(
            min_temp,
            self.gumbel_temperature * (1.0 - (epoch / total_epochs))**2
        )

    def _get_subgroup_probs(self, x):
        return self.subgroup_net(x, temperature=self._current_temperature, training=self.training)

    def _initialize_hr_networks(self):
        for i, hr_net in enumerate(self.hazardratio_nets):
            final_layer = hr_net.output_layer[0]
            
            # Small random weights (allows networks to diverge)
            nn.init.normal_(final_layer.weight, mean=0.0, std=0.1)
            
            # Random bias around 0.54, with small perturbation per subgroup
            # Softplus(0.54) ≈ 1.0
            # Add noise so each subgroup starts slightly different
            base_bias = 0.54
            noise = torch.randn(final_layer.out_features) * 0.2  # ±0.1 variation
            nn.init.constant_(final_layer.bias, base_bias)
            final_layer.bias.data += noise

    def get_hazardratio(self, t, x, a, subgroup_probs=None):
        if t.dim() == 1: t = t.unsqueeze(1)
        if isinstance(a, int):
            a = torch.full((t.size(0), 1), a, device=t.device, dtype=torch.long)
        elif a.dim() == 1:
            a = a.unsqueeze(1)

        hazardratio = torch.ones(t.shape[0], 1)
        idx = (a.squeeze(-1) == 1)
        if idx.any():
            if subgroup_probs is None:
                subgroup_probs = self._get_subgroup_probs(x)

            hr_all = torch.cat([
                self.hazardratio_nets[k](t)
                for k in range(self.n_subgroups)
            ], dim=1)

            hr_treated = (subgroup_probs * hr_all).sum(dim=1, keepdim=True)
            hazardratio[idx] = hr_treated[idx]

        return hazardratio
            
    def hazard_fx(self, t, x, a, detach_baseline=False, subgroup_probs=None):
        z = torch.cat((t, x), dim=1)
        if detach_baseline:
            with torch.no_grad():
                basehazard = self.basehazard(z)
        else:
            basehazard = self.basehazard(z)
        ratio = self.get_hazardratio(t, x, a, subgroup_probs)
        return basehazard * ratio

    def predict(self, t, x, a, detach_baseline=False, subgroup_probs=None):
        if t.dim() == 1:
            t = t.unsqueeze(1)
        if torch.any(t > 1):
            raise ValueError("Time values must be in [0, 1]")

        # Compute subgroup assignment once
        if subgroup_probs is None:
            subgroup_probs = self._get_subgroup_probs(x)
        subgroup_probs_repped = (
            subgroup_probs.repeat_interleave(self.n, dim=0)
            if subgroup_probs is not None else None
        )
            
        tau = torch.matmul(t / 2, 1 + self.u)
        tau_flat = tau.flatten().unsqueeze(1)
        x_repped = x.repeat_interleave(self.n, dim=0)
        a_repped = a.repeat_interleave(self.n).unsqueeze(1) 
    
        f = self.hazard_fx(tau_flat, x_repped, a_repped, detach_baseline, subgroup_probs_repped).reshape(*tau.shape, 1)
        integral = (t / 2) * (self.w.unsqueeze(2) * f).sum(dim=1)
    
        return 1 - torch.exp(-integral)
    
    def get_loglikelihood(self, t, x, e, a, detach_baseline=False):
        t = t.unsqueeze(1)
        a = a.unsqueeze(1)
        eps = 1e-10

        # Compute subgroup assignment once if using subgroups
        subgroup_probs = self._get_subgroup_probs(x)
        
        log_likelihoods = torch.zeros(t.size(0), device=t.device)
        cdf = self.predict(t, x, a, detach_baseline, subgroup_probs).squeeze(-1)
    
        ids_censored = torch.where(e == 0)[0]
        if ids_censored.numel() > 0:
            log_likelihoods[ids_censored] = torch.log(1 - cdf[ids_censored] + eps)
    
        ids_event = torch.where(e == 1)[0]
        if ids_event.numel() > 0:
            log_likelihoods[ids_event] = (
                torch.log(1 - cdf[ids_event] + eps) +
                torch.log(self.hazard_fx(
                    t[ids_event], 
                    x[ids_event], 
                    a[ids_event], 
                    detach_baseline,
                    subgroup_probs[ids_event]
                ).squeeze(-1) + eps)
            )
    
        return -log_likelihoods
        
    def forward(self, t, x, e, a, reduction="mean", detach_baseline=False):
        log_likelihood = self.get_loglikelihood(t, x, e, a, detach_baseline)
    
        if reduction == "mean":
            return log_likelihood.mean()
        elif reduction == "sum":
            return log_likelihood.sum()
        else:
            raise ValueError(f"Invalid reduction type: '{reduction}'. Choose from 'mean' or 'sum'.")

