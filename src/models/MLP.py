import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, EarlyStopping


class MLP(nn.Module):
    """Multi-Layer Perceptron with Dynamic Hidden Layers and Bottleneck Access"""

    def __init__(self, input_dim, hidden_dim, output_dim, output_activation, dropout_prob=0.2):
        super().__init__()
        layers = []
        for lyr in range(len(hidden_dim)):
            layers.append(nn.Linear(input_dim, hidden_dim[lyr]))
            layers.append(nn.ReLU())
            if dropout_prob > 0.0:
                layers.append(nn.Dropout(p=dropout_prob))
            input_dim = hidden_dim[lyr]

        self.bottleneck = nn.Sequential(*layers)
        self.output_layer = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            output_activation
        )

    def forward(self, x):
        features = self.bottleneck(x)
        output = self.output_layer(features)
        return output

    def extract_bottleneck(self, x):
        """Returns the activations before the final output layer"""
        return self.bottleneck(x)


class LowRankHR(nn.Module):
    def __init__(self, x_dim, hidden_time, hidden_cov, K):
        super().__init__()
        self.K = K
        self.constant_only = False

        # time_net: t -> f(t) in R^K
        layers = []
        in_size = 1
        for h in hidden_time:
            layers += [nn.Linear(in_size, h), nn.ReLU()]
            in_size = h
        layers += [nn.Linear(in_size, K)]
        self.time_net = nn.Sequential(*layers)

        # cov_net: x -> g(x) in R^K
        layers = []
        in_size = x_dim
        for h in hidden_cov:
            layers += [nn.Linear(in_size, h), nn.ReLU()]
            in_size = h
        layers += [nn.Linear(in_size, K)]
        self.cov_net = nn.Sequential(*layers)

        self.f0 = nn.Parameter(torch.zeros(K))  # starts at 0 => HR ~ 1

    def forward(self, z):
        t = z[:, :1]       # (B,1)
        x = z[:, 1:]       # (B,x_dim)

        if self.constant_only:
            f = self.f0.unsqueeze(0).expand(t.size(0), -1)    # (B,K), constant in t
        else:
            f = self.time_net(t)                              # (B,K)

        g = self.cov_net(x)                                   # (B,K)
        log_phi = torch.sum(f * g, dim=1, keepdim=True)       # (B,1)
        phi = torch.exp(log_phi)
        return phi

    def warm_start_time_net_from_f0(self):
        """Make time_net approximately constant at the start of time-varying stage."""
        # Only works cleanly if last layer is Linear(..., K)
        last = self.time_net[-1]
        if isinstance(last, nn.Linear) and last.out_features == self.K:
            with torch.no_grad():
                last.bias.copy_(self.f0)
                last.weight.zero_()


class SubgroupAssignment(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_subgroups, dropout_prob=0.0):
        super().__init__()
        self.n_subgroups = n_subgroups
        self.network = MLP(input_dim, hidden_dim, n_subgroups, nn.Identity(), dropout_prob)

    def forward(self, x, temperature=1.0, training=True):
        logits = self.network(x)
        if training:
            return F.gumbel_softmax(logits, tau=temperature, hard=True, dim=-1)
        else:
            indices = torch.argmax(logits, dim=-1)
            return F.one_hot(indices, num_classes=self.n_subgroups).float()

    def get_indices(self, x):
        logits = self.network(x)
        return torch.argmax(logits, dim=-1) 
