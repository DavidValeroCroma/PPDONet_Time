"""Inference architecture matching the three released PyTorch state dicts."""

import torch
from torch import nn
from torch.nn import functional as functional


class Stan(nn.Module):
    """Self-scalable tanh with one learned slope shared across an MLP."""

    def __init__(self, beta, positive_beta):
        super().__init__()
        self._beta = nn.Parameter(torch.tensor(beta, dtype=torch.float32))
        self.positive_beta = positive_beta

    def forward(self, values):
        beta = self._beta
        if self.positive_beta:
            beta = functional.softplus(beta)
        return torch.tanh(values) * (1.0 + beta * values)


class Mlp(nn.Module):
    """Dense network with STAN on every hidden layer."""

    def __init__(self, sizes, beta, positive_beta):
        super().__init__()
        self.act = Stan(beta, positive_beta)
        self.layers = nn.ModuleList(
            nn.Linear(left, right) for left, right in zip(sizes, sizes[1:])
        )

    def forward(self, values):
        for layer in self.layers[:-1]:
            values = self.act(layer(values))
        return self.layers[-1](values)


class TriDeepONet(nn.Module):
    """Combine disk parameters and space-time coordinates pointwise."""

    def __init__(
        self, act, stan_beta, stan_positive_beta, latent_dim,
        branch_hidden_dim, trunk_hidden_dim, z_hidden_dim,
    ):
        super().__init__()
        if act != "stan":
            raise ValueError(f"Unsupported checkpoint activation: {act}")
        activation = (stan_beta, stan_positive_beta)
        self.branch_net = Mlp(
            [3] + [branch_hidden_dim] * 5 + [latent_dim], *activation
        )
        self.trunk_net = Mlp(
            [4] + [trunk_hidden_dim] * 5 + [latent_dim], *activation
        )
        self.z_net = Mlp([latent_dim, z_hidden_dim, 1], *activation)

    def forward(self, branch_features, coordinates):
        """Evaluate one disk, reusing its branch features across chunks."""
        trunk_features = self.trunk_net(coordinates)
        return self.z_net(branch_features * trunk_features).squeeze(-1)
