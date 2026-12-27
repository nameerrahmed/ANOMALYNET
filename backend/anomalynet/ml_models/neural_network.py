"""MODEL: Neural Network (PyTorch)
Learns from: normal traffic and labeled attacks (supervised)

Idea: three layers of artificial neurons learn to tell labeled attacks from normal traffic.
The training loop is in shared/pytorch_base.py.
"""
from __future__ import annotations

import torch
from torch import nn

from .shared.model_info import ModelInfo
from .shared.pytorch_base import PyTorchModel, make_layers


class DeepClassifier(PyTorchModel):
    def build(self, X, y):
        self.net = make_layers(X.shape[1], 64, 32, 1)
        # Attacks are rarer than normal rows, so each one counts more.
        self.attack_weight = (len(y) - y.sum()) / y.sum().clamp(min=1)

    def loss(self, X, y):
        noisy = X + 0.1 * torch.randn_like(X)  # keeps it from memorizing single rows
        return nn.functional.binary_cross_entropy_with_logits(
            self.net(noisy)[:, 0], y, pos_weight=self.attack_weight)

    def distance(self, X):
        return self.net(X.clamp(-30, 30))[:, 0]  # high = looks like an attack


INFO = ModelInfo(
    label="Neural Network",
    kind="supervised",
    about="A PyTorch network with three layers that learns from labeled attacks.",
    build=DeepClassifier,
    max_rows=30_000,
)
