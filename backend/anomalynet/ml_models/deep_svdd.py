"""MODEL: Deep SVDD (PyTorch)
Learns from: normal traffic only (unsupervised)

Idea: a network learns to move all normal rows close to one centre point. Unusual rows land far away,
and that distance is the score.
The training loop is in shared/pytorch_base.py.
"""
from __future__ import annotations

import torch

from .shared.model_info import ModelInfo
from .shared.pytorch_base import PyTorchModel, make_layers


class DeepSVDD(PyTorchModel):
    def build(self, X, y):
        # Without bias terms the network cannot cheat by mapping everything to the same point.
        self.net = make_layers(X.shape[1], 64, 32, 16, bias=False)
        with torch.no_grad():
            centre = self.net(X).mean(0)
        # Keep the centre away from 0, which would be too easy to reach.
        self.centre = torch.where(centre.abs() < 0.1, torch.where(centre < 0, -0.1, 0.1), centre)

    def loss(self, X, y):
        return ((self.net(X) - self.centre) ** 2).sum(1).mean()

    def distance(self, X):
        return ((self.net(X) - self.centre) ** 2).sum(1).sqrt()


INFO = ModelInfo(
    label="Deep SVDD",
    kind="unsupervised",
    about="A PyTorch network that learns to map normal traffic close to one point. Unusual traffic lands far away.",
    build=DeepSVDD,
)
