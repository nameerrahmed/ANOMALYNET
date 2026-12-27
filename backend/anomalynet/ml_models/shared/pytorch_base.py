"""The training loop shared by the three PyTorch models:
neural_network.py, variational_autoencoder.py and deep_svdd.py.

Input is the scaled feature row: 0 is typical, beyond about 2.6 is rare.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .model_info import SEED

CLIP = 6.0  # extreme training rows would dominate the loss


def make_layers(*sizes, bias=True):
    """Linear layers with an activation between them. make_layers(39, 64, 1) gives 39 -> 64 -> 1."""
    layers = []
    for inputs, outputs in zip(sizes, sizes[1:]):
        layers += [nn.Linear(inputs, outputs, bias=bias), nn.LeakyReLU(0.1)]
    return nn.Sequential(*layers[:-1])  # no activation after the last layer


def to_tensor(X):
    return torch.as_tensor(np.asarray(X), dtype=torch.float32)


class PyTorchModel:
    """A model fills in three methods:

    build(X, y)    create the network
    loss(X, y)     the error that training makes smaller
    distance(X)    how unusual each row is, higher = more unusual
    """
    steps, batch_size, learning_rate = 500, 256, 3e-3

    def fit(self, X, y=None):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)  # the same data always gives the same model
            X = to_tensor(X).clamp(-CLIP, CLIP)
            y = None if y is None else to_tensor(y)
            self.build(X, y)

            networks = [part for part in vars(self).values() if isinstance(part, nn.Module)]
            weights = [w for network in networks for w in network.parameters()]
            optimizer = torch.optim.AdamW(weights, self.learning_rate, weight_decay=1e-3)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.steps)

            for _ in range(self.steps):
                pick = torch.randint(len(X), (self.batch_size,))  # a random batch of rows
                loss = self.loss(X[pick], None if y is None else y[pick])
                optimizer.zero_grad()
                loss.backward()   # find out how each weight changes the error
                optimizer.step()  # move the weights a little to make it smaller
                schedule.step()   # take smaller steps towards the end
        return self

    def score_samples(self, X):
        """High for normal rows, as in scikit-learn."""
        with torch.inference_mode():
            return -self.distance(to_tensor(X)).double().numpy()
