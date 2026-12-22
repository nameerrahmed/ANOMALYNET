"""Neural networks in PyTorch, with the same fit / score_samples interface as scikit-learn models.

Input is the scaled feature row: 0 is typical, beyond about 2.6 is rare. score_samples is high for normal rows.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

SEED = 7
CLIP = 6.0  # extreme training rows would dominate the loss


def _layers(*sizes, bias=True):
    """Linear layers with an activation between them."""
    out = []
    for a, b in zip(sizes, sizes[1:]):
        out += [nn.Linear(a, b, bias=bias), nn.LeakyReLU(0.1)]
    return nn.Sequential(*out[:-1])


def _tensor(X):
    return torch.as_tensor(np.asarray(X), dtype=torch.float32)


class Net:
    """Shared training loop. A model defines build(), loss() and distance()."""
    steps, batch, rate = 500, 256, 3e-3

    def fit(self, X, y=None):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)  # the same data always gives the same model
            X = _tensor(X).clamp(-CLIP, CLIP)
            y = None if y is None else _tensor(y)
            self.build(X, y)
            params = [p for m in vars(self).values() if isinstance(m, nn.Module) for p in m.parameters()]
            optimizer = torch.optim.AdamW(params, self.rate, weight_decay=1e-3)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.steps)
            for _ in range(self.steps):
                pick = torch.randint(len(X), (self.batch,))
                loss = self.loss(X[pick], None if y is None else y[pick])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                schedule.step()
        return self

    def score_samples(self, X):
        with torch.inference_mode():
            return -self.distance(_tensor(X)).double().numpy()


class DeepClassifier(Net):
    """Supervised: three layers that learn to tell labeled attacks from normal traffic."""

    def build(self, X, y):
        self.net = _layers(X.shape[1], 64, 32, 1)
        # Attacks are rarer than normal rows, so each one counts more.
        self.weight = (len(y) - y.sum()) / y.sum().clamp(min=1)

    def loss(self, X, y):
        noisy = X + 0.1 * torch.randn_like(X)  # keeps it from memorizing single rows
        return nn.functional.binary_cross_entropy_with_logits(self.net(noisy)[:, 0], y, pos_weight=self.weight)

    def distance(self, X):
        return self.net(X.clamp(-30, 30))[:, 0]


class VariationalAutoencoder(Net):
    """Unsupervised: squeezes a row into 8 noisy numbers and rebuilds it. Unusual rows are rebuilt badly."""

    def build(self, X, y):
        n = X.shape[1]
        self.encoder, self.decoder = _layers(n, 48, 16), _layers(8, 48, n)

    def loss(self, X, y):
        mean, spread = self.encoder(X).chunk(2, dim=1)
        code = mean + torch.randn_like(mean) * (spread / 2).exp()
        rebuilt = ((X - self.decoder(code)) ** 2).sum(1).mean()
        tidy = -0.5 * (1 + spread - mean ** 2 - spread.exp()).sum(1).mean()
        return rebuilt + 0.1 * tidy

    def distance(self, X):
        mean, _ = self.encoder(X.clamp(-CLIP, CLIP)).chunk(2, dim=1)
        return ((X - self.decoder(mean)) ** 2).mean(1).sqrt()


class DeepSVDD(Net):
    """Unsupervised: learns to map normal rows close to one point. Unusual rows land far away."""

    def build(self, X, y):
        # Without bias terms the network cannot cheat by mapping everything to the same point.
        self.net = _layers(X.shape[1], 64, 32, 16, bias=False)
        with torch.no_grad():
            centre = self.net(X).mean(0)
        self.centre = torch.where(centre.abs() < 0.1, torch.where(centre < 0, -0.1, 0.1), centre)

    def loss(self, X, y):
        return ((self.net(X) - self.centre) ** 2).sum(1).mean()

    def distance(self, X):
        return ((self.net(X) - self.centre) ** 2).sum(1).sqrt()
