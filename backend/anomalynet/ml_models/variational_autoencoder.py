"""MODEL: Variational Autoencoder (PyTorch)
Learns from: normal traffic only (unsupervised)

Idea: like the autoencoder, but each row is squeezed into 8 numbers with some random noise added.
The noise forces the network to learn the general shape of normal traffic instead of single rows.
Unusual rows are rebuilt badly.
The training loop is in shared/pytorch_base.py.
"""
from __future__ import annotations

import torch

from .shared.model_info import ModelInfo
from .shared.pytorch_base import CLIP, PyTorchModel, make_layers


class VariationalAutoencoder(PyTorchModel):
    def build(self, X, y):
        features = X.shape[1]
        self.encoder = make_layers(features, 48, 16)  # 16 outputs = 8 means and 8 spreads
        self.decoder = make_layers(8, 48, features)

    def loss(self, X, y):
        mean, spread = self.encoder(X).chunk(2, dim=1)
        code = mean + torch.randn_like(mean) * (spread / 2).exp()  # add the noise
        rebuild_error = ((X - self.decoder(code)) ** 2).sum(1).mean()
        # KL divergence: keeps the 8 numbers close to a standard normal distribution.
        kl_divergence = -0.5 * (1 + spread - mean ** 2 - spread.exp()).sum(1).mean()
        return rebuild_error + 0.1 * kl_divergence

    def distance(self, X):
        mean, _ = self.encoder(X.clamp(-CLIP, CLIP)).chunk(2, dim=1)  # no noise when scoring
        return ((X - self.decoder(mean)) ** 2).mean(1).sqrt()


INFO = ModelInfo(
    label="Variational Autoencoder",
    kind="unsupervised",
    about="A PyTorch network that squeezes traffic into 8 noisy numbers and rebuilds it. Unusual traffic is rebuilt badly.",
    build=VariationalAutoencoder,
)
