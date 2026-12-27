"""MODEL: Autoencoder
Learns from: normal traffic only (unsupervised)

Idea: a neural network with a narrow middle learns to copy normal rows from input to output.
It never learned to copy attacks, so it copies them badly. A large copying error = unusual.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from .shared.model_info import SEED, ModelInfo


class Autoencoder:
    def fit(self, X):
        features = X.shape[1]
        wide, narrow = max(8, features), max(3, features // 3)
        self.net = MLPRegressor(hidden_layer_sizes=(wide, narrow, wide), activation="tanh", alpha=1e-3,
                                max_iter=80, early_stopping=True, random_state=SEED)
        X = np.clip(X, -6, 6)  # extreme rows would dominate the squared error
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # stopping at max_iter is intended
            self.net.fit(X, X)  # the target is the input itself
        return self

    def score_samples(self, X):
        rebuilt = self.net.predict(np.clip(X, -6, 6))
        return -np.sqrt(((X - rebuilt) ** 2).mean(axis=1))


INFO = ModelInfo(
    label="Autoencoder",
    kind="unsupervised",
    about="A small neural network that learns to rebuild normal traffic and fails on the rest.",
    build=Autoencoder,
)
