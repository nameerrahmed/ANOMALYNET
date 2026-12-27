"""MODEL: One-Class SVM
Learns from: normal traffic only (unsupervised)

Idea: draw a tight boundary around normal traffic. Everything outside the boundary is unusual.
"""
from __future__ import annotations

import numpy as np
from sklearn.svm import OneClassSVM

from .shared.model_info import ModelInfo


class LogOneClassSVM(OneClassSVM):
    """One-Class SVM on a log scale. Without it, all strong anomalies would share the score 0."""

    def score_samples(self, X):
        return np.log(np.maximum(super().score_samples(X), 1e-300))


def build():
    return LogOneClassSVM(nu=0.02, gamma="scale")  # nu: about 2 % of normal rows may fall outside


INFO = ModelInfo(
    label="One-Class SVM",
    kind="unsupervised",
    about="Draws a tight boundary around normal traffic.",
    build=build,
    max_rows=4_000,  # training time grows quickly with the number of rows
)
