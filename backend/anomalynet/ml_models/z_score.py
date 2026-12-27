"""MODEL: Z-score baseline
Learns from: normal traffic only (unsupervised)

Idea: look only at the single feature that is furthest from normal. No real learning happens here:
the scaler (shared/scoring.py) already measured how far each value is from typical.
It is the simple method that the other models have to beat.
"""
from __future__ import annotations

import numpy as np

from .shared.model_info import ModelInfo


class ZScore:
    def fit(self, X):
        return self  # nothing to learn

    def score_samples(self, X):
        return -np.abs(X).max(axis=1)


INFO = ModelInfo(
    label="Z-score baseline",
    kind="unsupervised",
    about="Flags the single most unusual feature. The simple method to beat.",
    build=ZScore,
)
