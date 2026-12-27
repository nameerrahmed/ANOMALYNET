"""Turns the output of any model into one common score: 0 = typical traffic, 1 = alert line.

Scaler     brings all features to the same scale before a model sees them
Detector   a trained model + its scaler + its alert line. It scores traffic and explains the score.
"""
from __future__ import annotations

import numpy as np

from ...features import Feature


class Scaler:
    """Brings all features to one scale: 0 is typical, about 2.6 is the rarest 0.5 % of normal traffic.

    Values above and below typical are scaled separately, because most features are lopsided.
    The floor stops features that never move in normal traffic from exploding.
    """

    def __init__(self, feats: list[Feature]):
        self.log = np.array([f.log for f in feats])
        self.floor = np.array([f.floor for f in feats])

    def _log(self, X):
        """Use a log scale for features such as rates, which range from 1 to 100,000."""
        X = np.array(X, dtype=float)
        X[:, self.log] = np.log1p(np.maximum(X[:, self.log], 0))
        return X

    def fit(self, normal):
        """Learn what is typical from normal traffic."""
        low, self.mid, high = np.quantile(self._log(normal), [0.005, 0.5, 0.995], axis=0)
        self.up = np.maximum((high - self.mid) / 2.6, self.floor)
        self.down = np.maximum((self.mid - low) / 2.6, self.floor)
        return self

    def transform(self, X):
        distance = self._log(X) - self.mid
        return distance / np.where(distance > 0, self.up, self.down)


class Detector:
    """A trained model with its scaler and alert line."""

    def __init__(self, model, scaler: Scaler):
        self.model, self.scaler = model, scaler
        self.typical, self.line = 0.0, 1.0

    def raw(self, X):
        """The model's own score, higher = more unusual."""
        scaled = self.scaler.transform(X)
        if hasattr(self.model, "predict_proba"):  # Random Forest and Logistic Regression: probability of an attack
            return self.model.predict_proba(scaled)[:, 1]
        return -self.model.score_samples(scaled)  # all others give high values to normal rows, so flip the sign

    def set_line(self, normal_scores: list[np.ndarray], false_alarms: float):
        """Put the alert line where this share of unseen normal traffic crosses it.

        There is one array of scores per traffic source. The strictest source decides.
        """
        self.typical = float(np.median(np.concatenate(normal_scores)))
        line = max(np.quantile(s, 1 - false_alarms, method="higher") for s in normal_scores)
        self.line = max(float(line), self.typical + 0.02)

    def rescale(self, raw):
        return (raw - self.typical) / (self.line - self.typical)

    def score(self, X):
        """The common score. Above 1 is an alert."""
        return self.rescale(self.raw(X))

    def explain(self, x, typical):
        """How much each feature adds to the score of row x.

        Average of two tests: how far the score falls when only this feature is set back to typical,
        and how far it rises when only this feature is put into an otherwise typical row.
        """
        one_feature = np.eye(len(x), dtype=bool)  # row number j selects feature number j
        without = np.where(one_feature, typical, x)
        alone = np.where(one_feature, x, typical)
        here, usual = self.score(np.vstack([x, typical]))
        return ((here - self.score(without)) + (self.score(alone) - usual)) / 2

    def importance(self, X, typical):
        """Share of each feature in the scores of several rows."""
        def loudness(rows):  # compressed, or one flood with a huge score would decide everything
            return np.log1p(np.maximum(self.score(rows), 0))

        if len(X) == 0:
            return np.zeros(len(typical))
        before = loudness(X)
        effect = np.zeros(len(typical))
        for j in range(len(typical)):
            changed = X.copy()
            changed[:, j] = typical[j]
            effect[j] = np.abs(before - loudness(changed)).mean()
        return effect / (effect.sum() or 1)
