"""The anomaly-detection models and the score they share: 0 = typical traffic, 1 = alert line."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

from .features import Feature
from .nets import DeepClassifier, DeepSVDD, VariationalAutoencoder

SEED = 7


# --- Models that scikit-learn does not have. As there, score_samples is high for normal rows. ---
class ZScore:
    """Baseline: how far the most unusual feature is from normal."""

    def fit(self, X):
        return self

    def score_samples(self, X):
        return -np.abs(X).max(axis=1)


class LogOneClassSVM(OneClassSVM):
    """One-Class SVM on a log scale. Without it, all strong anomalies would share the score 0."""

    def score_samples(self, X):
        return np.log(np.maximum(super().score_samples(X), 1e-300))


class Autoencoder:
    """A neural network with a narrow middle. It learns to rebuild normal rows and fails on others."""

    def fit(self, X):
        n = X.shape[1]
        self.net = MLPRegressor(hidden_layer_sizes=(max(8, n), max(3, n // 3), max(8, n)), activation="tanh",
                                alpha=1e-3, max_iter=80, early_stopping=True, random_state=SEED)
        X = np.clip(X, -6, 6)  # extreme rows would dominate the squared error
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # stopping at max_iter is intended
            self.net.fit(X, X)
        return self

    def score_samples(self, X):
        rebuilt = self.net.predict(np.clip(X, -6, 6))
        return -np.sqrt(((X - rebuilt) ** 2).mean(axis=1))


# --- The list of models ---
@dataclass(frozen=True)
class ModelInfo:
    label: str
    kind: str                # "unsupervised" learns normal traffic only, "supervised" needs labeled attacks
    about: str
    build: Callable = None   # makes a new, untrained model
    max_rows: int = 20_000   # training rows are sampled down to this


MODELS = {
    "iforest": ModelInfo(
        "Isolation Forest", "unsupervised", "Isolates points with random splits. Rare points need fewer splits.",
        lambda: IsolationForest(n_estimators=300, random_state=SEED)),
    "lof": ModelInfo(
        "Local Outlier Factor", "unsupervised", "Compares how dense the area around a point is with its neighbours.",
        lambda: LocalOutlierFactor(n_neighbors=30, novelty=True), 5_000),
    "ocsvm": ModelInfo(
        "One-Class SVM", "unsupervised", "Draws a tight boundary around normal traffic.",
        lambda: LogOneClassSVM(nu=0.02, gamma="scale"), 4_000),
    "zscore": ModelInfo(
        "Z-score baseline", "unsupervised", "Flags the single most unusual feature. The simple method to beat.",
        ZScore),
    "autoenc": ModelInfo(
        "Autoencoder", "unsupervised",
        "A small neural network that learns to rebuild normal traffic and fails on the rest.", Autoencoder),
    "vae": ModelInfo(
        "Variational Autoencoder", "unsupervised",
        "A PyTorch network that squeezes traffic into 8 noisy numbers and rebuilds it. Unusual traffic is rebuilt badly.",
        VariationalAutoencoder),
    "svdd": ModelInfo(
        "Deep SVDD", "unsupervised",
        "A PyTorch network that learns to map normal traffic close to one point. Unusual traffic lands far away.",
        DeepSVDD),
    "rf": ModelInfo(
        "Random Forest", "supervised", "Learns from labeled attacks with many decision trees.",
        lambda: RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1),
        30_000),
    "logreg": ModelInfo(
        "Logistic Regression", "supervised", "Learns one weight per feature from labeled attacks.",
        lambda: LogisticRegression(max_iter=2000, class_weight="balanced"), 30_000),
    "mlp": ModelInfo(
        "Neural Network", "supervised", "A PyTorch network with three layers that learns from labeled attacks.",
        DeepClassifier, 30_000),
    "combined": ModelInfo(
        "Combined", "both",
        "Alerts when any of its members is alarmed: One-Class SVM and Random Forest, plus Local Outlier Factor "
        "and Z-score for windows or the Autoencoder for packets."),
}
MEMBERS = {"window": ("ocsvm", "lof", "zscore", "rf"), "packet": ("ocsvm", "autoenc", "rf")}  # of "combined"


class Scaler:
    """Brings all features to one scale: 0 is typical, about 2.6 is the rarest 0.5 % of normal traffic.

    Values above and below typical are scaled separately, because most features are lopsided.
    The floor stops features that never move in normal traffic from exploding.
    """

    def __init__(self, feats: list[Feature]):
        self.log = np.array([f.log for f in feats])
        self.floor = np.array([f.floor for f in feats])

    def _log(self, X):
        X = np.array(X, dtype=float)
        X[:, self.log] = np.log1p(np.maximum(X[:, self.log], 0))
        return X

    def fit(self, normal):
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
        Z = self.scaler.transform(X)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(Z)[:, 1]
        return -self.model.score_samples(Z)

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
        return self.rescale(self.raw(X))

    def explain(self, x, typical):
        """How much each feature adds to the score of row x.

        Average of two tests: how far the score falls when only this feature is set back to typical,
        and how far it rises when only this feature is put into an otherwise typical row.
        """
        n = len(x)
        without = np.where(np.eye(n, dtype=bool), typical, x)
        alone = np.where(np.eye(n, dtype=bool), x, typical)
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


class Combined(Detector):
    """The loudest member decides."""

    def __init__(self, members: list[Detector]):
        super().__init__(None, members[0].scaler)
        self.members = members

    def raw(self, X):
        return np.max([m.score(X) for m in self.members], axis=0)


def fit(key: str, scaler: Scaler, normal, labeled, is_attack) -> Detector:
    """Train one model. Only supervised models get to see the labeled rows."""
    info = MODELS[key]
    X, y = normal, None
    if info.kind == "supervised":
        X = np.vstack([normal, labeled])
        y = np.concatenate([np.zeros(len(normal), int), is_attack.astype(int)])
    if len(X) > info.max_rows:
        pick = np.random.default_rng(SEED).choice(len(X), info.max_rows, replace=False)
        X, y = X[pick], None if y is None else y[pick]
    Z = scaler.transform(X)
    model = info.build()
    model.fit(Z) if y is None else model.fit(Z, y)
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1  # starting threads costs more than scoring one live window
    return Detector(model, scaler)
