"""MODEL: Local Outlier Factor
Learns from: normal traffic only (unsupervised)

Idea: compare how crowded the area around a point is with the area around its 30 nearest neighbours.
A point in a much emptier area is unusual.
"""
from __future__ import annotations

from sklearn.neighbors import LocalOutlierFactor

from .shared.model_info import ModelInfo


def build():
    return LocalOutlierFactor(n_neighbors=30, novelty=True)  # novelty=True: it can score new traffic


INFO = ModelInfo(
    label="Local Outlier Factor",
    kind="unsupervised",
    about="Compares how dense the area around a point is with its neighbours.",
    build=build,
    max_rows=5_000,  # it compares rows with each other, so many rows make it slow
)
