"""MODEL: Isolation Forest
Learns from: normal traffic only (unsupervised)

Idea: cut the data with random splits. A rare point stands alone after few cuts, a normal point
needs many. Few cuts = unusual.
It is weak here (see docs/EVALUATION.md): an attack often shows in only 2 of 39 features, and random
splits rarely pick those. It is kept because it is the usual reference method.
"""
from __future__ import annotations

from sklearn.ensemble import IsolationForest

from .shared.model_info import SEED, ModelInfo


def build():
    return IsolationForest(n_estimators=300, random_state=SEED)  # 300 random trees


INFO = ModelInfo(
    label="Isolation Forest",
    kind="unsupervised",
    about="Isolates points with random splits. Rare points need fewer splits.",
    build=build,
)
