"""MODEL: Random Forest
Learns from: normal traffic and labeled attacks (supervised)

Idea: 300 decision trees each ask a series of yes/no questions ("more than 50 ports probed?") and vote.
The share of votes for "attack" is the score.
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from .shared.model_info import SEED, ModelInfo


def build():
    return RandomForestClassifier(
        300,                      # number of trees
        min_samples_leaf=2,       # no rule for one single row
        class_weight="balanced",  # attacks are rarer than normal rows, so each one counts more
        random_state=SEED,
        n_jobs=-1,                # train on all processor cores
    )


INFO = ModelInfo(
    label="Random Forest",
    kind="supervised",
    about="Learns from labeled attacks with many decision trees.",
    build=build,
    max_rows=30_000,
)
