"""MODEL: Attack type classifier (a helper, not a detector)
Learns from: labeled attacks

It only sees windows that another model has already flagged, and says which attack type they
resemble most: the "Looks like" text next to an alert. It can only name types it was trained on.
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from .shared.model_info import SEED


def train_attack_type_classifier(scaler, attacks, kinds) -> RandomForestClassifier | None:
    if len(set(kinds.tolist())) < 2:
        return None  # with fewer than two types there is nothing to tell apart
    classifier = RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced",
                                        random_state=SEED, n_jobs=-1)
    classifier.fit(scaler.transform(attacks), kinds.astype(str))
    classifier.n_jobs = 1  # starting threads costs more than naming one live window
    return classifier
