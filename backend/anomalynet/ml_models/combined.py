"""MODEL: Combined (the default)
Learns from: nothing by itself, it uses models that are already trained

Idea: ask several models and take the highest score, so one alarmed model is enough for an alert.
Its alert line is set again afterwards (train_models.py), because four models together would
otherwise raise more false alarms than one.
"""
from __future__ import annotations

import numpy as np

from .shared.model_info import ModelInfo
from .shared.scoring import Detector

# Which models take part, for windows and for single packets. The names are the keys in model_list.py.
MEMBERS = {
    "window": ("ocsvm", "lof", "zscore", "rf"),
    "packet": ("ocsvm", "autoenc", "rf"),
}


class Combined(Detector):
    def __init__(self, members: list[Detector]):
        super().__init__(None, members[0].scaler)
        self.members = members

    def raw(self, X):
        return np.max([m.score(X) for m in self.members], axis=0)  # the loudest member decides


INFO = ModelInfo(
    label="Combined",
    kind="both",
    about="Alerts when any of its members is alarmed: One-Class SVM and Random Forest, plus Local Outlier Factor "
          "and Z-score for windows or the Autoencoder for packets.",
)
