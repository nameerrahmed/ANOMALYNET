"""Histogram-based Gradient Boosting traffic classifier."""

from sklearn.ensemble import HistGradientBoostingClassifier

from supervised_model import SupervisedModel


class GradientBoostingModel(SupervisedModel):
    name = "Gradient Boosting"

    def __init__(self):
        super().__init__(HistGradientBoostingClassifier(random_state=42))
