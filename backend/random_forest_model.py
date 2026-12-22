"""Random Forest traffic classifier."""

from sklearn.ensemble import RandomForestClassifier

from supervised_model import SupervisedModel


class RandomForestModel(SupervisedModel):
    name = "Random Forest"

    def __init__(self):
        super().__init__(
            RandomForestClassifier(n_estimators=80, max_depth=18, random_state=42)
        )
