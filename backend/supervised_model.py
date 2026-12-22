"""Shared training and scoring for classifiers that learn from traffic labels."""

import pickle
from time import perf_counter


class SupervisedModel:
    def __init__(self, estimator):
        self.model = estimator
        self.training_time = None

    def train(self, features, labels):
        started = perf_counter()
        self.model.fit(features, labels)
        self.training_time = perf_counter() - started
        return self

    def predict(self, features):
        return self.model.predict(features)

    def score(self, features):
        """Return negative attack probabilities so lower scores rank first."""
        return -self.model.predict_proba(features)[:, 1]

    def save_model(self, filepath):
        with open(filepath, "wb") as file:
            pickle.dump(self.model, file)
