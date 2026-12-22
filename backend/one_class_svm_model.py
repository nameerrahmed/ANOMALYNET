"""One-Class SVM model for detecting unusual network traffic."""

import pickle
from time import perf_counter

from sklearn.svm import OneClassSVM


class OneClassSVMModel:
    def __init__(self, nu=0.05):
        self.model = OneClassSVM(nu=nu, gamma="scale")
        self.training_time = None

    def train(self, features):
        started = perf_counter()
        self.model.fit(features)
        self.training_time = perf_counter() - started
        return self

    def predict(self, features):
        """Return binary predictions (0 = normal, 1 = anomaly)."""
        return (self.model.predict(features) == -1).astype(int)

    def score(self, features):
        """Return decision scores. Lower values indicate more unusual traffic."""
        return self.model.decision_function(features)

    def save_model(self, filepath):
        with open(filepath, "wb") as file:
            pickle.dump(self.model, file)
