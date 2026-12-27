"""MODEL: Logistic Regression
Learns from: normal traffic and labeled attacks (supervised)

Idea: give every feature one weight, add everything up, and turn the sum into a probability of an attack.
It is the simplest supervised model.
"""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression

from .shared.model_info import ModelInfo


def build():
    return LogisticRegression(max_iter=2000, class_weight="balanced")  # balanced: rare attacks count more


INFO = ModelInfo(
    label="Logistic Regression",
    kind="supervised",
    about="Learns one weight per feature from labeled attacks.",
    build=build,
    max_rows=30_000,
)
