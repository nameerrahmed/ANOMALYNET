"""The description that every model file provides under the name INFO."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

SEED = 7  # fixed random numbers: the same data always gives the same model


@dataclass(frozen=True)
class ModelInfo:
    label: str                # name shown on the page
    kind: str                 # "unsupervised" = normal traffic only, "supervised" = needs labeled attacks
    about: str                # one-sentence explanation shown on the page
    build: Callable = None    # makes a new, untrained model
    max_rows: int = 20_000    # with more training rows than this, a random sample is used
