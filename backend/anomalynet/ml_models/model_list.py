"""The list of all models. The key on the left is the short name used by the API and the page.

The order here is the order on the page.
"""
from __future__ import annotations

from . import (autoencoder, combined, deep_svdd, isolation_forest, local_outlier_factor, logistic_regression,
               neural_network, one_class_svm, random_forest, variational_autoencoder, z_score)

MODELS = {
    # learn from normal traffic only
    "iforest": isolation_forest.INFO,
    "lof": local_outlier_factor.INFO,
    "ocsvm": one_class_svm.INFO,
    "zscore": z_score.INFO,
    "autoenc": autoencoder.INFO,
    "vae": variational_autoencoder.INFO,
    "svdd": deep_svdd.INFO,
    # learn from normal traffic and labeled attacks
    "rf": random_forest.INFO,
    "logreg": logistic_regression.INFO,
    "mlp": neural_network.INFO,
    # uses other models
    "combined": combined.INFO,
}
