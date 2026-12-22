"""Prepare and validate reusable models for Wireshark flow monitoring."""

import argparse
from pathlib import Path

from sklearn.neural_network import MLPClassifier
from supervised_model import SupervisedModel
import joblib
import numpy as np
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from experiments import SUPERVISED_MODELS, classification_metrics, labeled_training_sample, read_labeled_csv
from isolation_forest_model import IsolationForestModel
from one_class_svm_model import OneClassSVMModel
from preprocess import NetworkDataProcessor


FEATURES = ["proto", "dur", "spkts", "dpkts", "sbytes", "dbytes", "smean", "dmean"]


def scores_for(model, features):
    if isinstance(model, IsolationForestModel):
        return model.model.score_samples(features)
    return model.score(features)


def choose_threshold(labels, scores, max_false_alarm_rate=0.05):
    """Use only the validation split to maximize recall with bounded false alarms."""
    false_rate, recall, thresholds = roc_curve(labels, -scores, drop_intermediate=False)
    valid = np.flatnonzero(false_rate <= max_false_alarm_rate)
    selected = valid[np.argmax(recall[valid])]
    threshold = thresholds[selected]
    return -float(threshold) if np.isfinite(threshold) else float(np.nextafter(scores.min(), -np.inf))


def prepare_models(data_dir, output):
    train = read_labeled_csv(data_dir / "UNSW_NB15_training-set.csv")
    test = read_labeled_csv(data_dir / "UNSW_NB15_testing-set.csv")
    fit, validation = train_test_split(train, test_size=0.2, stratify=train["label"], random_state=42)
    bundles = {}
    models = {
        "isolation_forest": IsolationForestModel(contamination=0.05),
        "one_class_svm": OneClassSVMModel(nu=0.05),
        "mlp": SupervisedModel(MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, random_state=42, max_iter=160)),
        **{name: factory() for name, factory in SUPERVISED_MODELS.items()},
    }
    for name, model in models.items():
        processor = NetworkDataProcessor()
        if name in SUPERVISED_MODELS or name == "mlp":
            sample, labels = labeled_training_sample(fit[FEATURES], fit["label"])
            model.train(processor.fit_transform(sample), labels)
        else:
            normal = fit.loc[fit["label"] == 0, FEATURES]
            sample = normal.sample(n=min(5000, len(normal)), random_state=42)
            model.train(processor.fit_transform(sample))
        validation_scores = scores_for(model, processor.transform(validation[FEATURES]))
        threshold = choose_threshold(validation["label"], validation_scores)
        validation_metrics = classification_metrics(validation["label"], (validation_scores <= threshold).astype(int))
        test_scores = scores_for(model, processor.transform(test[FEATURES]))
        metrics = classification_metrics(test["label"], (test_scores <= threshold).astype(int))
        bundles[name] = {
            "model": model, "processor": processor, "threshold": threshold,
            "metrics": metrics, "validation_metrics": validation_metrics,
        }
        print(name, metrics, flush=True)
    recommended = max(SUPERVISED_MODELS, key=lambda name: bundles[name]["validation_metrics"]["f1_score"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    joblib.dump({"models": bundles, "recommended": recommended, "test_records": len(test)}, temporary)
    temporary.replace(output)
    print(f"Recommended model: {recommended}. Saved to {output}.", flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, default=root / "models" / "live_models.joblib")
    args = parser.parse_args()
    prepare_models(args.data_dir, args.output)
