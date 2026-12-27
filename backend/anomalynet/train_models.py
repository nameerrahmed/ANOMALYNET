"""Trains the models, sets their alert lines, and measures them on separate captures.

The models themselves are in the folder ml_models, one file per model.
train() at the top shows the whole process, and the functions below it do the single steps.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

from .features import Feature
from .ml_models.attack_type_classifier import train_attack_type_classifier
from .ml_models.combined import MEMBERS, Combined
from .ml_models.model_list import MODELS
from .ml_models.shared.model_info import SEED
from .ml_models.shared.scoring import Detector, Scaler


@dataclass
class Experiment:
    """Everything one training run produced."""
    id: str
    level: str                       # "window" or "packet"
    config: dict                     # the settings chosen on the page
    feats: list[Feature]             # the features in use, and their column numbers
    columns: list[int]
    detectors: dict[str, Detector]   # the trained models
    typical: np.ndarray              # median and usual range of each feature in normal traffic
    low: np.ndarray
    high: np.ndarray
    results: list[dict]              # precision, recall and so on, per model
    summary: dict                    # how many rows were used
    type_classifier: RandomForestClassifier | None
    scaler: Scaler

    def guess(self, X) -> list[tuple[str, float]]:
        """The attack type each flagged row resembles most, with the share of votes."""
        if self.type_classifier is None or not len(X):
            return [("", 0.0)] * len(X)
        votes = self.type_classifier.predict_proba(self.scaler.transform(X))
        names = self.type_classifier.classes_
        return [(str(names[v.argmax()]), float(v.max())) for v in votes]


def train(exp_id, level, config, feats, columns, normal, labeled, kinds, test_X, test_kinds,
          own_rows=0, folds=4) -> Experiment:
    """
    normal          attack-free rows, one time-ordered array per traffic source
    labeled, kinds  rows with known attack types, for the supervised models
    test_X          rows from separate captures, used only for the reported numbers
    """
    # Leave out rows without a clear label, and the attack that should stay hidden from training.
    usable = (kinds != "") & (kinds != (config["holdout"] or "-"))
    labeled, kinds = labeled[usable], kinds[usable]
    test_X, test_kinds = test_X[test_kinds != ""], test_kinds[test_kinds != ""]
    is_attack, test_attack = kinds != "normal", test_kinds != "normal"

    # Combined needs its members trained, also when they were not chosen themselves.
    chosen, members = config["models"], MEMBERS[level]
    needed = [k for k in MODELS if k != "combined" and (k in chosen or ("combined" in chosen and k in members))]
    if not test_attack.any() or test_attack.all():
        raise ValueError("The test data needs both normal and attack traffic.")
    if not is_attack.any() and any(MODELS[k].kind == "supervised" for k in needed):
        raise ValueError("The training data holds no labeled attacks for the supervised models.")

    # Step 1: train every model on all training data.
    all_normal = balance(normal)
    scaler = Scaler(feats).fit(all_normal)
    detectors, seconds = {}, {}
    for key in needed:
        start = time.perf_counter()
        detectors[key] = train_one_model(key, scaler, all_normal, labeled, is_attack)
        seconds[key] = time.perf_counter() - start

    # Step 2: set each alert line with scores of normal traffic the model has not seen.
    unseen = cross_validate(needed, feats, normal, labeled, is_attack, folds)
    for key in needed:
        detectors[key].set_line(unseen[key], config["fpr"])
    if "combined" in chosen:
        detectors["combined"] = combine([detectors[k] for k in members], [unseen[k] for k in members], config["fpr"])
        seconds["combined"] = sum(seconds[k] for k in members)
    detectors = {k: detectors[k] for k in MODELS if k in chosen}

    # Step 3: measure every model on the test captures.
    typical = np.median(all_normal, axis=0)
    attack_rows = test_X[test_attack]
    if len(attack_rows) > 150:  # a sample is enough to see which features matter
        attack_rows = attack_rows[np.random.default_rng(SEED).choice(len(attack_rows), 150, replace=False)]
    results = []
    for key, detector in detectors.items():
        results.append({
            "key": key, "label": MODELS[key].label, "kind": MODELS[key].kind, "fit_ms": seconds[key] * 1000,
            **evaluate(detector, test_X, test_kinds),
            "importance": detector.importance(attack_rows, typical).tolist(),
        })

    # Step 4: train the helper that names the attack type of an alert.
    type_classifier = None
    if level == "window":
        type_classifier = train_attack_type_classifier(scaler, labeled[is_attack], kinds[is_attack])

    summary = {
        "normal_rows": sum(map(len, normal)) - own_rows, "own_rows": own_rows, "labeled_rows": int(is_attack.sum()),
        "test_rows": len(test_X), "test_attacks": int(test_attack.sum()),
    }
    return Experiment(
        id=exp_id, level=level, config=config, feats=feats, columns=columns, detectors=detectors,
        typical=typical, low=np.quantile(all_normal, 0.05, axis=0), high=np.quantile(all_normal, 0.95, axis=0),
        results=results, summary=summary, type_classifier=type_classifier, scaler=scaler)


def train_one_model(key: str, scaler: Scaler, normal, labeled, is_attack) -> Detector:
    """Train one model from the list. Only supervised models get to see the labeled rows."""
    info = MODELS[key]
    supervised = info.kind == "supervised"
    X, y = normal, None
    if supervised:
        X = np.vstack([normal, labeled])
        y = np.concatenate([np.zeros(len(normal), int), is_attack.astype(int)])  # 0 = normal, 1 = attack

    if len(X) > info.max_rows:
        pick = np.random.default_rng(SEED).choice(len(X), info.max_rows, replace=False)
        X = X[pick]
        y = y[pick] if supervised else None

    model = info.build()
    if supervised:
        model.fit(scaler.transform(X), y)
    else:
        model.fit(scaler.transform(X))
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1  # starting threads costs more than scoring one live window
    return Detector(model, scaler)


def combine(members: list[Detector], unseen: list[list[np.ndarray]], false_alarms: float) -> Combined:
    """Join trained models and set one new alert line. unseen: their scores of unseen normal traffic, per source."""
    combined = Combined(members)
    loudest = []
    for source in range(len(unseen[0])):
        scores = [member.rescale(own[source]) for member, own in zip(members, unseen)]
        loudest.append(np.max(scores, axis=0))
    combined.set_line(loudest, false_alarms)
    return combined


def balance(sources: list[np.ndarray]) -> np.ndarray:
    """Repeat smaller sources so each one counts about equally."""
    longest = max(map(len, sources))
    return np.vstack([np.repeat(s, max(1, longest // len(s)), axis=0) for s in sources])


def cross_validate(keys, feats, normal, labeled, is_attack, folds) -> dict[str, list[np.ndarray]]:
    """Scores of normal traffic from models that have not seen it: {model: [scores per source]}.

    Every source is cut into consecutive blocks, and each block is scored by models trained on the rest.
    """
    scores = {key: [[] for _ in normal] for key in keys}
    blocks = [np.array_split(source, folds) for source in normal]
    for fold in range(folds):
        rest = balance([np.vstack(b[:fold] + b[fold + 1:]) for b in blocks])
        scaler = Scaler(feats).fit(rest)
        for key in keys:
            detector = train_one_model(key, scaler, rest, labeled, is_attack)
            for source, b in enumerate(blocks):
                scores[key][source].append(detector.raw(b[fold]))
    return {key: [np.concatenate(parts) for parts in per_source] for key, per_source in scores.items()}


def evaluate(detector: Detector, X, kinds) -> dict:
    """Compare the alerts of one model with the known answers."""
    start = time.perf_counter()
    score = detector.score(X)
    score_ms = (time.perf_counter() - start) * 1000

    attack, flagged = kinds != "normal", score > 1
    caught = int((flagged & attack).sum())         # true positives
    false_alarms = int((flagged & ~attack).sum())  # false positives
    missed = int((~flagged & attack).sum())        # false negatives
    left_alone = int((~flagged & ~attack).sum())   # true negatives

    per_attack = {}
    for kind in sorted(set(kinds[attack].tolist())):
        per_attack[kind] = {"caught": int(flagged[kinds == kind].sum()), "total": int((kinds == kind).sum())}

    precisions, recalls, _ = precision_recall_curve(attack, score)
    points = np.unique(np.linspace(0, len(precisions) - 1, 80).astype(int))  # enough points to draw the curve
    return {
        "precision": caught / max(caught + false_alarms, 1),  # of the alerts, how many were real
        "recall": caught / max(caught + missed, 1),           # of the attacks, how many were caught
        "f1": 2 * caught / max(2 * caught + false_alarms + missed, 1),
        "fpr": false_alarms / max(false_alarms + left_alone, 1),
        "pr_auc": float(average_precision_score(attack, score)),
        "tp": caught, "fp": false_alarms, "fn": missed, "tn": left_alone, "score_ms": score_ms,
        "curve": [[float(recalls[i]), float(precisions[i])] for i in points],
        "per_attack": per_attack,
    }
