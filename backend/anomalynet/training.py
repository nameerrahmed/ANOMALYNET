"""Train the models, set their alert lines, and measure them on separate captures."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

from .features import Feature
from .models import MEMBERS, MODELS, SEED, Combined, Detector, Scaler, fit


@dataclass
class Experiment:
    """Everything one training run produced."""
    id: str
    level: str
    config: dict
    feats: list[Feature]
    columns: list[int]
    detectors: dict[str, Detector]
    typical: np.ndarray     # median and usual range of each feature in normal traffic
    low: np.ndarray
    high: np.ndarray
    results: list[dict]
    summary: dict
    namer: RandomForestClassifier | None
    scaler: Scaler

    def guess(self, X) -> list[tuple[str, float]]:
        """The attack type each flagged row resembles most, with the share of votes."""
        if self.namer is None or not len(X):
            return [("", 0.0)] * len(X)
        votes = self.namer.predict_proba(self.scaler.transform(X))
        return [(str(self.namer.classes_[v.argmax()]), float(v.max())) for v in votes]


def train(exp_id, level, config, feats, columns, normal, labeled, kinds, test_X, test_kinds,
          own_rows=0, folds=4) -> Experiment:
    """
    normal          attack-free rows, one time-ordered array per traffic source
    labeled, kinds  rows with known attack types, for the supervised models
    test_X          rows from separate captures, used only for the reported numbers
    """
    usable = (kinds != "") & (kinds != (config["holdout"] or "-"))
    labeled, kinds = labeled[usable], kinds[usable]
    test_X, test_kinds = test_X[test_kinds != ""], test_kinds[test_kinds != ""]
    is_attack, test_attack = kinds != "normal", test_kinds != "normal"

    chosen, team = config["models"], MEMBERS[level]
    needed = [k for k in MODELS if k != "combined" and (k in chosen or ("combined" in chosen and k in team))]
    if not test_attack.any() or test_attack.all():
        raise ValueError("The test data needs both normal and attack traffic.")
    if not is_attack.any() and any(MODELS[k].kind == "supervised" for k in needed):
        raise ValueError("The training data holds no labeled attacks for the supervised models.")

    # 1. Train on everything.
    all_normal = balance(normal)
    scaler = Scaler(feats).fit(all_normal)
    detectors, seconds = {}, {}
    for key in needed:
        start = time.perf_counter()
        detectors[key] = fit(key, scaler, all_normal, labeled, is_attack)
        seconds[key] = time.perf_counter() - start

    # 2. Set each alert line with scores of normal traffic the model has not seen.
    unseen = cross_validate(needed, feats, normal, labeled, is_attack, folds)
    for key in needed:
        detectors[key].set_line(unseen[key], config["fpr"])
    if "combined" in chosen:
        both = Combined([detectors[k] for k in team])
        loudest = [np.max([detectors[k].rescale(unseen[k][s]) for k in team], axis=0) for s in range(len(normal))]
        both.set_line(loudest, config["fpr"])
        detectors["combined"] = both
        seconds["combined"] = sum(seconds[k] for k in team)
    detectors = {k: detectors[k] for k in MODELS if k in chosen}

    # 3. Measure on the test captures.
    typical = np.median(all_normal, axis=0)
    attack_rows = test_X[test_attack]
    if len(attack_rows) > 150:
        attack_rows = attack_rows[np.random.default_rng(SEED).choice(len(attack_rows), 150, replace=False)]
    results = [{"key": k, "label": MODELS[k].label, "kind": MODELS[k].kind, "fit_ms": seconds[k] * 1000,
                **evaluate(d, test_X, test_kinds), "importance": d.importance(attack_rows, typical).tolist()}
               for k, d in detectors.items()]

    return Experiment(
        id=exp_id, level=level, config=config, feats=feats, columns=columns, detectors=detectors, typical=typical,
        low=np.quantile(all_normal, 0.05, axis=0), high=np.quantile(all_normal, 0.95, axis=0), results=results,
        summary={"normal_rows": sum(map(len, normal)) - own_rows, "own_rows": own_rows,
                 "labeled_rows": int(is_attack.sum()), "test_rows": len(test_X), "test_attacks": int(test_attack.sum())},
        namer=train_namer(scaler, labeled[is_attack], kinds[is_attack]) if level == "window" else None, scaler=scaler)


def balance(sources: list[np.ndarray]) -> np.ndarray:
    """Repeat smaller sources so each one counts about equally."""
    longest = max(map(len, sources))
    return np.vstack([np.repeat(s, max(1, longest // len(s)), axis=0) for s in sources])


def cross_validate(keys, feats, normal, labeled, is_attack, folds) -> dict[str, list[np.ndarray]]:
    """Scores of normal traffic from models that have not seen it: {model: [scores per source]}.

    Every source is cut into consecutive blocks, and each block is scored by models trained on the rest.
    """
    scores = {k: [[] for _ in normal] for k in keys}
    blocks = [np.array_split(s, folds) for s in normal]
    for f in range(folds):
        rest = balance([np.vstack(b[:f] + b[f + 1:]) for b in blocks])
        scaler = Scaler(feats).fit(rest)
        for key in keys:
            detector = fit(key, scaler, rest, labeled, is_attack)
            for s, b in enumerate(blocks):
                scores[key][s].append(detector.raw(b[f]))
    return {k: [np.concatenate(parts) for parts in per_source] for k, per_source in scores.items()}


def train_namer(scaler, attacks, kinds) -> RandomForestClassifier | None:
    """A second classifier that only names the type of a window that was already flagged."""
    if len(set(kinds.tolist())) < 2:
        return None
    namer = RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)
    namer.fit(scaler.transform(attacks), kinds.astype(str))
    namer.n_jobs = 1
    return namer


def evaluate(detector: Detector, X, kinds) -> dict:
    start = time.perf_counter()
    score = detector.score(X)
    ms = (time.perf_counter() - start) * 1000
    attack, flagged = kinds != "normal", score > 1
    tp, fp = int((flagged & attack).sum()), int((flagged & ~attack).sum())
    fn, tn = int((~flagged & attack).sum()), int((~flagged & ~attack).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    p, r, _ = precision_recall_curve(attack, score)
    points = np.unique(np.linspace(0, len(p) - 1, 80).astype(int))
    return {
        "precision": precision, "recall": recall, "f1": 2 * tp / max(2 * tp + fp + fn, 1), "fpr": fp / max(fp + tn, 1),
        "pr_auc": float(average_precision_score(attack, score)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "score_ms": ms,
        "curve": [[float(r[i]), float(p[i])] for i in points],
        "per_attack": {k: {"caught": int(flagged[kinds == k].sum()), "total": int((kinds == k).sum())}
                       for k in sorted(set(kinds[attack].tolist()))},
    }
