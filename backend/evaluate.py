"""Measure the finished detectors on fresh generated captures and write docs/EVALUATION.md.

The captures use random seeds that play no part in training or in the app. Run after changing
features, models or the traffic generator: python evaluate.py
"""
from pathlib import Path

import numpy as np

from anomalynet import traffic_generator
from anomalynet.pcap_reader import read_capture
from anomalynet.features import window_bounds, window_features, window_labels
from anomalynet.ml_models.model_list import MODELS
from anomalynet.workbench import Workbench

SEEDS = (1001, 1002, 1003, 1004, 1005)
KINDS = list(traffic_generator.ATTACKS)
bench = Workbench()
fresh = []
for s in SEEDS:
    caps = [read_capture(*(lambda p, l: (p, "x", l, None))(*traffic_generator.mixed(s, KINDS, 2))),
            read_capture(*(lambda p, l: (p, "x", l, None))(*traffic_generator.normal(s + 50, 900)))]
    fresh.append(caps)


def rows(caps, mode, size):
    X, y = [], []
    for c in caps:
        b = window_bounds(c, mode, size)
        X.append(window_features(c, b, mode, size))
        y.append(window_labels(c, b))
    X, y = np.vstack(X), np.concatenate(y)
    return X[y != ""], y[y != ""]


def fit(mode="time", size=2.0, models=tuple(MODELS), hide=None):
    r = bench.train("window", mode, size, [], list(models), hide, 0.01)
    return bench.experiments[r["id"]]


def measure(e, key, data):
    """Recall and false-alarm rate per fresh capture."""
    out = []
    for X, y in data:
        hit = e.detectors[key].score(X[:, e.columns]) > 1
        out.append((hit[y != "normal"].mean(), hit[y == "normal"].mean()))
    return np.array(out)


def span(v):
    return f"{v.mean():.1%} ({v.min():.1%} to {v.max():.1%})"


lines = ["# Evaluation on fresh captures", "",
         f"Made by `backend/evaluate.py`. {len(SEEDS)} generated capture pairs whose seeds are used nowhere else. "
         "Each pair holds two episodes of all 18 anomaly types at random strength, plus 15 minutes of normal traffic. "
         "False-alarm target: 1 %. Values are the mean, with the lowest and highest capture in brackets.", ""]
two = [rows(c, "time", 2.0) for c in fresh]
base = fit()
lines += ["## Models, windows of 2 seconds", "", "| Model | Anomalies caught | False alarms |", "|---|---|---|"]
for k in MODELS:
    m = measure(base, k, two)
    lines.append(f"| {MODELS[k].label} | {span(m[:, 0])} | {span(m[:, 1])} |")

lines += ["", "## Window size, Combined model", "", "| Window | Anomalies caught | False alarms |", "|---|---|---|"]
for mode, size in (("time", 1.0), ("time", 2.0), ("time", 5.0), ("time", 10.0), ("count", 50), ("count", 100), ("count", 250)):
    m = measure(fit(mode, size, ("combined",)), "combined", [rows(c, mode, size) for c in fresh])
    lines.append(f"| {size:g} {'s' if mode == 'time' else 'packets'} | {span(m[:, 0])} | {span(m[:, 1])} |")

X, y = np.vstack([d[0] for d in two]), np.concatenate([d[1] for d in two])
lines += ["", "## Each anomaly, shown in training or hidden from it", "",
          "| Anomaly | Windows | Combined, shown | Combined, hidden | Random Forest, shown | Random Forest, hidden |", "|---|---|---|---|---|---|"]
for k in KINDS:
    at = X[y == k]
    e = fit(models=("rf", "combined"), hide=k)
    v = [(d.score(at[:, x.columns]) > 1).mean() for x, d in
         ((base, base.detectors["combined"]), (e, e.detectors["combined"]), (base, base.detectors["rf"]), (e, e.detectors["rf"]))]
    lines.append(f"| {traffic_generator.ATTACKS[k]} | {len(at)} | " + " | ".join(f"{a:.0%}" for a in v) + " |")
right = [g for g, _ in base.guess(X[y != "normal"][:, base.columns])]
lines += ["", f"The type shown next to an alert is right for {np.mean(np.array(right) == y[y != 'normal']):.1%} of anomaly windows.", "",
          "These numbers describe simulated traffic made by the same generator as the training data. They do not predict results on a real network."]
out = Path(__file__).resolve().parent.parent / "docs" / "EVALUATION.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
