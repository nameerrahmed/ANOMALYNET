"""Compare the pretrained BERT with our packet models on the same packets. Writes docs/PRETRAINED.md."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import dpkt
import numpy as np

from anomalynet import traffic_generator
from anomalynet.pcap_reader import read_capture
from anomalynet.features import packet_features
from anomalynet.ml_models import pretrained_bert
from anomalynet.ml_models.model_list import MODELS
from anomalynet.workbench import ATTACKS, Workbench

SEEDS, PER_TYPE, NORMAL = (93001, 93002), 25, 150


def main():
    bench = Workbench()
    exp = bench.experiments[bench.train("packet", "time", 2.0, [], list(MODELS), None, 0.01)["id"]]
    rng = np.random.default_rng(0)
    kinds, answers, flags = [], [], {k: [] for k in exp.detectors}
    for seed in SEEDS:
        data, labels = traffic_generator.mixed(seed, list(traffic_generator.ATTACKS), 2)
        cap = read_capture(data, "x", labels, limit=None)
        fits = pretrained_bert.usable(cap)
        picked = []
        for kind in ["normal", *traffic_generator.ATTACKS]:
            mine = np.flatnonzero(fits & (cap.labels == kind))
            n = min(len(mine), (NORMAL if kind == "normal" else PER_TYPE) // len(SEEDS))
            picked += rng.choice(mine, n, replace=False).tolist()
        reader = dpkt.pcap.UniversalReader(io.BytesIO(data))
        frames = [f for _, f in reader]
        texts = [(i, pretrained_bert.as_text(cap, i, frames[cap.frame[i] - 1], reader.datalink())) for i in picked]
        texts = [(i, t) for i, t in texts if t]
        X = packet_features(cap)[[i for i, _ in texts]][:, exp.columns]
        for k, d in exp.detectors.items():
            flags[k] += (d.score(X) > 1).tolist()
        kinds += [str(cap.labels[i]) for i, _ in texts]
        answers += [a for a, _ in pretrained_bert.classify([t for _, t in texts])]
        print("seed", seed, "done", flush=True)
    kinds, answers = np.array(kinds), np.array(answers)
    flags = {"Pretrained BERT": answers != "Normal"} | {MODELS[k].label: np.array(v) for k, v in flags.items()}
    attack = kinds != "normal"
    lines = ["# Pretrained BERT compared with our models", "",
             f"Model: `{pretrained_bert.NAME}`, used as published. Written by `backend/evaluate_bert.py`.", "",
             f"Same {len(kinds)} TCP packets with data for every model ({int(attack.sum())} from attacks), taken from new "
             "generated captures. All models judge single packets, which is harder than judging windows.", "",
             "| Model | Attack packets flagged | Normal packets flagged |", "|---|---|---|"]
    lines += [f"| {k} | {f[attack].mean():.0%} | {f[~attack].mean():.0%} |" for k, f in flags.items()]
    lines += ["", "## By attack", "", "| Attack | Packets | Flagged by BERT | Most common answer |", "|---|---|---|---|"]
    for k in sorted(set(kinds)):
        m = kinds == k
        names, n = np.unique(answers[m], return_counts=True)
        lines.append(f"| {ATTACKS.get(k, 'Normal traffic')} | {m.sum()} | {(answers[m] != 'Normal').mean():.0%} | "
                     f"{names[n.argmax()]} ({n.max()}) |")
    missing = [ATTACKS[k] for k in traffic_generator.ATTACKS if k not in set(kinds)]
    lines += ["", "Not judged, because these attacks have no TCP packets with data: " + ", ".join(missing) + ".", "",
              "The generated captures keep the first 320 bytes of each packet and fill payloads with made-up content, while "
              "the model learned from real payloads of other networks. The table shows how badly a model can carry over to "
              "traffic it was not trained on. It is not a verdict on the model within its own datasets."]
    out = Path(__file__).resolve().parent.parent / "docs" / "PRETRAINED.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
