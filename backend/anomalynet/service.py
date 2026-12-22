"""Holds captures and trained experiments in memory and answers the API's questions."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import tempfile
import threading
import uuid
from collections import Counter, OrderedDict
from pathlib import Path
from typing import IO

import dpkt
import numpy as np

from . import cic, pretrained, synth
from .capture import Capture, read_capture
from .features import (LEVELS, packet_features, window_bounds, window_features, window_labels)
from .models import MODELS
from .training import Experiment, train

DATA = Path(__file__).resolve().parent.parent / "data"
# Raise these after changing synth.py or capture.py, so cached files are rebuilt.
GENERATOR_VERSION = "3"
PARSER_VERSION = "3"
MAX_UPLOADS = 6
MAX_EXPERIMENTS = 12
MAX_ROWS = 2500

A = list(synth.ATTACKS)
# name: (seed, builder). Different seeds mean different hosts, ports and attack strengths.
GENERATED = {
    "train-normal": lambda: synth.normal(11, 2400),
    "train-mixed": lambda: synth.mixed(22, A, 4, gap=(6, 12)),
    "test": lambda: synth.mixed(333, A, 3, gap=(6, 12)),
    "test-normal": lambda: synth.normal(334, 600),
    "demo-mixed": lambda: synth.mixed(44, ["syn_flood", "port_scan", "retransmission_storm", "dns_tunnel"], 1, strength=0.55),
    "demo-retransmissions": lambda: synth.mixed(55, ["retransmission_storm"], 3, strength=0.7),
    "demo-faults": lambda: synth.mixed(77, ["broadcast_storm", "zero_window", "rst_injection", "slowloris", "data_exfiltration"], 1, strength=0.6),
    "demo-normal": lambda: synth.normal(66, 120),
}
DEMOS = {
    "demo-mixed": ("Four incidents", "SYN flood, port scan, retransmission storm and DNS tunnel in normal traffic"),
    "demo-retransmissions": ("Retransmission trouble", "Three bursts of heavy packet loss"),
    "demo-faults": ("Faults and slow attacks", "Broadcast storm, stalled receiver, RST injection, Slowloris and a large upload"),
    "demo-normal": ("Quiet network", "Normal traffic only, to see false alarms"),
}


# Which captures play which part, per traffic source. CIC files come from cic.py.
SOURCES = {
    "generated": {"normal": ["train-normal"], "mixed": ["train-mixed"], "test": ["test", "test-normal"]},
    "cic": {"normal": ["cic-normal"], "mixed": ["cic-mixed"], "test": ["cic-test"]},
}
ATTACKS = {**synth.ATTACKS, **cic.ATTACKS}


class NotFound(KeyError):
    pass


class Workbench:
    def __init__(self, data_dir: Path = DATA):
        self.data = data_dir
        self.lock = threading.RLock()
        self.captures: dict[str, Capture] = {}
        self.uploads: OrderedDict[str, dict] = OrderedDict()
        self.files: dict[str, IO[bytes]] = {}  # raw uploads as temporary files, deleted when closed
        self.experiments: OrderedDict[str, Experiment] = OrderedDict()
        self.rows: OrderedDict[tuple, tuple] = OrderedDict()

    # --- captures ---------------------------------------------------------
    def pcap_path(self, name: str) -> Path:
        """Path of a generated capture, creating it on first use."""
        if name not in GENERATED:
            raise NotFound("That capture does not exist.")
        path = self.data / f"{name}-v{GENERATOR_VERSION}.pcap"
        labels = path.with_suffix(".labels.json")
        with self.lock:
            if not (path.exists() and labels.exists()):
                self.data.mkdir(parents=True, exist_ok=True)
                pcap, lab = GENERATED[name]()
                labels.write_text(json.dumps(lab))
                path.write_bytes(pcap)
        return path

    def capture(self, cid: str) -> Capture:
        with self.lock:
            if cid not in self.captures and cid.startswith("cic-"):
                path = self.data / "cic" / f"{cid}.npz"
                if not path.exists():
                    raise NotFound("CIC-IDS2017 has not been imported yet.")
                self.captures[cid] = Capture.load(path)
            if cid not in self.captures and re.fullmatch(r"learned-\d+", cid):
                path = self.data / f"{cid}.npz"
                if not path.exists():
                    raise NotFound("The learned traffic does not exist any more.")
                self.captures[cid] = Capture.load(path)
            if cid not in self.captures:
                path = self.pcap_path(cid)
                parsed = path.with_suffix(f".parsed{PARSER_VERSION}.npz")
                if parsed.exists():
                    cap = Capture.load(parsed)
                else:
                    labels = json.loads(path.with_suffix(".labels.json").read_text())
                    cap = read_capture(path.read_bytes(), cid, labels, limit=None)
                    cap.save(parsed)
                self.captures[cid] = cap
            return self.captures[cid]

    def has_cic(self) -> bool:
        return all((self.data / "cic" / f"{c}.npz").exists() for part in SOURCES["cic"].values() for c in part)

    def remove(self, cid: str):
        with self.lock:
            if cid not in self.uploads:
                raise NotFound("That upload does not exist.")
            self._forget(cid)

    def forget(self, cid):
        with self.lock:
            self._forget(cid)

    def _forget(self, cid):
        self.uploads.pop(cid, None)
        self.captures.pop(cid, None)
        if cid in self.files:
            self.files.pop(cid).close()
        for k in [k for k in self.rows if k[0] == cid]:
            del self.rows[k]

    def upload(self, data: bytes, name: str) -> dict:
        cap = read_capture(data, name)
        cid = "upload-" + hashlib.sha256(data).hexdigest()[:12]
        with self.lock:
            self.captures[cid] = cap
            if cid not in self.files:
                self.files[cid] = tempfile.TemporaryFile()
                self.files[cid].write(data)
            self.uploads[cid] = self.describe(cid, cap, name, "Your capture", "upload")
            self.uploads.move_to_end(cid)
            while len(self.uploads) > MAX_UPLOADS:
                self._forget(next(iter(self.uploads)))
            return self.uploads[cid]

    @staticmethod
    def describe(cid, cap, title, about, source):
        c = cap.cols
        return {
            "id": cid, "title": title, "about": about, "source": source,
            "packets": len(cap), "duration": cap.duration, "bytes": int(c["length"].sum()),
            "hosts": len(set(cap.src.tolist()) | set(cap.dst.tolist())),
            "truncated": cap.truncated, "skipped": cap.skipped,
            "protocols": {k: int((c["proto"] == p).sum()) for k, p in
                          (("TCP", 6), ("UDP", 17), ("ICMP", 1), ("ARP", -1))}
            | {"Other": int((~np.isin(c["proto"], (6, 17, 1, -1))).sum())},
            "retransmissions": int(c["retrans"].sum()),
        }

    def list_captures(self):
        with self.lock:
            demos = [self.describe(k, self.capture(k), t, a, "demo") for k, (t, a) in DEMOS.items()]
            return list(reversed(self.uploads.values())) + demos

    # --- features ---------------------------------------------------------
    def features(self, cid: str, level: str, mode: str, size: float):
        """(all feature columns, row bounds) for one capture, cached."""
        key = (cid, level) if level == "packet" else (cid, level, mode, size)
        with self.lock:
            if key in self.rows:
                self.rows.move_to_end(key)
                return self.rows[key]
            cap = self.capture(cid)
            if level == "packet":
                out = packet_features(cap), [(i, i + 1) for i in range(len(cap))]
            else:
                bounds = window_bounds(cap, mode, size)
                out = window_features(cap, bounds, mode, size), bounds
            self.rows[key] = out
            while len(self.rows) > 24:
                self.rows.popitem(last=False)
            return out

    def labels(self, cid, level, bounds):
        cap = self.capture(cid)
        return cap.labels if level == "packet" else window_labels(cap, bounds)

    # --- experiments --------------------------------------------------------
    def train(self, level, mode, size, features, models, holdout, fpr, baseline=None,
              train_on="generated", test_on="generated") -> dict:
        all_feats = LEVELS[level]
        wanted = set(features) if features else {f.key for f in all_feats}
        columns = [i for i, f in enumerate(all_feats) if f.key in wanted]
        feats = [all_feats[i] for i in columns]
        if len(feats) < 2:
            raise ValueError("Choose at least two features.")
        models = [m for m in MODELS if m in models]
        if not models:
            raise ValueError("Choose at least one model.")
        config = {"level": level, "mode": mode, "size": size, "features": [f.key for f in feats],
                  "models": models, "holdout": holdout or None, "fpr": fpr, "baseline": baseline,
                  "train_on": train_on, "test_on": test_on}
        if "cic" in (train_on, test_on) or train_on == "both":
            if not self.has_cic():
                raise ValueError("CIC-IDS2017 has not been imported yet. See the README for the import command.")
        with self.lock:
            for e in self.experiments.values():
                if e.config == config:
                    self.experiments.move_to_end(e.id)
                    return self.report(e)

            def rows(cid):
                return self.features(cid, level, mode, size)[0][:, columns]

            def labeled(cids):
                kinds = [self.labels(c, level, self.features(c, level, mode, size)[1]).astype(str) for c in cids]
                return np.vstack([rows(c) for c in cids]), np.concatenate(kinds)

            sources = ["generated", "cic"] if train_on == "both" else [train_on]
            normal = [rows(c) for s in sources for c in SOURCES[s]["normal"]]
            own_rows = 0
            if baseline:
                own = rows(baseline)
                own_rows = len(own)
                if own_rows < 20:
                    raise ValueError(
                        f"That capture gives only {own_rows} {level}s. Use a longer one, or smaller windows: 20 are needed.")
                normal.append(own)
            mixed_X, mixed_y = labeled([c for s in sources for c in SOURCES[s]["mixed"]])
            test_X, test_y = labeled(SOURCES[test_on]["test"])
            e = train(uuid.uuid4().hex[:10], level, config, feats, columns, normal, mixed_X, mixed_y,
                      test_X, test_y, own_rows, folds=4 if level == "window" else 2)
            self.experiments[e.id] = e
            while len(self.experiments) > MAX_EXPERIMENTS:
                self.experiments.popitem(last=False)
            return self.report(e)

    def experiment(self, eid) -> Experiment:
        with self.lock:
            if eid not in self.experiments:
                raise NotFound("These trained models are no longer in memory. Train them again.")
            self.experiments.move_to_end(eid)  # models in use are the last to be dropped
            return self.experiments[eid]

    @staticmethod
    def report(e: Experiment) -> dict:
        return {"id": e.id, "level": e.level, "config": e.config, "summary": e.summary,
                "features": [{"key": f.key, "label": f.label} for f in e.feats], "results": e.results}

    # --- analysis -------------------------------------------------------------
    def _scored(self, cid, eid, model):
        e = self.experiment(eid)
        if model not in e.detectors:
            raise NotFound("That model was not part of this training run.")
        c = e.config
        X, bounds = self.features(cid, e.level, c["mode"], c["size"])
        return e, e.detectors[model], X[:, e.columns], bounds

    def analyze(self, cid, eid, model) -> dict:
        cap = self.capture(cid)
        e, det, X, bounds = self._scored(cid, eid, model)
        if not len(X):
            raise ValueError("This capture is too short for the chosen window size.")
        s = det.score(X)
        flagged = s > 1
        ts = cap.cols["ts"]
        t0 = ts[0]
        labels = self.labels(cid, e.level, bounds) if cap.labels is not None else None

        # Keep every alert that fits, the strongest first, and thin out the normal rows.
        alerts = np.flatnonzero(flagged)
        alerts = alerts[np.argsort(-s[alerts], kind="stable")][: MAX_ROWS * 2 // 3]
        calm = np.flatnonzero(~flagged)
        room = MAX_ROWS - len(alerts)
        if len(calm) > room:
            calm = calm[np.linspace(0, len(calm) - 1, room).astype(int)]
        keep = np.sort(np.concatenate([alerts, calm]))

        guesses = dict(zip(alerts.tolist(), e.guess(X[alerts])))
        rows = []
        for i in keep.tolist():
            a, b = bounds[i]
            g, p = guesses.get(i, ("", 0.0))
            rows.append({"i": i, "start": float(ts[a] - t0), "end": float(ts[b - 1] - t0), "n": b - a,
                         "score": float(s[i]), "flagged": bool(flagged[i]), "guess": g, "guess_p": p,
                         "label": None if labels is None else str(labels[i])})
        out = {"level": e.level, "total": len(X), "flagged": int(flagged.sum()),
               "shown": len(rows), "rows": rows, "truth": None}
        if labels is not None:
            y = (labels != "normal") & (labels != "")
            out["truth"] = {"attacks": int(y.sum()), "caught": int((y & flagged).sum()),
                            "false_alarms": int((flagged & (labels == "normal")).sum())}
        return out

    def alerts_csv(self, cid, eid, model) -> str:
        """Every alert of a capture, not only the ones the page shows."""
        cap = self.capture(cid)
        e, det, X, bounds = self._scored(cid, eid, model)
        s = det.score(X) if len(X) else np.zeros(0)
        hit = np.flatnonzero(s > 1)
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["start_s", "end_s", "first_frame", "last_frame", "packets", "score", "looks_like", "top_feature"])
        ts, keys = cap.cols["ts"], [f.label for f in e.feats]
        for i, (g, _) in zip(hit.tolist(), e.guess(X[hit])):
            a, b = bounds[i]
            top = keys[int(np.argmax(det.explain(X[i], e.typical)))] if len(hit) <= 500 else ""
            w.writerow([f"{ts[a] - ts[0]:.3f}", f"{ts[b - 1] - ts[0]:.3f}", cap.frame[a], cap.frame[b - 1], b - a,
                        f"{s[i]:.3f}", ATTACKS.get(g, ""), top])
        return out.getvalue()

    def detail(self, cid, eid, model, index) -> dict:
        cap = self.capture(cid)
        e, det, X, bounds = self._scored(cid, eid, model)
        if not 0 <= index < len(X):
            raise NotFound("That row does not exist.")
        x = X[index]
        effect = det.explain(x, e.typical)
        order = np.argsort(-effect)
        a, b = bounds[index]
        first, last = (max(0, a - 12), min(len(cap), b + 12)) if e.level == "packet" else (a, b)
        g, p = e.guess(x[None])[0]
        return {
            "i": index, "score": float(det.score(x[None])[0]), "guess": g, "guess_p": p,
            "features": [{"key": e.feats[j].key, "label": e.feats[j].label, "about": e.feats[j].about,
                          "unit": e.feats[j].unit, "value": float(x[j]), "typical": float(e.typical[j]),
                          "low": float(e.low[j]), "high": float(e.high[j]), "effect": float(effect[j])}
                         for j in order],
            "packets": self._packets(cap, first, min(last, first + 400), a, b),
            "packet_total": last - first,
        }

    def _frames(self, cid, wanted: set[int]) -> tuple[int, dict[int, bytes]]:
        """(link type, raw frames by frame number), read again from the file."""
        with self.lock:
            if cid in self.files:
                self.files[cid].seek(0)
                data = self.files[cid].read()
            else:
                data = self.pcap_path(cid).read_bytes()
        reader, out = dpkt.pcap.UniversalReader(io.BytesIO(data)), {}
        for number, (_, frame) in enumerate(reader, 1):
            if number in wanted:
                out[number] = frame
                if len(out) == len(wanted):
                    break
        return reader.datalink(), out

    def second_opinion(self, cid, eid, model, index) -> dict:
        """What the pretrained BERT says about a sample of the packets in one row."""
        if not pretrained.installed():
            raise ValueError("The pretrained model is not installed. See the README for the download command.")
        cap = self.capture(cid)
        bounds = self._scored(cid, eid, model)[3]
        if not 0 <= index < len(bounds):
            raise NotFound("That row does not exist.")
        a, b = bounds[index]
        fits = a + np.flatnonzero(pretrained.usable(cap)[a:b])
        picked = fits
        if len(fits) > pretrained.MAX_PACKETS:
            picked = fits[np.linspace(0, len(fits) - 1, pretrained.MAX_PACKETS).astype(int)]
        linktype, frames = self._frames(cid, {int(cap.frame[i]) for i in picked}) if len(picked) else (1, {})
        texts = {int(i): pretrained.as_text(cap, i, frames[int(cap.frame[i])], linktype)
                 for i in picked if int(cap.frame[i]) in frames}
        texts = {i: t for i, t in texts.items() if t}
        verdicts = [{"frame": int(cap.frame[i]), "label": label, "share": p}
                    for i, (label, p) in zip(texts, pretrained.classify(list(texts.values())))]
        counts = Counter(v["label"] for v in verdicts)
        return {"packets": b - a, "usable": len(fits), "asked": len(verdicts), "verdicts": verdicts,
                "labels": [{"label": k, "count": n} for k, n in counts.most_common()]}

    @staticmethod
    def _packets(cap, first, last, a, b):
        c, t0 = cap.cols, cap.cols["ts"][0]
        names = {6: "TCP", 17: "UDP", 1: "ICMP", -1: "ARP"}
        bits = ((2, "SYN"), (1, "FIN"), (4, "RST"), (8, "PSH"), (16, "ACK"), (32, "URG"))
        out = []
        for i in range(first, last):
            proto = int(c["proto"][i])
            notes = [n for k, n in (("retrans", "Retransmission"), ("dupack", "Duplicate ACK"),
                                    ("ooo", "Out of order"), ("arp_conflict", "ARP conflict"),
                                    ("frag", "Fragment"), ("land", "Same source and target"),
                                    ("unasked", "Unrequested reply")) if c[k][i]]
            fl = int(c["flags"][i])
            if proto == 6 and fl == 0:
                notes.append("NULL flags")
            elif fl & 41 == 41:
                notes.append("XMAS flags")
            out.append({
                "frame": int(cap.frame[i]), "t": float(c["ts"][i] - t0), "src": str(cap.src[i]),
                "dst": str(cap.dst[i]), "sport": int(c["sport"][i]), "dport": int(c["dport"][i]),
                "proto": names.get(proto, str(proto)), "length": int(c["length"][i]),
                "flags": " ".join(n for bit, n in bits if fl & bit), "notes": notes,
                "focus": a <= i < b,
            })
        return out
