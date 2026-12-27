"""Measure the background monitor on fresh captures: what it catches, how fast, how often it cries wolf.

The captures run through the same code as live traffic, only without waiting. Writes docs/LIVE.md.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one process per core instead
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from anomalynet import traffic_generator
from anomalynet.pcap_reader import read_capture
from anomalynet.live_monitor import RULES, Monitor
from anomalynet.workbench import ATTACKS, Workbench
from anomalynet.packet_sources import SourceEnded

NORMAL_SEEDS, ATTACK_SEEDS = (91001, 91002, 91003, 91004), (92001, 92002, 92003)


class Instant:
    """Hands out a capture in 0.1 s slices without waiting."""
    speed = 1.0

    def __init__(self, data: bytes):
        import io
        import dpkt
        reader = dpkt.pcap.UniversalReader(io.BytesIO(data))
        self.linktype = reader.datalink()
        packets = [(float(t), b) for t, b in reader]
        slot = [int((t - packets[0][0]) * 10) for t, _ in packets]
        self.slices, start = [], 0
        for i in range(1, len(packets) + 1):
            if i == len(packets) or slot[i] != slot[start]:
                self.slices.append(packets[start:i])
                start = i
        self.slices.reverse()

    def read(self):
        if not self.slices:
            raise SourceEnded
        return self.slices.pop()

    def dropped(self):
        return 0

    def close(self):
        pass


def watch(bench, data, sensitivity):
    m = Monitor(bench, notify=lambda *_: None)
    m.log_path = bench.data / f"evaluation-{os.getpid()}.jsonl"
    m.alerts.clear()
    m.open_source = lambda *_: Instant(data)
    m.start("replay:demo-normal", 2.0, sensitivity, notify=False)
    m.run.thread.join()
    assert m.run.phase == "finished", m.run.message
    m.log_path.unlink(missing_ok=True)
    return list(m.alerts.values())


def episodes(cap):
    """(type, first second, last second) of every injected attack."""
    ts, lab = cap.cols["ts"], cap.labels
    bad = np.flatnonzero(lab != "normal")
    cut = np.flatnonzero((np.diff(ts[bad]) > 4) | (lab[bad][1:] != lab[bad][:-1])) + 1
    return [(str(lab[e[0]]), ts[e[0]], ts[e[-1]]) for e in np.split(bad, cut) if len(e) >= 3]


def job(args):
    """All sensitivities on one capture."""
    kind, seed = args
    bench = Workbench()
    if kind == "normal":
        data, truth = traffic_generator.normal(seed, 3600)[0], []
    else:
        data, labels = traffic_generator.mixed(seed, list(traffic_generator.ATTACKS), 3, gap=(12, 20))
        truth = episodes(read_capture(data, "m", labels, limit=None))
    return truth, {name: [{"at": a["at"], "type": a["type"]} for a in watch(bench, data, name)] for name in RULES}


def main():
    Workbench().list_captures()  # generate missing files once, before the processes start
    jobs = [("normal", s) for s in NORMAL_SEEDS] + [("mixed", s) for s in ATTACK_SEEDS]
    with ProcessPoolExecutor(min(len(jobs), max(1, (os.cpu_count() or 2) - 2))) as pool:
        done = list(pool.map(job, jobs))
    normal, mixed = done[:len(NORMAL_SEEDS)], done[len(NORMAL_SEEDS):]
    truth = [t for t, _ in mixed]
    lines = ["# Background monitor: measured results", "",
             f"Simulated traffic with new seeds: {len(normal)} hours of normal traffic and "
             f"{sum(map(len, truth))} attacks. 2 s windows, checked every 0.5 s. Written by `backend/evaluate_live.py`.", "",
             "| Sensitivity | Attacks caught | Median delay | 90 % within | Right type | False alerts per hour | Alerts per caught attack |",
             "|---|---|---|---|---|---|---|"]
    missed_by = {}
    for name in RULES:
        false = sum(len(found[name]) for _, found in normal)
        delay, named, total, belongs, missed = [], 0, 0, 0, {}
        for eps, found in mixed:
            alerts = found[name]
            for kind, a, b in eps:
                total += 1
                mine = [r for r in alerts if a <= r["at"] <= b + 3]
                belongs += len(mine)
                if mine:
                    delay.append(mine[0]["at"] - a)
                    named += any(r["type"] == kind for r in mine)
                else:
                    missed[ATTACKS[kind]] = missed.get(ATTACKS[kind], 0) + 1
        missed_by[name] = missed
        lines.append(f"| {name} | {len(delay)} of {total} | {np.median(delay):.1f} s | {np.quantile(delay, .9):.1f} s | "
                     f"{named / len(delay):.0%} | {false / len(normal):.1f} | {belongs / len(delay):.2f} |")
        print(lines[-1], flush=True)
    lines += ["", "Missed attacks:", ""]
    lines += [f"- {n}: " + (", ".join(f"{k} ({v})" for k, v in m.items()) or "none") for n, m in missed_by.items()]
    lines += ["", "Delay is measured from the first attack packet and leaves out up to 0.3 s for collecting packets.",
              "Real networks are more varied than this generator. Expect more false alerts there, and let the monitor "
              "learn your normal traffic first."]
    out = Path(__file__).resolve().parent.parent / "docs" / "LIVE.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-8:]))


if __name__ == "__main__":
    sys.exit(main())
