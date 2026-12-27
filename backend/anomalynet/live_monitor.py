"""Background monitor: reads packets as they arrive and raises alerts within seconds.

Every quarter window the last `size` seconds are turned into the same 39 features the models were
trained on, and scored. One loud window is not enough for an alert: checked twice a second, even a
1 % false-alarm rate would ring all day. RULES says how many checks in a row must be over which line.

Run       one monitoring session: learn (optional) -> watch -> score -> open and close alerts
Monitor   starts and stops sessions, stores alerts and settings, sends notifications
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from dataclasses import replace

import numpy as np

from . import packet_sources, traffic_generator
from .pcap_reader import MAX_PACKETS, NUMERIC, CaptureError, Parser, read_capture, to_capture
from .features import window_bounds, window_features
from .ml_models.attack_type_classifier import train_attack_type_classifier
from .ml_models.learned_limits import LearnedLimits
from .ml_models.model_list import MODELS
from .windows_notification import toast
from .packet_table import packet_table
from .workbench import ATTACKS, DEMOS, SOURCES, NotFound, Workbench
from .packet_sources import SourceEnded, SourceLost

log = logging.getLogger("anomalynet.live")

# sensitivity: (checks in a row, score needed)
RULES = {"high": (2, 1.0), "balanced": (3, 1.25), "low": (3, 2.0)}
LEARNED_RULES = {"high": (2, 1.0), "balanced": (3, 1.0), "low": (3, 1.25)}  # for the scores of learned_limits.py
LEARN_BLOCK = 30       # seconds; long recordings are thinned by leaving out whole blocks
QUIET_CHECKS = 10      # an alert ends after this many calm checks
SETTLE = 0.15          # packets may arrive this late
MAX_WINDOW = 60_000    # packets kept for one window during a flood
MAX_ALERTS = 300
MIN_LEARN_WINDOWS = 60
FORGET_AFTER = 1800    # seconds until a silent connection is dropped
RETRY = 5
TOAST_GAP = 15


def _top(names) -> str:
    return Counter(names.tolist()).most_common(1)[0][0]


class Run:
    """One monitoring session. It owns its state, so a stopped session can never disturb the next one."""

    def __init__(self, monitor: "Monitor", source: str, title: str, size: float, sensitivity: str,
                 learn: float, notify: bool, speed: float):
        self.monitor, self.bench = monitor, monitor.bench
        self.source, self.title, self.size = source, title, size
        self.sensitivity, self.learn, self.notify, self.speed = sensitivity, learn, notify, speed
        self.halt = threading.Event()
        self.need, self.line = RULES[sensitivity]
        self.phase, self.message = "preparing", ""
        self.started = time.time()
        self.packets = self.checks = self.dropped = 0
        self.progress = 0.0
        self.history: deque = deque(maxlen=240)
        self.open: list[dict] = []
        self.injected: deque = deque()          # simulated rows still to come: (seconds from start, row, src, dst)
        self.injection: dict | None = None      # what the page shows about the latest injection
        self.thread = threading.Thread(target=self._main, daemon=True, name="monitor")

    # --- life cycle -------------------------------------------------------
    def _main(self):
        try:
            baseline = self._learn() if self.learn else self.monitor.learned_for(self.source)
            if self.halt.is_set():
                return
            self.phase, self.progress = "preparing", 0.0
            # The plain 2 s setup equals the page's default, so its trained models are reused.
            report = self.bench.train("window", "time", self.size, [], ["combined"] if baseline else list(MODELS),
                                      None, 0.01, baseline)
            self.exp = self.bench.experiment(report["id"])
            self.det = self.exp.detectors["combined"]
            if baseline:
                self._use_limits(baseline)
            self._reading(self._watch)
        except SourceEnded:
            self.phase, self.progress = "finished", 1.0
        except (CaptureError, ValueError) as e:
            self.phase, self.message = "error", str(e)
        except Exception:
            log.exception("monitor stopped")
            self.phase, self.message = "error", "The monitor stopped because of an internal error. See the server window."
        finally:
            self._close_alerts(everything=True)

    def _use_limits(self, baseline: str):
        """Judge this network by its own limits. See ml_models/learned_limits.py for the reason."""
        def rows(cid):
            return self.bench.features(cid, "window", "time", self.size)[0][:, self.exp.columns]

        own = rows(baseline)
        self.det = limits = LearnedLimits(self.exp.feats, own, np.vstack([rows(c) for c in SOURCES["generated"]["normal"]]))
        self.need, self.line = LEARNED_RULES[self.sensitivity]
        # Name attack types by what goes beyond the limits, so that the busy background does not confuse the names.
        X, kinds = [], []
        for cid in SOURCES["generated"]["mixed"]:
            X.append(rows(cid))
            kinds.append(self.bench.labels(cid, "window", self.bench.features(cid, "window", "time", self.size)[1]).astype(str))
        X, kinds = np.vstack(X), np.concatenate(kinds)
        clear = (kinds != "") & (kinds != "normal") & (limits.score(X) > 0.8)
        self.exp = replace(self.exp, scaler=limits, typical=np.median(own, axis=0), low=np.quantile(own, 0.05, axis=0),
                           high=np.quantile(own, 0.95, axis=0),
                           type_classifier=train_attack_type_classifier(limits, X[clear], kinds[clear]))

    def _reading(self, work):
        """Run `work` on the opened source, and reconnect when the adapter goes away."""
        while not self.halt.is_set():
            src = None
            try:
                src = self.monitor.open_source(self.source, self.speed)
                return work(src)
            except (SourceLost, OSError) as e:
                self.phase, self.message = "reconnecting", str(e)
                self._close_alerts(everything=True)
            finally:
                if src:
                    src.close()
            self.halt.wait(RETRY)

    # --- learning -----------------------------------------------------------
    def _learn(self) -> str | None:
        rows: list = []
        began = None  # the clock starts once the adapter is open
        every = 1     # keep one block out of this many

        def kept(ts):
            return int((ts - rows[0][0][0]) // LEARN_BLOCK) % every == 0

        def collect(src):
            nonlocal began, every
            began = began or time.monotonic()
            self.phase, self.message = "learning", ""
            parser = Parser(src.linktype)
            while not self.halt.is_set():
                self.progress = min(1.0, (time.monotonic() - began) / (self.learn * 60))
                if self.progress >= 1:
                    return
                # A busy network fills the memory long before the time is up: keep samples from the whole period.
                while len(rows) >= MAX_PACKETS and every < 4096:
                    every *= 2
                    rows[:] = [r for r in rows if kept(r[0][0])]
                if len(rows) >= MAX_PACKETS:
                    return
                for ts, buf in src.read():
                    self.packets += 1
                    got = parser.add(max(ts, rows[-1][0][0]) if rows else ts, buf)
                    if got and (not rows or kept(got[0][0])):
                        rows.append(got)

        self._reading(collect)
        if self.halt.is_set():
            return None
        cap = to_capture("learned", [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
                         range(1, len(rows) + 1)) if rows else None
        n = len(window_bounds(cap, "time", self.size)) if cap else 0
        if n < MIN_LEARN_WINDOWS:
            raise ValueError(f"Only {n} windows held enough traffic to learn from; {MIN_LEARN_WINDOWS} are needed. "
                             "Learn for longer, and use the network normally meanwhile.")
        return self.monitor.keep_learned(cap, self.source, self.title, self.learn)

    # --- watching -------------------------------------------------------------
    def _watch(self, src):
        """The main loop: read new packets, keep the latest ones, and score them every quarter window."""
        self.phase, self.message = "watching", ""
        size, hop = self.size, self.size / 4
        need, line = self.need, self.line
        parser = Parser(src.linktype)
        ring: deque = deque(maxlen=MAX_WINDOW)  # the latest packets; old ones fall out
        last_ts = None              # time of the newest packet
        due = None                  # time of the next check
        seen_at = 0.0               # our own clock when the newest packet came
        streak = 0                  # suspicious checks in a row
        number = 0                  # packets counted so far
        inject_from = None          # start of a simulated attack
        tidy = time.monotonic() + 60  # next clean-up

        while not self.halt.is_set():
            # 1. Read and parse the packets that arrived.
            batch = src.read()
            mono = time.monotonic()
            fresh = []
            for ts, buf in batch:
                if last_ts is not None and ts < last_ts:
                    if last_ts - ts > 5:  # the computer's clock was set back: start over
                        ring.clear()
                        parser = Parser(src.linktype)
                        due = None
                        fresh.clear()
                    else:
                        ts = last_ts
                last_ts = ts
                if due is None:
                    due = ts + size
                number += 1
                got = parser.add(ts, buf)
                if got:
                    fresh.append((got, number))
            self.packets += len(batch)
            if batch:
                seen_at = mono
            if due is None:
                continue

            # 2. Add simulated packets, if an attack is being injected, and keep everything in the ring.
            # Packet time, carried on by our own clock while the network is silent.
            now = last_ts + (mono - seen_at) * src.speed - SETTLE
            if self.injected:
                inject_from = inject_from or now
                fresh += self._due_injected(inject_from, now)
                fresh.sort(key=lambda r: r[0][0][0])
            else:
                inject_from = None
            for (row, a, b), k in fresh:
                ts = max(row[0], ring[-1][0][0][0]) if ring else row[0]
                ring.append((((ts, *row[1:]), a, b), k))
            # 3. Score the last window at every check that is due.
            if now >= due:
                n = math.floor((now - due) / hop) + 1
                ends = due + hop * np.arange(max(0, n - 40), n)  # after a long pause, only the latest checks
                due += hop * n
                for end, score, cap in self._score(ring, ends):
                    hit = score is not None and score > line
                    streak = streak + 1 if hit else 0
                    self._judge(hit, streak >= need, score, cap, float(end))
                    self.checks += 1
                    self.history.append({"t": time.time() - (now - end) / src.speed, "score": score, "hit": hit,
                                         "pps": 0 if cap is None else len(cap) / size})
                while ring and ring[0][0][0][0] <= due - size - hop:
                    ring.popleft()
            # 4. Once a minute, forget connections that went silent.
            if mono > tidy:
                tidy = mono + 60
                crowded = len(parser.last_seen) > 200_000  # a flood with random senders
                parser.forget(last_ts - (60 if crowded else FORGET_AFTER))
                self.dropped = src.dropped()
            self.progress = getattr(src, "progress", 0.0)

    def _due_injected(self, start, now):
        """Simulated rows whose time has come. Frame number 0 marks them."""
        out = []
        while self.injected and start + self.injected[0][0] <= now:
            after, row, src, dst = self.injected.popleft()
            out.append((((start + after, *row[1:]), src, dst), 0))
        if out and self.injection["began"] is None:
            self.injection["began"] = time.time()
        if not self.injected:
            self.injection["ended"] = time.time()
        return out

    def _score(self, ring, ends):
        """(end, score, packets) for every due check. Too little traffic gives a score of None."""
        if not ring:
            return [(e, None, None) for e in ends]
        items = list(ring)
        ts = np.array([r[0][0][0] for r in items])
        a = np.searchsorted(ts, ends - self.size, "right")
        b = np.searchsorted(ts, ends, "right")
        out = []
        for e, i, j in zip(ends, a, b):
            if j - i < 5:
                out.append((e, None, None))
                continue
            part = items[i:j]
            cap = to_capture("live", [p[0][0] for p in part], [p[0][1] for p in part], [p[0][2] for p in part],
                             [p[1] for p in part])
            x = window_features(cap, [(0, len(cap))], "time", self.size)[:, self.exp.columns]
            out.append((e, float(self.det.score(x)[0]), cap))
        return out

    # --- alerts -----------------------------------------------------------------
    def _judge(self, hit, confirmed, score, cap, at):
        """Open, update or close alerts after one check. confirmed: enough suspicious checks in a row."""
        for a in self.open:
            a["calm"] += 1
        if hit and (self.open or confirmed):
            x = window_features(cap, [(0, len(cap))], "time", self.size)[:, self.exp.columns]
            kind, p = self.exp.guess(x)[0]
            alert = self._match(kind, p) or self._new_alert(kind, at)
            alert["calm"] = 0
            fake = int((cap.frame == 0).sum())
            if fake >= 3:
                alert["record"]["simulated"] = True
            alert["checks"] += 1
            alert["votes"][kind] += p
            rec = alert["record"]
            rec["type"] = alert["votes"].most_common(1)[0][0]
            rec["share"] = alert["votes"][rec["type"]] / alert["checks"]
            rec["last"] = time.time()
            if score > 1.2 * rec["score"]:
                rec["score"] = score
                self._describe(rec, x[0], cap)
            self.monitor.publish(rec, new=alert["checks"] == 1, toast=self.notify)
            if fake >= 3 and alert["checks"] == 1 and self.injection["found"] is None:
                self.injection["found"] = {"after": max(0.0, time.time() - self.injection["began"]), "id": rec["id"]}
        self._close_alerts()

    def _match(self, kind, p):
        """The open alert this check belongs to. A clearly different type for a whole window is a new one."""
        if not self.open:
            return None
        for a in self.open:
            if a["record"]["type"] == kind:
                a["other"] = 0
                return a
        a = self.open[-1]
        a["other"] = a["other"] + 1 if p >= 0.5 and a["checks"] >= 4 else 0
        return a if a["other"] < 5 else None

    def _new_alert(self, kind, at):
        now = time.time()
        rec = {"id": uuid.uuid4().hex[:12], "source": self.title, "replay": self.source.startswith("replay:"),
               "simulated": False,
               "at": at, "opened": now, "last": now, "ended": None, "type": kind, "share": 0.0, "score": 0.0,
               "sender": "", "target": "", "window": self.size, "features": [], "packets": [], "packet_total": 0}
        alert = {"record": rec, "votes": Counter(), "calm": 0, "checks": 0, "other": 0}
        self.open.append(alert)
        return alert

    def _describe(self, rec, x, cap):
        """Store why this window is unusual: the top features, the busiest hosts and the packets."""
        e = self.exp
        effect = self.det.explain(x, e.typical)
        rec["features"] = [
            {"key": f.key, "label": f.label, "about": f.about, "unit": f.unit, "value": float(x[j]),
             "typical": float(e.typical[j]), "low": float(e.low[j]), "high": float(e.high[j]), "effect": float(effect[j])}
            for j in np.argsort(-effect)[:6] for f in [e.feats[j]]]
        rec["sender"], rec["target"] = _top(cap.src), _top(cap.dst)
        rec["packets"] = packet_table(cap, 0, min(len(cap), 100), 0, len(cap))
        rec["packet_total"] = len(cap)

    def _close_alerts(self, everything=False):
        for a in [a for a in self.open if everything or a["calm"] >= QUIET_CHECKS]:
            self.open.remove(a)
            a["record"]["ended"] = a["record"]["last"]
            self.monitor.publish(a["record"], closed=True)


class Monitor:
    def __init__(self, bench: Workbench, notify=toast):
        self.bench, self.notifier = bench, notify
        self.lock = threading.RLock()
        self.run: Run | None = None
        self.alerts: OrderedDict[str, dict] = OrderedDict()
        self.last_toast = 0.0
        self.log_path = bench.data / "live-alerts.jsonl"
        self.settings_path = bench.data / "live.json"
        self.learned_path = bench.data / "learned.json"
        self._load_alerts()

    # --- sources ----------------------------------------------------------------
    def sources(self) -> dict:
        return {
            "npcap": packet_sources.npcap_installed(),
            "adapters": packet_sources.adapters(),
            "replays": [{"id": "replay:" + k, "title": t, "about": a} for k, (t, a) in DEMOS.items()],
            "learned": self._read(self.learned_path),
        }

    def open_source(self, source: str, speed: float):
        kind, _, name = source.partition(":")
        if kind == "replay":
            return packet_sources.Replay(self.bench.pcap_path(name).read_bytes(), speed)
        return packet_sources.Adapter(name)

    def _title(self, source: str) -> str:
        s = self.sources()
        for x in s["adapters"] + s["replays"]:
            if x["id"] == source:
                return x["title"]
        if source.startswith("adapter:") and not s["npcap"]:
            raise ValueError("Npcap is not installed, so this computer's traffic cannot be read yet.")
        raise ValueError("That network adapter or example capture does not exist.")

    # --- control ------------------------------------------------------------------
    def start(self, source, size=2.0, sensitivity="balanced", learn=0.0, notify=True, speed=1.0, title=None):
        title = title or self._title(source)
        replay = source.startswith("replay:")
        if learn and replay:
            raise ValueError("Learning needs a network adapter. The example captures are not your network.")
        with self.lock:
            self._halt()
            self.run = Run(self, source, title, size, sensitivity, learn, notify, speed if replay else 1.0)
            self.run.thread.start()
            if not replay:
                self._write(self.settings_path, {"source": source, "title": title, "size": size,
                                                 "sensitivity": sensitivity, "notify": notify, "active": True})
        return self.status()

    def stop(self):
        with self.lock:
            self._halt()
            self.run = None
            s = self._read(self.settings_path)
            if s and s.get("active"):
                self._write(self.settings_path, {**s, "active": False})
        return self.status()

    def shutdown(self):
        """The server is closing: end open alerts, but keep "active", so the next start resumes."""
        with self.lock:
            run = self.run
            self._halt()
        if run:
            run.thread.join(3)

    def inject(self, kind: str, strength: float) -> dict:
        """Mix a simulated attack into the packets being watched. Nothing is sent over the network."""
        if kind not in traffic_generator.ATTACKS:
            raise ValueError("Unknown attack type.")
        with self.lock:
            run = self.run
            if run is None or run.phase != "watching":
                raise ValueError("Start watching first, then inject an attack.")
            if run.injected:
                raise ValueError("The previous simulated attack is still running.")
            data, labels = traffic_generator.mixed(time.time_ns() % 2**31, [kind], 1, dur=(8, 10), gap=(1, 2), strength=strength)
            cap = read_capture(data, "injected", labels)
            rows = np.column_stack([cap.cols[c] for c in NUMERIC])
            picked = np.flatnonzero(cap.labels == kind)
            first = rows[picked[0], 0]
            run.injection = {"kind": kind, "strength": strength, "packets": len(picked),
                             "began": None, "ended": None, "found": None}
            run.injected.extend((rows[i, 0] - first, rows[i].tolist(), str(cap.src[i]), str(cap.dst[i])) for i in picked)
        return self.status()

    def _halt(self):
        if self.run:
            self.run.halt.set()

    def resume(self):
        """Continue watching after a restart, if an adapter was being watched."""
        s = self._read(self.settings_path)
        if s and s.get("active") and not self.run:
            try:
                self.start(s["source"], s["size"], s["sensitivity"], notify=s["notify"], title=s["title"])
            except (KeyError, ValueError):
                log.exception("could not resume monitoring")

    def status(self) -> dict:
        with self.lock:
            r = self.run
            state = {"phase": "off"} if r is None else {
                "phase": r.phase, "message": r.message, "source": r.source, "title": r.title, "size": r.size,
                "sensitivity": r.sensitivity, "notify": r.notify, "speed": r.speed, "started": r.started,
                "packets": r.packets, "checks": r.checks, "dropped": r.dropped, "progress": r.progress,
                "injection": r.injection and dict(r.injection), "line": r.line, "history": list(r.history.copy()),
            }
            brief = [{k: v for k, v in a.items() if k not in ("features", "packets")}
                     for a in reversed(self.alerts.values())]
            return {**state, "now": time.time(), "alerts": brief}

    # --- alerts ---------------------------------------------------------------------
    def publish(self, rec: dict, new=False, closed=False, toast=False):
        with self.lock:
            if not new and rec["id"] not in self.alerts:
                return  # the list was cleared meanwhile
            self.alerts[rec["id"]] = dict(rec)
            while len(self.alerts) > MAX_ALERTS:
                self.alerts.popitem(last=False)
            if new or closed:
                try:
                    with self.log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                except OSError:
                    log.exception("alert could not be saved")
            ring = new and toast and time.monotonic() - self.last_toast > TOAST_GAP
            if ring:
                self.last_toast = time.monotonic()
        if ring:
            self.notifier(self.headline(rec) + (" (simulated)" if rec["simulated"] else ""), f"{rec['sender']} to {rec['target']} on {rec['source']}")

    @staticmethod
    def headline(rec) -> str:
        return ATTACKS.get(rec["type"], "Unusual traffic") if rec["share"] >= 0.5 else "Unusual traffic"

    def alert(self, aid: str) -> dict:
        with self.lock:
            if aid not in self.alerts:
                raise NotFound("That alert does not exist any more.")
            return self.alerts[aid]

    def clear(self):
        with self.lock:
            self.alerts.clear()
            self.log_path.unlink(missing_ok=True)

    def _load_alerts(self):
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for text in lines:
            try:
                rec = json.loads(text)
                rec["ended"] = rec["ended"] or rec["last"]
                self.alerts[rec["id"]] = rec
            except (ValueError, KeyError, TypeError):
                continue  # a line cut off by a crash
        while len(self.alerts) > MAX_ALERTS:
            self.alerts.popitem(last=False)
        self.log_path.write_text("".join(json.dumps(r) + "\n" for r in self.alerts.values()), encoding="utf-8")

    # --- learned normal traffic -------------------------------------------------------
    def learned_for(self, source: str) -> str | None:
        info = self._read(self.learned_path)
        ok = info and info["source"] == source and (self.bench.data / f"{info['id']}.npz").exists()
        return info["id"] if ok else None

    def keep_learned(self, cap, source, title, minutes) -> str:
        with self.lock:
            old = self._read(self.learned_path)
            cid = f"learned-{int(time.time())}"
            cap.save(self.bench.data / f"{cid}.npz")
            self._write(self.learned_path, {"id": cid, "source": source, "title": title, "minutes": minutes,
                                            "packets": len(cap), "when": time.time()})
            if old and old["id"] != cid:
                (self.bench.data / f"{old['id']}.npz").unlink(missing_ok=True)
                self.bench.forget(old["id"])
            return cid

    def forget_learned(self):
        with self.lock:
            info = self._read(self.learned_path)
            if info:
                (self.bench.data / f"{info['id']}.npz").unlink(missing_ok=True)
                self.learned_path.unlink(missing_ok=True)
                self.bench.forget(info["id"])

    @staticmethod
    def _read(path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    @staticmethod
    def _write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
