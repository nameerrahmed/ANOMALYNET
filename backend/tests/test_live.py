import ctypes as C
import json
import time

import pytest
from fastapi.testclient import TestClient

from anomalynet import api as api_module
from anomalynet import packet_sources, traffic_generator
from anomalynet.pcap_reader import Parser, read_capture
from anomalynet.live_monitor import Monitor
from anomalynet.workbench import Workbench
from anomalynet.packet_sources import SourceLost
from evaluate_live import Instant

api = TestClient(api_module.app)


@pytest.fixture()
def monitor(tmp_path):
    """A monitor with its own alert log, but with the shared training data and trained models."""
    m = Monitor(api_module.bench, notify=lambda *a: m.rung.append(a))
    m.rung = []
    m.log_path, m.settings_path, m.learned_path = tmp_path / "a.jsonl", tmp_path / "s.json", tmp_path / "l.json"
    m.alerts.clear()
    yield m
    if m.run:
        m.run.halt.set()
        m.run.thread.join(60)


def play(m, data, **kw):
    m.open_source = lambda *_: Instant(data)
    m.start("replay:demo-mixed", **kw)
    m.run.thread.join(240)
    assert m.run.phase == "finished", (m.run.phase, m.run.message)
    return list(m.alerts.values())


def wait(check, seconds=120):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.05)


def test_alerts_open_soon_and_name_the_attack(monitor):
    data, labels = traffic_generator.mixed(4711, ["port_scan", "syn_flood", "arp_spoof"], 1, strength=0.8, gap=(15, 20))
    cap = read_capture(data, "x", labels)
    alerts = play(monitor, data)
    for kind in ("port_scan", "syn_flood", "arp_spoof"):
        start = cap.cols["ts"][cap.labels == kind][0]
        mine = [a for a in alerts if a["type"] == kind and 0 <= a["at"] - start <= 4]
        assert mine, (kind, [(a["type"], a["at"] - start) for a in alerts])
        a = mine[0]
        assert a["ended"] and a["features"][0]["effect"] > 0 and a["packets"] and a["sender"]
    assert monitor.rung and "AnomalyNet" not in monitor.rung[0][0]


def test_quiet_traffic_stays_quiet(monitor):
    assert len(play(monitor, traffic_generator.normal(4712, 1200)[0])) <= 2


def test_alerts_survive_a_restart_and_a_broken_line(monitor, tmp_path):
    alerts = play(monitor, api_module.bench.pcap_path("demo-retransmissions").read_bytes(), notify=False)
    assert alerts and not monitor.rung
    with monitor.log_path.open("a") as f:
        f.write('{"id": "cut o')
    monitor.alerts.clear()
    monitor._load_alerts()
    assert [a["id"] for a in monitor.alerts.values()] == [a["id"] for a in alerts]
    assert all(a["ended"] for a in monitor.alerts.values())


class Fake:
    """An adapter that delivers endless normal traffic and can fail."""
    linktype, speed = 1, 1.0

    def __init__(self, fail_after=None, burst=1):
        self.src, self.left, self.burst = Instant(traffic_generator.normal(5, 900)[0]), fail_after, burst

    def read(self):
        if self.left is not None:
            self.left -= 1
            if self.left < 0:
                raise SourceLost("cable pulled")
        time.sleep(0.001)
        out = []
        for _ in range(self.burst):
            out += self.src.read()
        return out

    def dropped(self):
        return 3

    def close(self):
        pass


def test_injected_attack_is_found_and_marked(monitor):
    with pytest.raises(ValueError, match="Start watching"):
        monitor.inject("port_scan", 0.8)
    data = traffic_generator.normal(4713, 90)[0]
    monitor.open_source = lambda *_: packet_sources.Replay(data, 2)
    monitor.start("replay:demo-normal", notify=False)
    wait(lambda: monitor.status()["phase"] == "watching" and monitor.status()["checks"] > 4)
    with pytest.raises(ValueError, match="Unknown"):
        monitor.inject("nonsense", 0.8)
    assert monitor.inject("port_scan", 0.8)["injection"]["packets"] > 10
    with pytest.raises(ValueError, match="still running"):
        monitor.inject("port_scan", 0.8)
    wait(lambda: monitor.status()["injection"]["found"], 30)
    s = monitor.status()["injection"]
    a = monitor.alert(s["found"]["id"])
    assert a["simulated"] and s["found"]["after"] < 6
    wait(lambda: monitor.status()["injection"]["ended"], 30)


def test_reconnects_when_the_adapter_disappears(monitor, monkeypatch):
    monkeypatch.setattr("anomalynet.live_monitor.RETRY", 0.3)
    opened = []

    def opener(*_):
        opened.append(1)
        if len(opened) == 2:
            raise SourceLost("still gone")
        return Fake(fail_after=30 if len(opened) == 1 else None)

    monitor.open_source = opener
    monitor.start("adapter:x", title="Test adapter")
    wait(lambda: monitor.status()["phase"] == "reconnecting")
    assert monitor.status()["message"]
    wait(lambda: len(opened) >= 3 and monitor.status()["phase"] == "watching")
    assert json.loads(monitor.settings_path.read_text())["active"] is True
    assert monitor.stop()["phase"] == "off"
    assert json.loads(monitor.settings_path.read_text())["active"] is False


def test_learns_normal_traffic_first(monitor, monkeypatch):
    # The learned file must land where the workbench looks for it; removed again below.
    monitor.open_source = lambda *_: Fake(burst=5)
    monitor.start("adapter:x", title="Test adapter", learn=0.04)
    try:
        wait(lambda: monitor.status()["phase"] in ("watching", "error", "finished"), 240)
        assert monitor.status()["phase"] != "error", monitor.status()["message"]
        cid = monitor.learned_for("adapter:x")
        assert cid and monitor.learned_for("adapter:other") is None
        assert monitor.run.exp.config["baseline"] == cid
    finally:
        monitor.stop()
        monitor.forget_learned()
    assert monitor.learned_for("adapter:x") is None
    assert not (api_module.bench.data / f"{cid}.npz").exists()


def test_long_learning_covers_the_whole_period(monitor, monkeypatch):
    """A busy network once filled the memory after a sixth of the time, and the rest was silently ignored."""
    from anomalynet import live_monitor
    data = traffic_generator.normal(5, 600)[0]
    total = len(read_capture(data, "x", limit=None))
    monkeypatch.setattr(live_monitor, "MAX_PACKETS", total // 3)
    kept = []
    monkeypatch.setattr(monitor, "keep_learned", lambda cap, *_: kept.append(cap))
    src = Instant(data)
    monitor.open_source = lambda *_: src
    run = live_monitor.Run(monitor, "adapter:x", "Test", 2.0, "balanced", 60, False, 1.0)
    monkeypatch.setattr(run, "_reading", lambda work: pytest.raises(live_monitor.SourceEnded, work, src))
    run._learn()
    assert len(kept[0]) <= total // 3 and kept[0].duration > 400


def test_attacks_stand_out_after_learning_a_restless_network(monitor):
    """Quiet and busy periods in the learned traffic must not hide attacks, and must not raise alerts."""
    from anomalynet.features import WINDOW
    from anomalynet.ml_models.learned_limits import LearnedLimits
    b = api_module.bench
    rows = lambda c: b.features(c, "window", "time", 2.0)
    normal = rows("train-normal")[0]
    keys = [f.key for f in WINDOW]
    restless = normal.copy()
    for key, factor in (("pps", 60), ("bps", 200), ("sources", 40), ("bcast_pps", 300), ("top_src_pps", 80)):
        restless[::3, keys.index(key)] *= factor
    limits = LearnedLimits(WINDOW, restless[::2], normal)
    assert (limits.score(restless[1::2]) > 1).mean() < 0.01
    X, bounds = rows("test")
    kinds = b.labels("test", "window", bounds).astype(str)
    for kind in ("syn_flood", "port_scan", "udp_flood", "icmp_flood", "arp_spoof", "dns_tunnel"):
        assert (limits.score(X[kinds == kind]) > 1).mean() > 0.6, kind


def test_learning_from_silence_is_refused(monitor):
    monitor.open_source = lambda *_: Fake()
    monitor.start("adapter:x", title="Test adapter", learn=0.001)
    wait(lambda: monitor.status()["phase"] == "error")
    assert "needed" in monitor.status()["message"]


def test_resumes_after_restart_only_if_active(monitor):
    monitor.open_source = lambda *_: Fake()
    monitor.resume()
    assert monitor.run is None
    monitor.settings_path.write_text(json.dumps({"source": "adapter:x", "title": "T", "size": 2, "sensitivity": "low",
                                                 "notify": False, "active": True}))
    monitor.resume()
    wait(lambda: monitor.status()["phase"] == "watching")


def test_a_long_run_forgets_old_connections():
    p = Parser(1)
    src = Instant(traffic_generator.normal(6, 300)[0])
    last = 0
    for part in src.slices[::-1]:
        for ts, buf in part:
            p.add(ts, buf)
            last = ts
    before = len(p.tracker.dirs)
    p.forget(last - 5)
    assert 0 < len(p.last_seen) and len(p.tracker.dirs) < before
    p.forget(last + 1)
    assert not p.last_seen and not p.tracker.dirs and not p.arp_owner


def test_real_time_replay_through_the_api(tmp_path, monkeypatch, monitor):
    monkeypatch.setattr(api_module, "monitor", monitor)
    assert api.get("/api/live").json()["phase"] == "off"
    src = api.get("/api/live/sources").json()
    assert "replay:demo-mixed" in [r["id"] for r in src["replays"]]
    r = api.post("/api/live/start", json={"source": "replay:demo-retransmissions", "speed": 10, "notify": False})
    assert r.status_code == 200, r.text
    wait(lambda: api.get("/api/live").json()["alerts"], 200)
    s = api.get("/api/live").json()
    assert s["packets"] and s["history"] and "packets" not in s["alerts"][0]
    d = api.get(f"/api/live/alerts/{s['alerts'][0]['id']}").json()
    assert d["packets"] and d["features"]
    assert api.post("/api/live/stop").json()["phase"] == "off"
    assert api.delete("/api/live/alerts").status_code == 200
    assert api.get("/api/live").json()["alerts"] == []
    assert api.get("/api/live/alerts/nope").status_code == 404


@pytest.mark.parametrize("body", [{"source": "adapter:none"}, {"source": "replay:../secret"}, {"source": ""},
                                  {"source": "replay:demo-mixed", "learn": 5}])
def test_bad_start_requests(body, monkeypatch, monitor):
    monkeypatch.setattr(api_module, "monitor", monitor)
    r = api.post("/api/live/start", json=body)
    assert r.status_code == 400 and r.json()["detail"]


def test_other_websites_cannot_control_the_monitor():
    assert api.post("/api/live/stop", headers={"origin": "https://evil.example"}).status_code == 403
    assert api.get("/api/meta", headers={"origin": "http://localhost:5173"}).status_code == 200


def test_learned_name_cannot_leave_the_data_folder():
    r = api.post("/api/train", json={"baseline": "learned-../../x", "models": ["zscore"]})
    assert r.status_code == 404


class FakePcap:
    """Stands in for wpcap.dll, with the same calls and memory layout."""

    def __init__(self, frames, activate=0):
        self.frames, self.status, self.closed = list(frames), activate, 0

    def pcap_create(self, name, err):
        return 1

    def pcap_activate(self, h):
        return self.status

    def pcap_geterr(self, h):
        return b"access denied"

    def pcap_datalink(self, h):
        return 1

    def pcap_next_ex(self, h, head, data):
        if not self.frames:
            return 0
        f = self.frames.pop(0)
        if f is None:
            return -1
        self.keep = C.create_string_buffer(f, len(f))
        self.head = packet_sources._Header(packet_sources._Timeval(100, 500000), len(f), len(f))
        C.cast(head, C.POINTER(C.POINTER(packet_sources._Header)))[0] = C.pointer(self.head)
        C.cast(data, C.POINTER(C.c_void_p))[0] = C.addressof(self.keep)
        return 1

    def pcap_stats(self, h, st):
        C.cast(st, C.POINTER(packet_sources._Stat)).contents.drop = 7
        return 0

    def pcap_close(self, h):
        self.closed += 1

    def __getattr__(self, name):  # the pcap_set_* calls
        return lambda *a: 0


def test_adapter_reads_through_the_pcap_interface(monkeypatch):
    lib = FakePcap([b"\0" * 60, b"\1" * 70, None])
    monkeypatch.setattr(packet_sources, "_load", lambda: lib)
    a = packet_sources.Adapter("x")
    with pytest.raises(SourceLost, match="access denied"):
        a.read()
    lib.frames = [b"\0" * 60, b"a\0b" * 20]
    assert a.read() == [(100.5, b"\0" * 60), (100.5, b"a\0b" * 20)]
    assert a.dropped() == 7
    a.close()
    a.close()
    assert lib.closed == 1
    monkeypatch.setattr(packet_sources, "_load", lambda: FakePcap([], activate=-8))
    with pytest.raises(SourceLost, match="could not be opened"):
        packet_sources.Adapter("x")
