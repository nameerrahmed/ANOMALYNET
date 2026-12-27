import http.server
import re
import struct
import threading

import numpy as np
import pytest

from anomalynet import cic_dataset
from anomalynet.workbench import Workbench
from test_capture import ACK, SYN, seg

DAYS = {"mon": True, "tue": False, "wed": True, "thu": False, "fri": True}  # True: pcapng


def record(ng, ts, frame):
    us = round(ts * 1e6)
    if not ng:
        return struct.pack("<IIII", us // 10**6, us % 10**6, len(frame), len(frame)) + frame
    pad = -len(frame) % 4
    n = 32 + len(frame) + pad
    return struct.pack("<IIIIIII", 6, n, 0, us >> 32, us & 0xFFFFFFFF, len(frame), len(frame)) + frame + b"\0" * pad + struct.pack("<I", n)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Five small day files, 9:00 to 17:00, with attacks on schedule."""
    out = tmp_path_factory.mktemp("days")
    calm = [seg("192.168.10.5", "8.8.8.8", 100 + i, 1, ACK, b"x" * (40 + i * 50), sp=4000 + i, dp=443) for i in range(7)]
    for day, ng in DAYS.items():
        head = (struct.pack("<IIIHHqI", 0x0A0D0D0A, 28, 0x1A2B3C4D, 1, 0, -1, 28) + struct.pack("<IIHHII", 1, 20, 1, 0, 65535, 20)
                if ng else struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        parts, n = [head], 0
        eps = [(cic_dataset.epoch(day, e.start), cic_dataset.epoch(day, e.end), e) for e in cic_dataset.EPISODES if e.day == day]
        for t in np.arange(cic_dataset.epoch(day, "09:00"), cic_dataset.epoch(day, "17:00"), 0.35):
            n += 1
            parts.append(record(ng, t, calm[n % 7]))
            for a, b, e in eps:
                if a <= t <= b:
                    victim = {"192.168.10.": "192.168.10.9"}.get(*[(e.victims or ("192.168.10.5",))[0]] * 2)
                    for k in range(3):
                        parts.append(record(ng, t + 0.01 * (k + 1), seg(e.attackers[0], victim, n * 3 + k, 0, SYN, sp=1025 + n % 60000, dp=1 + (n * 3 + k) % 9000)))
        (out / cic_dataset.FILES[day][1]).write_bytes(b"".join(parts))
    return out


@pytest.fixture(scope="module")
def imported(folder, tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    counts = cic_dataset.run(data / "cic", str(folder), 1, log=lambda *_: None)
    return data, counts


def test_every_slice_is_found_and_labeled(imported):
    data, counts = imported
    assert counts == {"normal": 7, "mixed": 13, "test": 16}
    from anomalynet.pcap_reader import Capture
    for part in ("mixed", "test"):
        cap = Capture.load(data / "cic" / f"cic-{part}.npz")
        assert set(cic_dataset.ATTACKS) <= set(cap.labels.tolist())
        assert (np.diff(cap.cols["ts"]) >= -1e-6).all()
    assert set(Capture.load(data / "cic" / "cic-normal.npz").labels) == {"normal"}


def test_train_and_test_slices_do_not_overlap():
    for e in cic_dataset.EPISODES:
        a, b = [j for j in cic_dataset.jobs() if j[0].startswith(e.kind)]
        assert a[3] < b[2]


def test_attacker_outside_schedule_is_unclear(folder):
    fmt_src = cic_dataset.Source(str(folder / cic_dataset.FILES["tue"][1]))
    from anomalynet.pcap_reader import build
    t = cic_dataset.epoch("tue", "12:00")
    cap = build([(t + i, i, seg(cic_dataset.NAT, cic_dataset.WEB, i, 0, SYN)) for i in range(5)], 1, "x")
    assert cic_dataset.label(cap, "tue").tolist() == [""] * 5
    assert fmt_src.size > 0


def test_schedule_uses_atlantic_time():
    assert cic_dataset.epoch("tue", "09:20") == 1499170800  # 2017-07-04 12:20 UTC


def test_records_start_anywhere(folder):
    for day in ("mon", "tue"):
        b = (folder / cic_dataset.FILES[day][1]).read_bytes()
        fmt = cic_dataset.Format(b[:65536])
        for start in (5000, 5001, 5037, 70003):
            got = list(fmt.records(b[start:start + 20000]))
            assert len(got) > 20 and all(cic_dataset.epoch(day, "09:00") <= t for t, _ in got)


def test_remote_ranges_match_local(folder):
    path = folder / cic_dataset.FILES["tue"][1]
    blob = path.read_bytes()

    class H(http.server.BaseHTTPRequestHandler):
        ranges = True

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()

        def do_GET(self):
            a, b = map(int, re.match(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
            self.send_response(206 if H.ranges else 200)
            self.send_header("Content-Length", str(b - a + 1))
            self.end_headers()
            self.wfile.write(blob[a:b + 1])

        def log_message(self, *_):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        src = cic_dataset.Source(f"http://127.0.0.1:{srv.server_port}/x")
        assert src.size == len(blob) and src.read(1000, 500) == blob[1000:1500]
        H.ranges = False
        with pytest.raises(RuntimeError, match="range"):
            src.read(0, 10)
    finally:
        srv.shutdown()


def test_training_across_datasets(imported):
    from anomalynet.workbench import DATA
    data, _ = imported
    bench = Workbench(DATA)
    # Generated captures come from the shared cache, CIC from the fake import.
    for part in ("normal", "mixed", "test"):
        from anomalynet.pcap_reader import Capture
        bench.captures[f"cic-{part}"] = Capture.load(data / "cic" / f"cic-{part}.npz")
    bench.has_cic = lambda: True
    for train_on, test_on in (("cic", "cic"), ("both", "cic"), ("both", "generated"), ("generated", "cic")):
        r = bench.train("window", "time", 2.0, [], ["ocsvm", "rf", "combined"], None, 0.01, None, train_on, test_on)
        kinds = set(r["results"][0]["per_attack"])
        assert all(k.startswith("cic_") for k in kinds) == (test_on == "cic")
        # Normal-only models cannot judge a network whose normal traffic they never saw,
        # so quality is only required when that network is part of the training data.
        if train_on in ("both", test_on):
            assert all(m["pr_auc"] > 0.9 for m in r["results"]), (train_on, test_on)


def test_missing_import_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="not been imported"):
        Workbench(tmp_path).train("window", "time", 2.0, [], ["rf"], None, 0.01, None, "cic", "cic")
