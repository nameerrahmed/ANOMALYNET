"""Import parts of the public CIC-IDS2017 captures.

The five day files hold 52 GB. Only slices are needed: some normal traffic and two parts of
every attack, an early one for training and a later one for testing. Slices are fetched with
HTTP range requests, or cut from day files that are already on disk:

    python -m anomalynet.cic_dataset                       # fetch slices from the mirror
    python -m anomalynet.cic_dataset --folder D:\\cic2017  # use downloaded *-WorkingHours.pcap files

Labels follow the attack schedule published by the dataset's authors (attacker and victim
addresses plus start and end times). https://www.unb.ca/cic/datasets/ids-2017.html
Cite: Sharafaldin, Lashkari, Ghorbani, "Toward Generating a New Intrusion Detection Dataset
and Intrusion Traffic Characterization", ICISSP 2018.
"""
from __future__ import annotations

import argparse
import calendar
import struct
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .pcap_reader import Capture, build

MIRROR = "https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/pcaps/"
FILES = {
    "mon": (3, "Monday-WorkingHours.pcap"), "tue": (4, "Tuesday-WorkingHours.pcap"),
    "wed": (5, "Wednesday-workingHours.pcap"), "thu": (6, "Thursday-WorkingHours.pcap"),
    "fri": (7, "Friday-WorkingHours.pcap"),
}
ATTACKS = {
    "cic_ftp_patator": "FTP brute force (CIC)",
    "cic_ssh_patator": "SSH brute force (CIC)",
    "cic_slowloris": "DoS Slowloris (CIC)",
    "cic_slowhttptest": "DoS Slowhttptest (CIC)",
    "cic_hulk": "DoS Hulk (CIC)",
    "cic_goldeneye": "DoS GoldenEye (CIC)",
    "cic_heartbleed": "Heartbleed (CIC)",
    "cic_web_brute_force": "Web brute force (CIC)",
    "cic_web_xss": "Web XSS (CIC)",
    "cic_infiltration": "Infiltration scan (CIC)",
    "cic_botnet": "Botnet ARES (CIC)",
    "cic_port_scan": "Port scan (CIC)",
    "cic_ddos": "DDoS LOIT (CIC)",
}
# The firewall translates outside attackers to 172.16.0.1.
NAT, KALI = "172.16.0.1", "205.174.165.73"
WEB, UBUNTU12, VISTA = "192.168.10.50", "192.168.10.51", "192.168.10.8"


@dataclass(frozen=True)
class Episode:
    kind: str
    day: str
    start: str
    end: str
    attackers: tuple[str, ...]
    victims: tuple[str, ...] = ()  # empty: any address


OUTSIDE = (NAT, KALI)
EPISODES = [
    Episode("cic_ftp_patator", "tue", "09:20", "10:20", OUTSIDE, (WEB,)),
    Episode("cic_ssh_patator", "tue", "14:00", "15:00", OUTSIDE, (WEB,)),
    Episode("cic_slowloris", "wed", "09:47", "10:10", OUTSIDE, (WEB,)),
    Episode("cic_slowhttptest", "wed", "10:14", "10:35", OUTSIDE, (WEB,)),
    Episode("cic_hulk", "wed", "10:43", "11:00", OUTSIDE, (WEB,)),
    Episode("cic_goldeneye", "wed", "11:10", "11:23", OUTSIDE, (WEB,)),
    Episode("cic_heartbleed", "wed", "15:12", "15:32", OUTSIDE, (UBUNTU12,)),
    Episode("cic_web_brute_force", "thu", "09:20", "10:00", OUTSIDE, (WEB,)),
    Episode("cic_web_xss", "thu", "10:15", "10:35", OUTSIDE, (WEB,)),
    # Second step of the infiltration: the infected Vista machine scans its own network.
    Episode("cic_infiltration", "thu", "15:04", "15:45", (VISTA,), ("192.168.10.",)),
    Episode("cic_botnet", "fri", "10:02", "11:02", (KALI,)),
    Episode("cic_port_scan", "fri", "13:55", "15:29", OUTSIDE, (WEB,)),
    Episode("cic_ddos", "fri", "15:56", "16:16", OUTSIDE, (WEB,)),
]
# Attack-free Monday: (start, part it is used for)
NORMAL = [("09:30", "normal"), ("10:30", "normal"), ("11:30", "normal"), ("12:30", "normal"),
          ("13:30", "normal"), ("14:30", "normal"), ("15:30", "normal"),
          ("10:00", "test"), ("13:00", "test"), ("15:00", "test")]


def epoch(day: str, clock: str) -> float:
    """Schedule time (Atlantic daylight time, UTC-3) to a Unix timestamp."""
    h, m = map(int, clock.split(":"))
    return calendar.timegm((2017, 7, FILES[day][0], h + 3, m, 0))


# --- reading from the middle of a capture file -------------------------------
class Source:
    """Byte ranges of one day file, local or remote."""

    def __init__(self, where: str):
        self.where, self.remote, self.fetched = where, where.startswith(("https://", "http://")), 0
        if self.remote:
            req = urllib.request.Request(where, method="HEAD", headers={"User-Agent": "anomalynet-import"})
            with urllib.request.urlopen(req, timeout=60) as r:
                self.size = int(r.headers["Content-Length"])
        else:
            self.size = Path(where).stat().st_size

    def read(self, start: int, n: int) -> bytes:
        n = min(n, self.size - start)
        if not self.remote:
            with open(self.where, "rb") as f:
                f.seek(start)
                return f.read(n)
        req = urllib.request.Request(self.where, headers={
            "Range": f"bytes={start}-{start + n - 1}", "User-Agent": "anomalynet-import"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise RuntimeError("The server ignored the range request; stopping before it sends the whole file.")
                    data = r.read()
                if len(data) == n:
                    self.fetched += n
                    return data
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 4:
                    raise
            time.sleep(2 ** attempt)
        raise RuntimeError("The download kept breaking off. Run the command again to continue.")


class Format:
    """Record layout of a pcap or pcapng file, taken from its first bytes."""

    def __init__(self, head: bytes):
        self.ng = head[:4] == b"\x0a\x0d\x0d\x0a"
        if self.ng:
            self.end = "<" if head[8:12] == b"\x4d\x3c\x2b\x1a" else ">"
            self.tick, self.link, pos = 1e-6, 1, 0
            while pos + 12 <= len(head):
                kind, n = struct.unpack_from(self.end + "II", head, pos)
                if n < 12 or n % 4:
                    raise ValueError("Damaged pcapng header.")
                if kind == 1:
                    self.link = struct.unpack_from(self.end + "H", head, pos + 8)[0]
                    opt = pos + 16
                    while opt + 4 <= pos + n - 4:
                        code, size = struct.unpack_from(self.end + "HH", head, opt)
                        if code == 0:
                            break
                        if code == 9:
                            v = head[opt + 4]
                            self.tick = 2.0 ** -(v & 127) if v & 128 else 10.0 ** -v
                        opt += 4 + (size + 3) // 4 * 4
                    break
                pos += n
        else:
            magic = {b"\xd4\xc3\xb2\xa1": ("<", 1e-6), b"\xa1\xb2\xc3\xd4": (">", 1e-6),
                     b"\x4d\x3c\xb2\xa1": ("<", 1e-9), b"\xa1\xb2\x3c\x4d": (">", 1e-9)}.get(head[:4])
            if magic is None:
                raise ValueError("Not a pcap or pcapng file.")
            self.end, self.tick = magic
            self.link = struct.unpack_from(self.end + "I", head, 20)[0]

    def record(self, b: bytes, pos: int):
        """(timestamp or None, frame, next position), or None if no sound record starts here."""
        if self.ng:
            if pos + 12 > len(b):
                return None
            kind, n = struct.unpack_from(self.end + "II", b, pos)
            if n < 12 or n % 4 or n > 300_000 or kind > 0x0A0D0D0A or pos + n > len(b):
                return None
            if struct.unpack_from(self.end + "I", b, pos + n - 4)[0] != n:
                return None
            if kind != 6:
                return None, b"", pos + n
            _, hi, lo, cap, _ = struct.unpack_from(self.end + "IIIII", b, pos + 8)
            if cap > n - 32:
                return None
            return ((hi << 32) | lo) * self.tick, b[pos + 28:pos + 28 + cap], pos + n
        if pos + 16 > len(b):
            return None
        sec, frac, cap, orig = struct.unpack_from(self.end + "IIII", b, pos)
        # July 2017 only: this is what makes finding a record in the middle reliable.
        if not 1498867200 <= sec < 1501545600 or frac * self.tick >= 1 or not 0 < cap <= orig <= 300_000:
            return None
        if pos + 16 + cap > len(b):
            return None
        return sec + frac * self.tick, b[pos + 16:pos + 16 + cap], pos + 16 + cap

    def records(self, b: bytes):
        """Yield (timestamp, frame) from a block that may start in the middle of a record."""
        pos = self.sync(b)
        while pos is not None:
            r = self.record(b, pos)
            if r is None:
                return
            if r[0] is not None:
                yield r[0], r[1]
            pos = r[2]

    def sync(self, b: bytes) -> int | None:
        """First offset from which eight sound records follow each other."""
        for start in range(max(0, len(b) - 64)):
            pos, good = start, 0
            while good < 8 and (r := self.record(b, pos)) is not None:
                pos, good = r[2], good + 1
            if good == 8:
                return start
        return None


PROBE = 1 << 19
SLACK = 4 * PROBE


def locate(src: Source, fmt: Format, when: float) -> int:
    """Byte offset at most SLACK before the first packet of the given time."""
    lo, hi = 0, src.size
    while hi - lo > SLACK:
        mid = (lo + hi) // 2
        first = next(fmt.records(src.read(mid, PROBE)), None)
        if first is None:
            raise RuntimeError("No packets found where they were expected in the capture.")
        lo, hi = (mid, hi) if first[0] < when else (lo, mid)
    return lo


# --- labels --------------------------------------------------------------------
def label(cap: Capture, day: str) -> np.ndarray:
    ts = cap.cols["ts"]
    out = np.full(len(cap), "normal", dtype="<U24")
    if day == "mon":
        return out

    def among(col, hosts):
        if not hosts:
            return np.ones(len(col), bool)
        hit = np.zeros(len(col), bool)
        for h in hosts:
            hit |= np.char.startswith(col, h) if h.endswith(".") else col == h
        return hit

    # Attackers outside their schedule are neither clearly normal nor clearly an attack.
    out[among(cap.src, OUTSIDE) | among(cap.dst, OUTSIDE)] = ""
    for e in EPISODES:
        if e.day != day:
            continue
        # The schedule has minute precision.
        inside = (ts >= epoch(day, e.start)) & (ts < epoch(day, e.end) + 60)
        pair = (among(cap.src, e.attackers) & among(cap.dst, e.victims)) | (
            among(cap.dst, e.attackers) & among(cap.src, e.victims))
        out[inside & pair] = e.kind
    return out


def merge(caps: list[Capture], name: str) -> Capture:
    caps = sorted(caps, key=lambda c: c.cols["ts"][0])
    return Capture(
        name, {k: np.concatenate([c.cols[k] for c in caps]) for k in caps[0].cols},
        np.concatenate([c.src for c in caps]), np.concatenate([c.dst for c in caps]),
        np.arange(1, sum(len(c) for c in caps) + 1), labels=np.concatenate([c.labels for c in caps]))


def jobs():
    """(name, day, moment to start, latest moment, part) of every slice."""
    for clock, part in NORMAL:
        t = epoch("mon", clock)
        yield f"mon-{clock.replace(':', '')}", "mon", t, t + 1800, part
    for e in EPISODES:
        a, b = epoch(e.day, e.start), epoch(e.day, e.end) + 60
        half = a + (b - a) / 2
        yield f"{e.kind}-train", e.day, a, half - 30, "mixed"
        yield f"{e.kind}-test", e.day, half + 30, b, "test"


def run(out: Path, folder: str | None, mb: int, log=print) -> dict:
    slices = out / "slices"
    slices.mkdir(parents=True, exist_ok=True)
    sources: dict[str, tuple[Source, Format]] = {}
    parts: dict[str, list[Capture]] = {"normal": [], "mixed": [], "test": []}
    for name, day, start, end, part in jobs():
        path = slices / f"{name}-{mb}.npz"
        if not path.exists():
            if day not in sources:
                file = FILES[day][1]
                src = Source(str(Path(folder) / file) if folder else MIRROR + file)
                sources[day] = src, Format(src.read(0, 1 << 16))
            src, fmt = sources[day]
            data = src.read(locate(src, fmt, start), (mb << 20) + SLACK)
            raw = [(ts, i, frame) for i, (ts, frame) in enumerate(fmt.records(data)) if start <= ts < end]
            if len(raw) < 100:
                log(f"  {name}: only {len(raw)} packets in this slice, skipped")
                continue
            cap = build(raw, fmt.link, name)
            cap.labels = label(cap, day)
            tmp = path.with_suffix(".tmp.npz")  # a broken run never leaves a half-written slice
            cap.save(tmp)
            tmp.replace(path)
        cap = Capture.load(path)
        hits = int(((cap.labels != "normal") & (cap.labels != "")).sum())
        log(f"  {name}: {len(cap):,} packets, {cap.duration:.0f} s, {hits:,} attack packets")
        parts[part].append(cap)
    if not all(parts.values()):
        raise RuntimeError("Some parts came out empty. Nothing was installed.")
    for part, caps in parts.items():
        merge(caps, f"cic-{part}").save(out / f"cic-{part}.npz")
    total = sum(s.fetched for s, _ in sources.values())
    log(f"Done. {total / 1e9:.2f} GB transferred. Restart AnomalyNet to use the data.")
    return {k: len(v) for k, v in parts.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Import slices of CIC-IDS2017")
    ap.add_argument("--folder", help="folder with the original day files; without it slices are downloaded")
    ap.add_argument("--mb", type=int, default=60, help="size of each of the 36 slices in MB (default 60)")
    a = ap.parse_args()
    try:
        run(Path(__file__).resolve().parent.parent / "data" / "cic", a.folder, a.mb)
    except (OSError, RuntimeError, ValueError) as err:
        sys.exit(f"Import failed: {err}")
