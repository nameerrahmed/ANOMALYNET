"""PCAP preprocessing: raw frames -> one compact record per packet.

Only the fields the feature extractors need are kept. TCP state (retransmissions,
duplicate ACKs, out-of-order segments) is tracked per flow while reading.
"""
from __future__ import annotations

import io
import ipaddress
import math
from collections import Counter
from dataclasses import dataclass

import dpkt
import numpy as np

MAX_PACKETS = 400_000
FIN, SYN, RST, PSH, ACK, URG = 1, 2, 4, 8, 16, 32
SEQ = 1 << 32

NUMERIC = [
    "ts", "length", "payload", "ttl", "proto", "sport", "dport", "flags", "win",
    "retrans", "dupack", "ooo", "flow_gap", "entropy", "qname_len",
    "arp_reply", "arp_conflict", "frag", "unasked", "land", "bcast", "stray_rst",
]


class CaptureError(ValueError):
    """The upload is not a capture we can read."""


@dataclass
class Capture:
    name: str
    cols: dict[str, np.ndarray]
    src: np.ndarray
    dst: np.ndarray
    frame: np.ndarray  # 1-based frame number, as Wireshark shows it
    truncated: bool = False
    skipped: int = 0
    labels: np.ndarray | None = None  # ground truth, generated captures only

    def __len__(self) -> int:
        return len(self.src)

    def save(self, path):
        truth = {} if self.labels is None else {"labels": self.labels}
        np.savez_compressed(path, src=self.src, dst=self.dst, frame=self.frame, **truth,
                            **{f"c_{k}": v for k, v in self.cols.items()})

    @classmethod
    def load(cls, path) -> "Capture":
        with np.load(path) as z:
            cols = {k[2:]: z[k] for k in z.files if k.startswith("c_")}
            return cls(path.stem, cols, z["src"], z["dst"], z["frame"],
                       labels=z["labels"] if "labels" in z.files else None)

    @property
    def duration(self) -> float:
        ts = self.cols["ts"]
        return float(ts[-1] - ts[0]) if len(ts) else 0.0


class _Direction:
    """Sender state for one direction of one TCP connection."""
    __slots__ = ("next_seq", "seen", "last_ack", "last_win", "isn")

    def __init__(self):
        self.next_seq = None
        self.seen = set()
        self.last_ack = None
        self.last_win = None
        self.isn = None


def _before(a: int, b: int) -> bool:
    """a < b in 32-bit sequence space."""
    return a != b and ((b - a) % SEQ) < SEQ // 2


class TcpTracker:
    def __init__(self):
        self.dirs: dict[tuple, _Direction] = {}

    def update(self, key, rkey, seq, ack, flags, win, plen):
        """Return (retransmission, duplicate_ack, out_of_order)."""
        d = self.dirs.get(key)
        if d is None:
            d = self.dirs[key] = _Direction()
        retrans = dup = ooo = 0

        if flags & SYN:
            if d.isn == seq:
                return 1, 0, 0
            # New connection, possibly reusing the port pair.
            d.isn, d.next_seq = seq, (seq + 1) % SEQ
            d.seen = set()
            d.last_ack = None
            return 0, 0, 0

        if plen > 0:
            end = (seq + plen) % SEQ
            keepalive = plen == 1 and d.next_seq is not None and seq == (d.next_seq - 1) % SEQ
            if (seq, plen) in d.seen:
                retrans = 0 if keepalive else 1
            elif d.next_seq is not None and _before(seq, d.next_seq) and not keepalive:
                ooo = 1
            d.seen.add((seq, plen))
            if d.next_seq is None or _before(d.next_seq, end):
                d.next_seq = end
        elif flags & ACK and not flags & (FIN | RST):
            peer = self.dirs.get(rkey)
            outstanding = peer is not None and peer.next_seq is not None and _before(ack, peer.next_seq)
            if outstanding and d.last_ack == ack and d.last_win == win:
                dup = 1
        if flags & ACK:
            d.last_ack, d.last_win = ack, win
        return retrans, dup, ooo


def _entropy(data: bytes) -> float:
    data = data[:256]
    if len(data) < 16:
        return 0.0
    n = len(data)
    return -sum(c / n * math.log2(c / n) for c in Counter(data).values())


def _ip(raw: bytes, cache: dict) -> str:
    s = cache.get(raw)
    if s is None:
        s = cache[raw] = str(ipaddress.ip_address(raw))
    return s


def _network_layer(linktype: int, buf: bytes):
    if linktype == dpkt.pcap.DLT_EN10MB:
        return dpkt.ethernet.Ethernet(buf).data
    if linktype in (12, 14, 101, 228, 229):  # raw IP
        return dpkt.ip6.IP6(buf) if buf[0] >> 4 == 6 else dpkt.ip.IP(buf)
    if linktype in (0, 108):
        return dpkt.loopback.Loopback(buf).data
    if linktype == 113:
        return dpkt.sll.SLL(buf).data
    if linktype == 276:
        return dpkt.sll2.SLL2(buf).data
    raise CaptureError(
        f"Unsupported link type {linktype}. Capture on Ethernet, or on Wi-Fi without monitor mode."
    )


def read_capture(data: bytes, name: str, labels=None, limit: int | None = MAX_PACKETS) -> Capture:
    try:
        reader = dpkt.pcap.UniversalReader(io.BytesIO(data))
        linktype = reader.datalink()
    except Exception as e:
        raise CaptureError("This is not a readable .pcap or .pcapng file.") from e

    raw, truncated = [], False
    try:
        for i, (ts, buf) in enumerate(reader):
            if limit is not None and i >= limit:
                truncated = True
                break
            raw.append((float(ts), i, buf))
    except (dpkt.UnpackError, ValueError):
        truncated = True  # file cut off mid-packet: keep what was read
    if not raw:
        raise CaptureError("The capture contains no packets.")
    cap = build(raw, linktype, name)
    cap.truncated = truncated
    if labels is not None:
        cap.labels = np.asarray(labels)[cap.frame - 1]
    return cap


class Parser:
    """Turns frames into rows one at a time, so files and live traffic share the same code."""

    def __init__(self, linktype: int):
        self.linktype = linktype
        self.ips: dict = {}
        self.arp_owner: dict = {}
        self.last_seen: dict = {}
        self.tracker = TcpTracker()
        self.skipped = 0

    def forget(self, before: float):
        """Drop connections that were silent since `before`. Keeps a monitor that runs for days small."""
        keep = {k: t for k, t in self.last_seen.items() if t >= before}
        self.last_seen = keep
        self.tracker.dirs = {k: d for k, d in self.tracker.dirs.items()
                             if (*k, 6) in keep or (k[2], k[3], k[0], k[1], 6) in keep}
        for d in self.tracker.dirs.values():
            if len(d.seen) > 20_000:  # a long download: only recent segments can still be repeated
                d.seen = {s for s in d.seen if (d.next_seq - s[0]) % SEQ < 8 << 20}
        self.arp_owner = {k: v for k, v in self.arp_owner.items() if v[1] >= before}
        if len(self.ips) > 100_000:
            self.ips.clear()

    def add(self, ts: float, buf: bytes):
        """(row, source, destination), or None for frames that are not IP or ARP."""
        try:
            net = _network_layer(self.linktype, buf)
        except CaptureError:
            raise
        except Exception:
            self.skipped += 1
            return None

        length, payload, ttl, proto = len(buf), 0, 0, 0
        sport = dport = flags = win = 0
        retrans = dup = ooo = qname = arp_reply = arp_conflict = 0
        frag = unasked = land = bcast = stray = 0
        ent = 0.0

        if isinstance(net, dpkt.arp.ARP):
            proto = -1
            src, dst = _ip(net.spa, self.ips), _ip(net.tpa, self.ips)
            arp_reply = int(net.op == dpkt.arp.ARP_OP_REPLY)
            if net.spa != b"\0\0\0\0":
                owner = self.arp_owner.setdefault(net.spa, [net.sha, ts])
                arp_conflict = int(owner[0] != net.sha)
                if not arp_conflict:
                    owner[1] = ts
        elif isinstance(net, (dpkt.ip.IP, dpkt.ip6.IP6)):
            v4 = isinstance(net, dpkt.ip.IP)
            src, dst = _ip(net.src, self.ips), _ip(net.dst, self.ips)
            proto, ttl = (net.p, net.ttl) if v4 else (net.nxt, net.hlim)
            seg = net.data
            land = int(net.src == net.dst and net.src[0] != 127)
            if v4:
                length = max(length, net.len + 14)
                frag = int(bool(net.mf) or net.offset > 0)
                bcast = int(net.dst[3] == 255 or net.dst[0] >= 224)
            else:
                bcast = int(net.dst[0] == 0xFF)
            if isinstance(seg, dpkt.tcp.TCP):
                proto = 6
                sport, dport, flags, win = seg.sport, seg.dport, seg.flags & 0x3F, seg.win
                # Header lengths, not captured bytes, so a short snaplen is harmless.
                payload = max(0, net.len - net.hl * 4 - seg.off * 4) if v4 and net.len else len(seg.data)
                here, back = (src, sport, dst, dport), (dst, dport, src, sport)
                stray = int(bool(flags & RST) and here not in self.tracker.dirs and back not in self.tracker.dirs)
                retrans, dup, ooo = self.tracker.update(
                    here, back,
                    seg.seq, seg.ack, flags, win, payload)
                ent = _entropy(seg.data)
            elif isinstance(seg, dpkt.udp.UDP):
                proto = 17
                sport, dport = seg.sport, seg.dport
                payload = max(0, seg.ulen - 8)
                ent = _entropy(bytes(seg.data))
                if 53 in (sport, dport):
                    try:
                        qd = dpkt.dns.DNS(bytes(seg.data)).qd
                        qname = len(qd[0].name) if qd else 0
                    except Exception:
                        qname = 0
            else:
                payload = max(0, net.len - net.hl * 4) if v4 and net.len else len(bytes(seg))
                if proto == 58:
                    proto = 1  # ICMPv6 is treated like ICMP
        else:
            self.skipped += 1
            return None

        key = (src, sport, dst, dport, proto)
        if proto == 17 and 0 < sport < 1024 and sport not in (67, 68) and dport != sport and not bcast:
            unasked = int((dst, dport, src, sport, 17) not in self.last_seen)
        gap = ts - self.last_seen.get(key, ts)
        self.last_seen[key] = ts
        return (ts, length, payload, ttl, proto, sport, dport, flags, win, retrans,
                     dup, ooo, gap, ent, qname, arp_reply, arp_conflict,
                     frag, unasked, land, bcast, stray), src, dst


def to_capture(name: str, rows, srcs, dsts, frames, skipped=0) -> Capture:
    arr = np.array(rows, dtype=float)
    return Capture(
        name=name,
        cols={c: arr[:, k] for k, c in enumerate(NUMERIC)},
        src=np.array(srcs), dst=np.array(dsts), frame=np.array(frames),
        skipped=skipped,
    )


def build(raw: list[tuple[float, int, bytes]], linktype: int, name: str) -> Capture:
    """Turn (timestamp, index, frame) records into a Capture."""
    raw.sort(key=lambda r: r[0])
    parser = Parser(linktype)
    rows, srcs, dsts, frames = [], [], [], []
    for ts, i, buf in raw:
        got = parser.add(ts, buf)
        if got:
            rows.append(got[0])
            srcs.append(got[1])
            dsts.append(got[2])
            frames.append(i + 1)
    if not rows:
        raise CaptureError("No IP or ARP packets were found in this capture.")
    return to_capture(name, rows, srcs, dsts, frames, parser.skipped)
