"""PCAP preprocessing: raw frames -> one compact record per packet.

read_capture()   reads a whole file
Parser           handles one packet at a time, also for the live monitor
TcpTracker       remembers TCP connections, to find retransmissions and duplicate ACKs
Capture          the result: one array per field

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

# The number columns of a Capture. 0/1 columns answer a question, for example retrans: was this sent before?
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


def network_layer(linktype: int, buf: bytes):
    """Unpack the outer frame and return the IP or ARP packet inside. The link type says what the outer frame is."""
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
            net = network_layer(self.linktype, buf)
        except CaptureError:
            raise
        except Exception:
            self.skipped += 1
            return None

        r = dict.fromkeys(NUMERIC, 0)  # the record of this packet; everything not set below stays 0
        r["ts"], r["length"] = ts, len(buf)
        if isinstance(net, dpkt.arp.ARP):
            src, dst = self._read_arp(net, ts, r)
        elif isinstance(net, (dpkt.ip.IP, dpkt.ip6.IP6)):
            src, dst = self._read_ip(net, r)
        else:
            self.skipped += 1
            return None
        self._compare_with_earlier(src, dst, r)
        return tuple(r.values()), src, dst  # in the order of NUMERIC

    def _read_arp(self, arp, ts, r):
        r["proto"] = -1  # our own number for ARP, which is not an IP protocol
        r["arp_reply"] = int(arp.op == dpkt.arp.ARP_OP_REPLY)
        if arp.spa != b"\0\0\0\0":
            # Remember which MAC address uses this IP address. A second one is a sign of ARP spoofing.
            owner = self.arp_owner.setdefault(arp.spa, [arp.sha, ts])
            if owner[0] != arp.sha:
                r["arp_conflict"] = 1
            else:
                owner[1] = ts
        return _ip(arp.spa, self.ips), _ip(arp.tpa, self.ips)

    def _read_ip(self, ip, r):
        v4 = isinstance(ip, dpkt.ip.IP)
        src, dst = _ip(ip.src, self.ips), _ip(ip.dst, self.ips)
        r["proto"], r["ttl"] = (ip.p, ip.ttl) if v4 else (ip.nxt, ip.hlim)
        r["land"] = int(ip.src == ip.dst and ip.src[0] != 127)
        if v4:
            r["length"] = max(r["length"], ip.len + 14)
            r["frag"] = int(bool(ip.mf) or ip.offset > 0)
            r["bcast"] = int(ip.dst[3] == 255 or ip.dst[0] >= 224)
        else:
            r["bcast"] = int(ip.dst[0] == 0xFF)

        # Header lengths, not captured bytes, so a capture that cut its packets short is harmless.
        length_known = v4 and ip.len
        inside = ip.data
        if isinstance(inside, dpkt.tcp.TCP):
            r["payload"] = max(0, ip.len - ip.hl * 4 - inside.off * 4) if length_known else len(inside.data)
            self._read_tcp(inside, src, dst, r)
        elif isinstance(inside, dpkt.udp.UDP):
            self._read_udp(inside, r)
        else:
            r["payload"] = max(0, ip.len - ip.hl * 4) if length_known else len(bytes(inside))
            if r["proto"] == 58:
                r["proto"] = 1  # ICMPv6 is treated like ICMP
        return src, dst

    def _read_tcp(self, tcp, src, dst, r):
        flags = tcp.flags & 0x3F
        r["proto"], r["sport"], r["dport"], r["flags"], r["win"] = 6, tcp.sport, tcp.dport, flags, tcp.win
        there, back = (src, tcp.sport, dst, tcp.dport), (dst, tcp.dport, src, tcp.sport)
        known = there in self.tracker.dirs or back in self.tracker.dirs
        r["stray_rst"] = int(bool(flags & RST) and not known)
        r["retrans"], r["dupack"], r["ooo"] = self.tracker.update(
            there, back, tcp.seq, tcp.ack, flags, tcp.win, r["payload"])
        r["entropy"] = _entropy(tcp.data)

    def _read_udp(self, udp, r):
        r["proto"], r["sport"], r["dport"] = 17, udp.sport, udp.dport
        r["payload"] = max(0, udp.ulen - 8)
        r["entropy"] = _entropy(bytes(udp.data))
        if 53 in (udp.sport, udp.dport):
            try:
                questions = dpkt.dns.DNS(bytes(udp.data)).qd
                r["qname_len"] = len(questions[0].name) if questions else 0
            except Exception:
                pass  # not a readable DNS message

    def _compare_with_earlier(self, src, dst, r):
        """The time since the last packet of this flow, and whether a UDP reply was ever asked for."""
        ts, proto, sport, dport = r["ts"], r["proto"], r["sport"], r["dport"]
        reply_from_service = proto == 17 and 0 < sport < 1024 and sport not in (67, 68) and dport != sport
        if reply_from_service and not r["bcast"]:
            r["unasked"] = int((dst, dport, src, sport, 17) not in self.last_seen)
        flow = (src, sport, dst, dport, proto)
        r["flow_gap"] = ts - self.last_seen.get(flow, ts)
        self.last_seen[flow] = ts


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
