"""Packet-level and window-level features, shared by training and analysis."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .capture import ACK, FIN, PSH, RST, SYN, URG, Capture


# A capture on the sending or receiving computer shows merged packets of up to 64 KB, because the
# network card splits and joins them. On the wire no Ethernet frame is longer than this.
FULL_FRAME = 1514


@dataclass(frozen=True)
class Feature:
    key: str
    label: str
    group: str
    about: str
    unit: str = ""       # "%" values are stored as 0..1
    log: bool = False    # heavy-tailed: log-scale before modelling
    floor: float = 0.05  # smallest spread treated as meaningful when scaling


PACKET = [
    Feature("length", "Packet length", "Size", "Bytes on the wire", "B", floor=50),
    Feature("payload", "Payload size", "Size", "Bytes after the transport header", "B", floor=50),
    Feature("entropy", "Payload entropy", "Size", "Randomness of the payload, 0 to 8 bits per byte", "bits", floor=0.5),
    Feature("ttl", "TTL", "Header", "IP time to live", floor=4),
    Feature("win", "TCP window", "Header", "Advertised receive window", "B", log=True, floor=0.5),
    Feature("tcp", "Is TCP", "Protocol", "1 when the packet is TCP", floor=0.3),
    Feature("udp", "Is UDP", "Protocol", "1 when the packet is UDP", floor=0.3),
    Feature("icmp", "Is ICMP", "Protocol", "1 when the packet is ICMP", floor=0.3),
    Feature("syn", "SYN only", "TCP flags", "Connection request", floor=0.25),
    Feature("rst", "RST", "TCP flags", "Connection reset", floor=0.25),
    Feature("fin", "FIN", "TCP flags", "Connection close", floor=0.25),
    Feature("bad_flags", "Illegal flags", "TCP flags", "NULL, XMAS or SYN+FIN combinations", floor=0.1),
    Feature("retrans", "Retransmission", "TCP health", "Same bytes already sent on this flow", floor=0.15),
    Feature("dupack", "Duplicate ACK", "TCP health", "Receiver repeating an ACK for missing data", floor=0.15),
    Feature("ooo", "Out of order", "TCP health", "Segment older than the newest one seen", floor=0.15),
    Feature("dport_low", "To service port", "Ports", "Destination port below 1024", floor=0.3),
    Feature("sport_low", "From service port", "Ports", "Source port below 1024", floor=0.3),
    Feature("flow_gap", "Gap in flow", "Timing", "Time since the previous packet of this flow", "s", log=True, floor=0.05),
    Feature("qname_len", "DNS name length", "DNS / ARP", "Characters in the queried name", floor=5),
    Feature("arp_conflict", "ARP conflict", "DNS / ARP", "IP address claimed by a second MAC", floor=0.1),
    Feature("frag", "IP fragment", "Header", "Part of a fragmented IP packet", floor=0.1),
    Feature("land", "Same source and target", "Header", "Source and destination address are equal", floor=0.1),
    Feature("unasked", "Unrequested reply", "Ports", "UDP reply from a service that was never asked", floor=0.1),
    Feature("bcast", "Broadcast", "Ports", "Sent to everyone or to a multicast group", floor=0.15),
    Feature("stray_rst", "RST without connection", "TCP flags", "Reset for a connection that was never seen", floor=0.1),
]

WINDOW = [
    Feature("pps", "Packet rate", "Volume", "Packets per second", "/s", log=True, floor=0.3),
    Feature("bps", "Byte rate", "Volume", "Bytes per second", "B/s", log=True, floor=0.4),
    Feature("mean_len", "Mean packet length", "Volume", "Average bytes per packet", "B", floor=60),
    Feature("std_len", "Length variation", "Volume", "Spread of packet lengths", "B", floor=60),
    Feature("tcp_share", "TCP share", "Protocol mix", "Share of packets that are TCP", "%"),
    Feature("udp_share", "UDP share", "Protocol mix", "Share of packets that are UDP", "%"),
    Feature("icmp_share", "ICMP share", "Protocol mix", "Share of packets that are ICMP", "%", floor=0.03),
    Feature("syn_rate", "SYN share", "TCP flags", "Connection requests out of all TCP packets", "%", floor=0.03),
    Feature("syn_unanswered", "Unanswered SYNs", "TCP flags", "SYNs without a matching number of SYN-ACKs", "%", floor=0.08),
    Feature("rst_rate", "RST share", "TCP flags", "Resets out of all TCP packets", "%", floor=0.02),
    Feature("bad_flags", "Illegal flags", "TCP flags", "NULL, XMAS or SYN+FIN out of all TCP packets", "%", floor=0.01),
    Feature("retrans_rate", "Retransmission rate", "TCP health", "Retransmitted packets out of all TCP packets", "%", floor=0.01),
    Feature("dupack_rate", "Duplicate ACK rate", "TCP health", "Duplicate ACKs out of all TCP packets", "%", floor=0.01),
    Feature("ooo_rate", "Out-of-order rate", "TCP health", "Out-of-order segments out of all TCP packets", "%", floor=0.01),
    Feature("sources", "Distinct sources", "Hosts and ports", "Source addresses seen", log=True, floor=0.3),
    Feature("max_ports", "Ports probed by one host", "Hosts and ports", "Most service ports one source tried on one target", log=True, floor=0.3),
    Feature("max_conns", "Connections to one service", "Hosts and ports", "Most new connections from one source to one port", log=True, floor=0.3),
    Feature("top_dst_share", "Busiest target share", "Hosts and ports", "Share of packets sent to a single address", "%", floor=0.08),
    Feature("gap_cv", "Burstiness", "Timing", "Variation of the gaps between packets", floor=0.4),
    Feature("dns_rate", "DNS query rate", "DNS / ARP", "DNS queries per second", "/s", log=True, floor=0.3),
    Feature("qname_len", "DNS name length", "DNS / ARP", "Longest queried name", floor=6),
    Feature("arp_replies", "ARP reply rate", "DNS / ARP", "ARP replies per second", "/s", log=True, floor=0.2),
    Feature("arp_conflicts", "ARP conflicts", "DNS / ARP", "IP addresses claimed by a second MAC, per second", "/s", log=True, floor=0.1),
    Feature("udp_ports", "UDP ports hit by one host", "Hosts and ports", "Most UDP ports one source sent to on one target", log=True, floor=0.3),
    Feature("hosts_tried", "Targets tried by one host", "Hosts and ports", "Most targets one source tried to reach", log=True, floor=0.3),
    Feature("top_src_pps", "Busiest sender rate", "Volume", "Packets per second from the busiest source", "/s", log=True, floor=0.3),
    Feature("upload_bps", "Upload rate of one host", "Volume", "Payload bytes per second from the busiest uploader to one service", "B/s", floor=8000),
    Feature("bcast_pps", "Broadcast rate", "Volume", "Broadcast and multicast packets per second", "/s", log=True, floor=0.3),
    Feature("frag_rate", "Fragment share", "Headers", "IP fragments out of all packets", "%", floor=0.02),
    Feature("land", "Same source and target", "Headers", "Packets whose source equals their target", "%", floor=0.005),
    Feature("ttl_spread", "TTL jump of one host", "Headers", "Largest TTL difference between TCP packets of one source", floor=8),
    Feature("zero_win", "Zero-window rate", "TCP health", "Packets announcing a full receive buffer, per second", "/s", log=True, floor=0.2),
    Feature("tiny_sends", "Tiny sends to one service", "Hosts and ports", "Most packets with 1 to 60 bytes from one source to one service", log=True, floor=0.4),
    Feature("unasked_pps", "Unrequested replies", "DNS / ARP", "UDP replies nobody asked for, per second", "/s", log=True, floor=0.2),
    Feature("parallel", "Parallel connections", "Hosts and ports", "Most connections one source keeps open to one service", log=True, floor=0.25),
    Feature("worst_retrans", "Worst connection's retransmissions", "TCP health", "Highest retransmission share of a single connection", "%", floor=0.02),
    Feature("stray_rst", "RSTs without connection", "TCP flags", "Resets for connections that were never seen, per second", "/s", log=True, floor=0.2),
    Feature("icmp_pps", "Ping rate of one host", "Volume", "ICMP packets per second from the busiest source", "/s", log=True, floor=0.3),
    Feature("target_syns", "New connections to one target", "Hosts and ports", "SYNs per second to the busiest target", "/s", log=True, floor=0.3),
]

LEVELS = {"packet": PACKET, "window": WINDOW}


def _bad_flags(flags, tcp):
    null = flags == 0
    xmas = (flags & (FIN | PSH | URG)) == (FIN | PSH | URG)
    synfin = (flags & (SYN | FIN)) == (SYN | FIN)
    return tcp & (null | xmas | synfin)


def packet_features(cap: Capture) -> np.ndarray:
    c = cap.cols
    flags = c["flags"].astype(int)
    tcp = c["proto"] == 6
    derived = {
        "tcp": tcp,
        "udp": c["proto"] == 17,
        "icmp": c["proto"] == 1,
        "syn": tcp & ((flags & (SYN | ACK)) == SYN),
        "rst": tcp & ((flags & RST) > 0),
        "fin": tcp & ((flags & FIN) > 0),
        "bad_flags": _bad_flags(flags, tcp),
        "dport_low": (c["dport"] > 0) & (c["dport"] < 1024),
        "sport_low": (c["sport"] > 0) & (c["sport"] < 1024),
        # ARP has no TTL. A 0 would read as extreme, so use the common default.
        "length": np.minimum(c["length"], FULL_FRAME),
        "payload": np.minimum(c["payload"], 1460),
        "ttl": np.where(c["proto"] == -1, 64, c["ttl"]),
    }
    return np.column_stack([
        (derived[f.key] if f.key in derived else c[f.key]).astype(float) for f in PACKET])


def window_bounds(cap: Capture, mode: str, size: float) -> list[tuple[int, int]]:
    """Half-open packet index ranges. Near-empty windows carry no evidence and are dropped."""
    n = len(cap)
    if mode == "count":
        size = int(size)
        return [(a, min(a + size, n)) for a in range(0, n, size) if min(a + size, n) - a >= min(size, 5)]
    ts = cap.cols["ts"]
    slot = np.floor((ts - ts[0]) / size).astype(np.int64)
    cuts = np.flatnonzero(np.diff(slot)) + 1
    edges = [0, *cuts.tolist(), n]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b - a >= 5]


def syn_like(flags, proto):
    tcp = proto == 6
    return tcp & ((flags & (SYN | ACK)) == SYN) | _bad_flags(flags, tcp)


def _most(keys) -> int:
    """How often the most frequent key occurs."""
    return max(Counter(keys).values(), default=0)


def _largest_sum(keys, amounts) -> float:
    total = defaultdict(float)
    for key, amount in zip(keys, amounts.tolist()):
        total[key] += amount
    return max(total.values(), default=0)


def _ttl_spread(src, ttl) -> float:
    """Largest TTL difference within one source."""
    seen = defaultdict(set)
    for host, value in zip(src.tolist(), ttl.tolist()):
        seen[host].add(value)
    return max((max(v) - min(v) for v in seen.values()), default=0)


def _worst_retrans(flows, repeated) -> float:
    """Highest share of retransmissions in one connection."""
    sent, again = Counter(flows), Counter(f for f, r in zip(flows, repeated.tolist()) if r)
    # +5 keeps a single retransmission on a nearly silent connection from reading as 50 %.
    return max((n / (sent[f] + 5) for f, n in again.items()), default=0.0)


def window_features(cap: Capture, bounds, mode: str, size: float) -> np.ndarray:
    c = cap.cols
    flags_all = c["flags"].astype(int)
    out = np.zeros((len(bounds), len(WINDOW)))
    for w, (a, b) in enumerate(bounds):
        s = slice(a, b)
        n = b - a
        ts, length, proto = c["ts"][s], c["length"][s], c["proto"][s]
        flags, dport = flags_all[s], c["dport"][s]
        src, dst, sport = cap.src[s], cap.dst[s], c["sport"][s]
        up = (dport > 0) & (dport < 1024) & (c["payload"][s] > 0)
        # Anything that tries to reach a host: SYN, stealth probe, ping, ARP request, UDP to a service.
        reach = np.flatnonzero(syn_like(flags, proto) | (proto == 1) | (up & (proto == 17))
                               | ((proto == -1) & (c["arp_reply"][s] == 0)))
        tiny = np.flatnonzero(up & (proto == 6) & (c["payload"][s] <= 60))
        udp_i = np.flatnonzero((proto == 17) & (c["bcast"][s] == 0))
        # Count windows have no fixed length, so use the time they actually span.
        dur = size if mode == "time" else max(float(ts[-1] - ts[0]), 1e-3)
        tcp = proto == 6
        nt = max(int(tcp.sum()), 1)
        syn = tcp & ((flags & (SYN | ACK)) == SYN)
        synack = tcp & ((flags & (SYN | ACK)) == (SYN | ACK))
        nsyn = int(syn.sum())
        # One probe per (source, target, port): SYNs plus stealth-scan flag tricks.
        probe = np.flatnonzero(syn | _bad_flags(flags, tcp))
        conns = [(src[i], dst[i], int(dport[i])) for i in probe]
        dns = (proto == 17) & (dport == 53)
        gaps = np.diff(ts)
        mean_gap = gaps.mean() if len(gaps) else 0.0

        def flows(mask):
            return list(zip(src[mask].tolist(), dst[mask].tolist(), dport[mask].tolist(), sport[mask].tolist()))

        v = {
            "pps": n / dur,
            "bps": length.sum() / dur,
            "mean_len": np.minimum(length, FULL_FRAME).mean(),
            "std_len": np.minimum(length, FULL_FRAME).std(),
            "tcp_share": tcp.mean(),
            "udp_share": (proto == 17).mean(),
            "icmp_share": (proto == 1).mean(),
            "syn_rate": nsyn / nt,
            # +2 keeps one or two unlucky SYNs from reading as 100 %.
            "syn_unanswered": max(0, nsyn - int(synack.sum())) / (nsyn + 2),
            "rst_rate": (tcp & ((flags & RST) > 0)).sum() / nt,
            "bad_flags": _bad_flags(flags, tcp).sum() / nt,
            "retrans_rate": c["retrans"][s].sum() / nt,
            "dupack_rate": c["dupack"][s].sum() / nt,
            "ooo_rate": c["ooo"][s].sum() / nt,
            "sources": len(set(src.tolist())),
            "max_ports": _most([(x, y) for x, y, _ in set(conns)]),
            "max_conns": _most(conns),
            "top_dst_share": max(np.unique(dst, return_counts=True)[1]) / n,
            "gap_cv": gaps.std() / mean_gap if mean_gap > 0 else 0.0,
            "dns_rate": dns.sum() / dur,
            "qname_len": c["qname_len"][s].max(),
            "arp_replies": c["arp_reply"][s].sum() / dur,
            "arp_conflicts": c["arp_conflict"][s].sum() / dur,
            "udp_ports": _most([(x, y) for x, y, _ in {(src[i], dst[i], int(dport[i])) for i in udp_i}]),
            "hosts_tried": _most([x for x, _ in {(src[i], dst[i]) for i in reach}]),
            "top_src_pps": max(np.unique(src, return_counts=True)[1]) / dur,
            "upload_bps": _largest_sum(zip(src[up], dst[up], dport[up]), c["payload"][s][up]) / dur,
            "bcast_pps": c["bcast"][s].sum() / dur,
            "frag_rate": c["frag"][s].mean(),
            "land": c["land"][s].mean(),
            # Discovery protocols use TTL 1 and 255 by design, so only TCP tells.
            "ttl_spread": _ttl_spread(src[tcp], c["ttl"][s][tcp]),
            "zero_win": (tcp & (c["win"][s] == 0) & ((flags & (RST | SYN)) == 0) & (flags != 0)).sum() / dur,
            "tiny_sends": _most([(src[i], dst[i], int(dport[i])) for i in tiny]),
            "unasked_pps": c["unasked"][s].sum() / dur,
            "parallel": _most((x, y, p) for x, y, p, _ in set(flows(up | (syn & (dport > 0))))),
            "worst_retrans": _worst_retrans(flows(tcp), c["retrans"][s][tcp]),
            "stray_rst": c["stray_rst"][s].sum() / dur,
            "icmp_pps": _most(src[proto == 1].tolist()) / dur,
            "target_syns": _most(dst[syn].tolist()) / dur,
        }
        out[w] = [v[f.key] for f in WINDOW]
    return out


def window_labels(cap: Capture, bounds) -> np.ndarray:
    """Attack name when 3+ attack packets are inside, "" when there is too little to judge.

    A packet label of "" means the dataset does not say for sure what the packet is.
    """
    out = []
    for a, b in bounds:
        lab = cap.labels[a:b]
        bad = lab[(lab != "normal") & (lab != "")]
        if len(bad) < 3:
            out.append("" if (lab != "normal").any() else "normal")
        else:
            names, counts = np.unique(bad, return_counts=True)
            out.append(str(names[counts.argmax()]))
    return np.array(out)
