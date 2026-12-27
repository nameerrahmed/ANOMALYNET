"""Labeled traffic generator.

Writes real PCAP bytes (they open in Wireshark), which then go through exactly the
same reader and feature extractor as an uploaded capture. Attack strength varies from
barely visible to obvious so that detection is not trivially perfect.
"""
from __future__ import annotations

import io
import socket
import struct

import dpkt
import numpy as np

from .pcap_reader import ACK, FIN, PSH, RST, SYN, URG

ATTACKS = {
    "syn_flood": "SYN flood",
    "port_scan": "Port scan",
    "udp_flood": "UDP flood",
    "icmp_flood": "ICMP flood",
    "retransmission_storm": "Retransmission storm",
    "ssh_brute_force": "SSH brute force",
    "dns_tunnel": "DNS tunnel",
    "arp_spoof": "ARP spoofing",
    "host_sweep": "Host sweep",
    "http_flood": "HTTP flood",
    "slowloris": "Slowloris",
    "fragment_flood": "Fragment flood",
    "dns_amplification": "DNS amplification",
    "land_attack": "LAND attack",
    "rst_injection": "RST injection",
    "data_exfiltration": "Data exfiltration",
    "broadcast_storm": "Broadcast storm",
    "zero_window": "Zero-window stall",
}
SNAPLEN = 320  # bytes kept per frame, like `tcpdump -s 320`; the original length is recorded
MSS = 1448
GATEWAY = "10.0.0.1"


def _mac(ip: str) -> bytes:
    return b"\x02\x00" + socket.inet_aton(ip if ip.startswith("10.") else GATEWAY)


class Traffic:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.frames: list[tuple[float, bytes, str]] = []
        self.clients = [f"10.0.0.{i}" for i in r.choice(np.arange(20, 200), 12, replace=False)]
        self.servers = [f"203.0.113.{i}" for i in r.choice(np.arange(2, 250), 15, replace=False)]
        self.ttl = {s: int(r.integers(44, 60)) for s in self.servers}

    # --- frame builders -------------------------------------------------
    def _add(self, t, src, dst, proto, seg, label, ttl=None, offset=None, more=0):
        ip = dpkt.ip.IP(src=socket.inet_aton(src), dst=socket.inet_aton(dst), p=proto,
                        ttl=ttl or self.ttl.get(src, 64), id=int(self.rng.integers(65536)), data=seg)
        ip.len = len(ip)
        if offset is not None:
            ip.offset, ip.mf = offset // 8, more  # the header counts in 8-byte units
        mac = b"\xff" * 6 if dst.endswith(".255") else _mac(dst)
        eth = dpkt.ethernet.Ethernet(src=_mac(src), dst=mac, type=0x0800, data=ip)
        self.frames.append((t, bytes(eth), label))

    def tcp(self, t, src, sp, dst, dp, seq, ack, flags, data=b"", label="normal", win=501, ttl=None):
        self._add(t, src, dst, 6, dpkt.tcp.TCP(
            sport=sp, dport=dp, seq=seq % 2**32, ack=ack % 2**32, flags=flags, win=win, data=data), label, ttl)

    def udp(self, t, src, sp, dst, dp, data, label="normal"):
        self._add(t, src, dst, 17, dpkt.udp.UDP(sport=sp, dport=dp, ulen=8 + len(data), data=data), label)

    def icmp(self, t, src, dst, kind, n, label="normal", size=56):
        echo = dpkt.icmp.ICMP.Echo(id=77, seq=n % 65536, data=b"a" * size)
        self._add(t, src, dst, 1, dpkt.icmp.ICMP(type=kind, code=0, data=echo), label)

    def arp(self, t, op, sip, smac, tip, label="normal"):
        a = dpkt.arp.ARP(op=op, spa=socket.inet_aton(sip), sha=smac, tpa=socket.inet_aton(tip),
                         tha=_mac(tip) if op == 2 else b"\0" * 6)
        dst = _mac(tip) if op == 2 else b"\xff" * 6
        self.frames.append((t, bytes(dpkt.ethernet.Ethernet(src=smac, dst=dst, type=0x0806, data=a)), label))

    def port(self):
        return int(self.rng.integers(32768, 61000))

    def pick(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    # --- normal behaviour ----------------------------------------------
    def session(self, t, client, server, dport, segments, loss, storm=False):
        """One TCP connection: handshake, request/response rounds, close."""
        r = self.rng
        sp, rtt = self.port(), float(r.uniform(0.01, 0.09))
        cs, ss = int(r.integers(2**32)), int(r.integers(2**32))
        bad = "retransmission_storm" if storm else "normal"
        self.tcp(t, client, sp, server, dport, cs, 0, SYN)
        if not storm and r.random() < 0.01:  # server down: the client retries, then gives up
            self.tcp(t + 1, client, sp, server, dport, cs, 0, SYN)
            return
        t += rtt
        cs += 1
        self.tcp(t, server, dport, client, sp, ss, cs, SYN | ACK)
        ss += 1
        t += 0.0005
        self.tcp(t, client, sp, server, dport, cs, ss, ACK)
        for n in segments:
            req = r.bytes(int(r.integers(80, 600)))
            t += 0.001
            self.tcp(t, client, sp, server, dport, cs, ss, ACK | PSH, req)
            cs += len(req)
            t += rtt
            self.tcp(t, server, dport, client, sp, ss, cs, ACK)
            for k in range(n):
                size = MSS if k < n - 1 else int(r.integers(60, MSS))
                data = r.bytes(size)
                t += float(r.exponential(0.0015)) + (rtt / 2 if k % 10 == 9 else 0)
                self.tcp(t, server, dport, client, sp, ss, cs, ACK | PSH if k == n - 1 else ACK, data)
                if r.random() < loss:
                    # Lost on the way: duplicate ACKs, then the same bytes again.
                    for _ in range(int(r.integers(1, 4))):
                        t += 0.0008
                        self.tcp(t, client, sp, server, dport, cs, ss, ACK, label=bad)
                    tries, wait = 1, max(rtt, 0.05)
                    while storm and tries < 5 and r.random() < 0.4:
                        tries += 1
                    for _ in range(tries):
                        t += wait
                        wait *= 1.6
                        self.tcp(t, server, dport, client, sp, ss, cs, ACK, data, label=bad)
                ss += size
                if k % 2 or k == n - 1:
                    self.tcp(t + 0.0003, client, sp, server, dport, cs, ss, ACK)
            t += float(r.exponential(0.3))
        if r.random() < 0.05:
            self.tcp(t, client, sp, server, dport, cs, ss, RST | ACK)
            return
        self.tcp(t, client, sp, server, dport, cs, ss, FIN | ACK)
        self.tcp(t + rtt, server, dport, client, sp, ss, cs + 1, FIN | ACK)
        self.tcp(t + rtt + 0.0004, client, sp, server, dport, cs + 1, ss + 1, ACK)

    def dns(self, t, client, name, label="normal", answer=b"\x0a\x00\x00\x05", kind=1):
        q = dpkt.dns.DNS(id=int(self.rng.integers(65536)), qd=[dpkt.dns.DNS.Q(name=name, type=kind)])
        sp = self.port()
        self.udp(t, client, sp, GATEWAY, 53, bytes(q), label)
        q.qr = dpkt.dns.DNS_R
        self.udp(t + 0.01, GATEWAY, 53, client, sp, bytes(q) + answer, label)

    def upload(self, t, client, server, dport, n, per_s, label="normal"):
        """Client sends n full segments to a server."""
        r, sp = self.rng, self.port()
        cs, ss = int(r.integers(2**32)), int(r.integers(2**32))
        self.tcp(t, client, sp, server, dport, cs, 0, SYN, label=label)
        self.tcp(t + 0.03, server, dport, client, sp, ss, cs + 1, SYN | ACK, label=label)
        self.tcp(t + 0.0305, client, sp, server, dport, cs + 1, ss + 1, ACK, label=label)
        t, cs, ss = t + 0.031, cs + 1, ss + 1
        for k in range(n):
            t += float(r.exponential(1 / per_s))
            self.tcp(t, client, sp, server, dport, cs, ss, ACK, r.bytes(MSS), label)
            cs += MSS
            if k % 2:
                self.tcp(t + 0.0002, server, dport, client, sp, ss, cs, ACK, label=label)
        self.tcp(t + 0.001, client, sp, server, dport, cs, ss, FIN | ACK, label=label)

    def typing(self, t, client, server, seconds):
        """Interactive SSH: small packets both ways at typing speed."""
        r, sp = self.rng, self.port()
        cs, ss, end = int(r.integers(2**32)), int(r.integers(2**32)), t + seconds
        while t < end:
            t += 0.05 + float(r.exponential(0.25))
            self.tcp(t, client, sp, server, 22, cs, ss, ACK | PSH, r.bytes(36))
            cs += 36
            self.tcp(t + 0.03, server, 22, client, sp, ss, cs, ACK | PSH, r.bytes(36))
            ss += 36
            self.tcp(t + 0.0305, client, sp, server, 22, cs, ss, ACK)

    def background(self, start, end):
        r = self.rng
        words = ["www", "api", "cdn", "mail", "img", "static", "login", "news", "shop", "video"]
        t = start
        while t < end:
            # Load drifts slowly and has occasional benign bursts.
            level = 1.6 + np.sin(t / 47) * 0.8 + (3 if (t // 20) % 9 == 4 else 0)
            t += float(r.exponential(1 / level))
            if t >= end:
                break
            c, s = self.pick(self.clients), self.pick(self.servers)
            host = f"{self.pick(words)}.{self.pick(words)}{int(r.integers(99))}.example.com"
            if r.random() < 0.08:  # content networks use long machine-made names
                host = f"r{int(r.integers(9))}---sn-{int(r.integers(1e9)):x}." + host
            self.dns(t, c, host)
            rounds = int(r.integers(1, 4))
            seg = [int(min(120, r.lognormal(1.9, 0.9))) + 1 for _ in range(rounds)]
            if r.random() < 0.03:
                seg = [int(r.integers(150, 400))]  # bulk download
            loss = 0.0 if r.random() < 0.6 else float(r.uniform(0, 0.03))
            self.session(t + 0.02, c, s, int(r.choice([443, 443, 443, 80, 22, 993])), seg, loss)
        for t in np.arange(start + 0.5, end, 1.7):
            if r.random() < 0.5:
                c, s = self.pick(self.clients), self.pick(self.servers)
                for k in range(int(r.integers(1, 5))):
                    self.icmp(t + k * 0.25, c, s, 8, k)
                    self.icmp(t + k * 0.25 + 0.03, s, c, 0, k)
        for t in np.arange(start + 0.2, end, 4.0):
            c = self.pick(self.clients)
            self.arp(t, 1, c, _mac(c), GATEWAY)
            self.arp(t + 0.001, 2, GATEWAY, _mac(GATEWAY), c)
        for t in np.arange(start + 5, end, 31.0):  # a UDP media stream
            c, s, sp = self.pick(self.clients), self.pick(self.servers), self.port()
            self.udp(t - 0.05, c, sp, s, 443, r.bytes(1200))
            for k in range(int(r.integers(80, 300))):
                self.udp(t + k * 0.03, s, 443, c, sp, r.bytes(int(r.integers(300, 1200))))

        def some(every):
            t = start + float(r.uniform(1, every))
            while t < end:
                yield t
                t += float(r.exponential(every)) + 1

        for t in some(45):  # backups and photo sync
            self.upload(t, self.pick(self.clients), self.pick(self.servers), 443,
                        int(r.integers(40, 250)), float(r.uniform(30, 120)))
        for t in some(60):
            self.typing(t, self.pick(self.clients), self.pick(self.servers), float(r.uniform(5, 20)))
        for t in some(12):  # printers and other devices announcing themselves
            c = self.pick(self.clients)
            for k in range(int(r.integers(1, 4))):
                self.udp(t + k * 0.2, c, 5353, "10.0.0.255", 5353, r.bytes(int(r.integers(60, 300))))
        for t in some(150):  # a large UDP datagram split in two
            c, s = self.pick(self.clients), self.pick(self.servers)
            self._add(t, c, s, 17, bytes(dpkt.udp.UDP(sport=self.port(), dport=2049, ulen=2008, data=r.bytes(1472))), "normal", offset=0, more=1)
            self._add(t + 0.0001, c, s, 17, r.bytes(528), "normal", offset=1480)
        for t in some(120):  # a slow receiver briefly closes its window
            c, s, sp = self.pick(self.clients), self.pick(self.servers), self.port()
            self.tcp(t, c, sp, s, 443, 1000, 5000, ACK, win=0)
            self.tcp(t + 0.2, c, sp, s, 443, 1000, 5000, ACK)

    # --- anomalies -------------------------------------------------------
    def attack(self, kind, t, dur, strength):
        """strength in 0..1: from hard to notice to blatant."""
        r = self.rng
        rate = lambda lo, hi: lo * (hi / lo) ** strength
        victim = self.pick(self.servers)
        bot = self.pick(self.clients)

        def times(per_s):
            return np.sort(r.uniform(t, t + dur, max(3, int(per_s * dur))))

        if kind == "syn_flood":
            spoof = r.random() < 0.5
            for x in times(rate(15, 500)):
                src = f"198.51.100.{int(r.integers(1, 255))}" if spoof else bot
                self.tcp(x, src, self.port(), victim, 443, int(r.integers(2**32)), 0, SYN, label=kind, win=1024)
        elif kind == "port_scan":
            style = self.pick([SYN, SYN, 0, FIN | PSH | URG])
            for x in times(rate(6, 250)):
                sp, dp, seq = self.port(), int(r.integers(1, 10000)), int(r.integers(2**32))
                self.tcp(x, bot, sp, victim, dp, seq, 0, style, label=kind, win=1024)
                if r.random() < 0.6:
                    self.tcp(x + 0.02, victim, dp, bot, sp, 0, seq + 1, RST | ACK, label=kind, win=0)
        elif kind == "udp_flood":
            for x in times(rate(40, 700)):
                self.udp(x, bot, self.port(), victim, int(r.integers(1, 65535)),
                         r.bytes(int(r.integers(100, 1000))), kind)
        elif kind == "icmp_flood":
            size = int(r.integers(56, 1200))
            for k, x in enumerate(times(rate(15, 500))):
                self.icmp(x, bot, victim, 8, k, kind, size)
                if r.random() < 0.5:
                    self.icmp(x + 0.02, victim, bot, 0, k, kind, size)
        elif kind == "retransmission_storm":
            loss = 0.08 + 0.4 * strength
            for x in times(rate(0.6, 3)):
                self.session(x, self.pick(self.clients), victim, 443,
                             [int(r.integers(10, 40))], loss, storm=True)
        elif kind == "ssh_brute_force":
            for x in times(rate(1.5, 15)):
                before = len(self.frames)
                self.session(x, bot, victim, 22, [1, 1], 0.0)
                self.frames[before:] = [(a, b, kind) for a, b, _ in self.frames[before:]]
        elif kind == "dns_tunnel":
            alphabet = list("abcdefghijklmnopqrstuvwxyz234567")
            for x in times(rate(2, 40)):
                chunks = ["".join(r.choice(alphabet, int(25 + 30 * strength))) for _ in range(3)]
                self.dns(x, bot, ".".join(chunks) + ".t.example.net", kind, r.bytes(120), kind=16)
        elif kind == "arp_spoof":
            for x in times(rate(1.5, 15)):
                self.arp(x, 2, GATEWAY, _mac(bot), self.pick(self.clients), kind)
        elif kind == "host_sweep":
            style = self.pick(["arp", "icmp", "tcp"])
            for k, x in enumerate(times(rate(6, 120))):
                host = f"10.0.0.{k % 253 + 1}"
                if host == bot:
                    continue
                if style == "arp":
                    self.arp(x, 1, bot, _mac(bot), host, kind)
                elif style == "icmp":
                    self.icmp(x, bot, host, 8, k, kind, 32)
                else:
                    self.tcp(x, bot, self.port(), host, 445, int(r.integers(2**32)), 0, SYN, label=kind, win=1024)
        elif kind == "http_flood":
            for x in times(rate(5, 45)):
                before = len(self.frames)
                self.session(x, bot, victim, 80, [int(r.integers(1, 5))], 0.0)
                self.frames[before:] = [(a, b, kind) for a, b, _ in self.frames[before:]]
        elif kind == "slowloris":
            for x in t + r.uniform(0, 1.5, int(rate(15, 250))):
                sp, seq, x = self.port(), int(r.integers(2**32)), float(x)
                self.tcp(x, bot, sp, victim, 80, seq, 0, SYN, label=kind)
                self.tcp(x + 0.02, victim, 80, bot, sp, 900, seq + 1, SYN | ACK, label=kind)
                self.tcp(x + 0.0205, bot, sp, victim, 80, seq + 1, 901, ACK, label=kind)
                seq += 1
                while x < t + dur:
                    self.tcp(x + 0.03, bot, sp, victim, 80, seq, 901, ACK | PSH, b"X-a: %d\r\n" % r.integers(1000, 9999), kind)
                    self.tcp(x + 0.05, victim, 80, bot, sp, 901, seq + 11, ACK, label=kind)
                    seq += 11
                    x += float(r.uniform(1.5, 3))
        elif kind == "fragment_flood":
            for x in times(rate(10, 400)):
                self._add(x, bot, victim, 17, r.bytes(int(r.integers(8, 400)) // 8 * 8), kind,
                          offset=int(r.integers(0, 4000)) * 8, more=int(r.random() < 0.8))
        elif kind == "dns_amplification":
            q = dpkt.dns.DNS(id=7, qr=1, qd=[dpkt.dns.DNS.Q(name="example.org", type=255)])
            for x in times(rate(10, 400)):
                self.udp(x, self.pick(self.servers), 53, bot, self.port(), bytes(q) + r.bytes(int(r.integers(900, 1300))), kind)
        elif kind == "land_attack":
            for x in times(rate(2, 100)):
                self.tcp(x, victim, 139, victim, 139, int(r.integers(2**32)), 0, SYN, label=kind)
        elif kind == "rst_injection":
            for x in times(rate(3, 40)):
                self.tcp(x, victim, 443, self.pick(self.clients), self.port(), int(r.integers(2**32)), 0, RST, label=kind, win=0, ttl=128)
        elif kind == "data_exfiltration":
            per_s = rate(150, 900)
            self.upload(t, bot, victim, 443, int(per_s * dur), per_s, kind)
        elif kind == "broadcast_storm":
            data = r.bytes(int(r.integers(60, 400)))
            for x in times(rate(15, 700)):
                self.udp(x, bot, 137, "10.0.0.255", 137, data, kind)
        elif kind == "zero_window":
            sps = [self.port() for _ in range(5)]
            for x in times(rate(2, 25)):
                sp = self.pick(sps)
                self.tcp(x, victim, 443, bot, sp, 4999, 1000, ACK, b"\0", kind)
                self.tcp(x + 0.02, bot, sp, victim, 443, 1000, 5000, ACK, label=kind, win=0)
        else:
            raise ValueError(kind)

    def finish(self) -> tuple[bytes, list[str]]:
        self.frames.sort(key=lambda f: f[0])
        buf = io.BytesIO()
        buf.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, SNAPLEN, 1))
        for ts, frame, _ in self.frames:
            kept, us = frame[:SNAPLEN], round(ts * 1e6)
            buf.write(struct.pack("<IIII", us // 10**6, us % 10**6, len(kept), len(frame)) + kept)
        return buf.getvalue(), [f[2] for f in self.frames]


T0 = 1_760_000_000.0


def normal(seed: int, seconds: int):
    tr = Traffic(seed)
    tr.background(T0, T0 + seconds)
    return tr.finish()


def mixed(seed: int, kinds: list[str], episodes: int, dur=(6, 14), gap=(8, 16), strength=None):
    """Background traffic with shuffled attack episodes on top."""
    tr = Traffic(seed)
    order = [k for k in kinds for _ in range(episodes)]
    tr.rng.shuffle(order)
    t = T0 + 15
    for k in order:
        d = float(tr.rng.uniform(*dur))
        tr.attack(k, t, d, float(tr.rng.random()) if strength is None else strength)
        t += d + float(tr.rng.uniform(*gap))
    tr.background(T0, t)
    return tr.finish()
