"""Extract bidirectional IP flow measurements using Wireshark's TShark."""

import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd


CAPTURE_SUFFIXES = {".pcap", ".pcapng", ".cap"}
FIELDS = [
    "frame.number", "frame.time_epoch", "ip.src", "ip.dst", "ipv6.src", "ipv6.dst",
    "ip.proto", "ipv6.nxt", "ip.len", "ipv6.plen", "tcp.srcport", "tcp.dstport",
    "udp.srcport", "udp.dstport", "tcp.stream", "udp.stream", "_ws.col.Protocol",
]


def tshark_path():
    executable = shutil.which("tshark")
    if executable:
        return executable
    for root in (Path("C:/Program Files"), Path("C:/Program Files (x86)")):
        candidate = root / "Wireshark" / "tshark.exe"
        if candidate.is_file():
            return str(candidate)
    raise ValueError("Install Wireshark with TShark and Npcap to analyze packet captures.")


def tshark(*args, timeout=90):
    try:
        result = subprocess.run(
            [tshark_path(), *args], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Packet capture processing timed out. Try a smaller capture.") from exc
    except OSError as exc:
        raise ValueError("Unable to start TShark.") from exc
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        raise ValueError(detail[-1] if detail else "TShark could not read the capture.")
    return result.stdout


def capture_flows(path, live=False):
    args = ["-n", "-r", str(path), "-Y", "ip or ipv6", "-T", "fields",
            "-E", "occurrence=f", "-E", "separator=/t"]
    for field in FIELDS:
        args.extend(["-e", field])
    frame = parse_flows(tshark(*args))
    return frame if live else frame.drop(columns=["discovery_protocol"], errors="ignore")


def parse_flows(output):
    flows = {}
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) != len(FIELDS):
            continue
        (number, timestamp, ip_src, ip_dst, v6_src, v6_dst, ip_proto, v6_proto,
         ip_len, v6_len, tcp_src, tcp_dst, udp_src, udp_dst, tcp_stream, udp_stream, decoded) = parts
        source, destination = ip_src or v6_src, ip_dst or v6_dst
        if not source or not destination:
            continue
        protocol = "tcp" if tcp_src else "udp" if udp_src else {
            "1": "icmp", "58": "ipv6-icmp", "47": "gre", "50": "esp"
        }.get(ip_proto or v6_proto, f"ip-{ip_proto or v6_proto or 'unknown'}")
        sport, dport = tcp_src or udp_src, tcp_dst or udp_dst
        endpoints = ((source, sport), (destination, dport))
        key = (protocol, tuple(sorted(endpoints)), tcp_stream or udp_stream)
        try:
            size = int(ip_len) if ip_len else int(v6_len) + 40
            instant = float(timestamp)
            packet = int(number)
        except ValueError:
            continue
        if key not in flows:
            flows[key] = {
                "proto": protocol, "src_ip": source, "dst_ip": destination,
                "src_port": sport, "dst_port": dport, "first_packet": packet,
                "last_packet": packet, "timestamp": instant, "end_timestamp": instant,
                "spkts": 0, "dpkts": 0, "sbytes": 0, "dbytes": 0,
            }
        flow = flows[key]
        if flow.setdefault("discovery_protocol", decoded.upper()) != decoded.upper():
            flow["discovery_protocol"] = "mixed"
        forward = endpoints[0] == (flow["src_ip"], flow["src_port"])
        prefix = "s" if forward else "d"
        flow[prefix + "pkts"] += 1
        flow[prefix + "bytes"] += size
        flow["last_packet"] = packet
        flow["timestamp"] = min(flow["timestamp"], instant)
        flow["end_timestamp"] = max(flow["end_timestamp"], instant)
    for flow in flows.values():
        flow["dur"] = flow["end_timestamp"] - flow["timestamp"]
        packets = flow["spkts"] + flow["dpkts"]
        flow["rate"] = packets / flow["dur"] if flow["dur"] > 0 else 0
        flow["smean"] = flow["sbytes"] / flow["spkts"] if flow["spkts"] else 0
        flow["dmean"] = flow["dbytes"] / flow["dpkts"] if flow["dpkts"] else 0
    return pd.DataFrame(flows.values())


def read_capture(source, filename):
    with tempfile.TemporaryDirectory(prefix="anomalynet-") as folder:
        path = Path(folder) / ("traffic" + Path(filename).suffix.lower())
        source.seek(0)
        with path.open("wb") as target:
            shutil.copyfileobj(source, target)
        return capture_flows(path)


def interfaces():
    result = []
    for line in tshark("-D", timeout=15).splitlines():
        index, separator, name = line.partition(". ")
        if separator and index.isdigit():
            result.append({"id": index, "name": name})
    return result


def capture_window(interface, seconds=10):
    with tempfile.TemporaryDirectory(prefix="anomalynet-live-") as folder:
        path = Path(folder) / "window.pcapng"
        tshark("-n", "-i", interface, "-a", f"duration:{seconds}", "-a", "filesize:65536",
               "-w", str(path), timeout=seconds + 15)
        return capture_flows(path, live=True)
