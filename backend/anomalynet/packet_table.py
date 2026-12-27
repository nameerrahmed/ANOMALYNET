"""The packet list under an alert: readable names and notes for every packet."""
from __future__ import annotations

from .pcap_reader import ACK, FIN, PSH, RST, SYN, URG, Capture

PROTOCOLS = {6: "TCP", 17: "UDP", 1: "ICMP", -1: "ARP"}
FLAGS = {SYN: "SYN", FIN: "FIN", RST: "RST", PSH: "PSH", ACK: "ACK", URG: "URG"}
NOTES = {  # column of the capture: text shown when it is 1
    "retrans": "Retransmission",
    "dupack": "Duplicate ACK",
    "ooo": "Out of order",
    "arp_conflict": "ARP conflict",
    "frag": "Fragment",
    "land": "Same source and target",
    "unasked": "Unrequested reply",
}
XMAS = FIN | PSH | URG


def packet_table(cap: Capture, first: int, last: int, focus_from: int, focus_to: int) -> list[dict]:
    """Packets first to last (not included). Those in the focus range belong to the alert itself."""
    c, start = cap.cols, cap.cols["ts"][0]
    table = []
    for i in range(first, last):
        proto, flags = int(c["proto"][i]), int(c["flags"][i])
        notes = [text for column, text in NOTES.items() if c[column][i]]
        if proto == 6 and flags == 0:
            notes.append("NULL flags")
        elif flags & XMAS == XMAS:
            notes.append("XMAS flags")
        table.append({
            "frame": int(cap.frame[i]), "t": float(c["ts"][i] - start),
            "src": str(cap.src[i]), "dst": str(cap.dst[i]), "sport": int(c["sport"][i]), "dport": int(c["dport"][i]),
            "proto": PROTOCOLS.get(proto, str(proto)), "length": int(c["length"][i]),
            "flags": " ".join(name for bit, name in FLAGS.items() if flags & bit), "notes": notes,
            "focus": focus_from <= i < focus_to,
        })
    return table
