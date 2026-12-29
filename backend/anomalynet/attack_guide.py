"""The "Learn the ML" page: what every attack does, and which features it really moves.

ABOUT          what each attack does and how it shows, in plain words
attack_guide() measures which features leave their usual range, in the training captures
"""
from __future__ import annotations

import numpy as np

from .features import WINDOW
from .ml_models.shared.scoring import Scaler
from .workbench import ATTACKS, SOURCES, Workbench

SIZE = 2.0  # seconds, the default window

# attack: (what it does, how it shows in the features)
ABOUT: dict[str, tuple[str, str]] = {
    "syn_flood": (
        "Sends many connection requests (SYN) and never finishes the handshake. The server keeps space for each half-open connection until real users can no longer connect.",
        "New connections to one target jump, and most SYNs stay unanswered. With faked senders, the number of distinct sources rises too."),
    "port_scan": (
        "One computer tries many ports on one target to find out which services are open. It is often the first step before an attack.",
        "One source touches many different ports. Closed ports answer with RST, so resets rise. NULL and XMAS scans also use illegal flag combinations."),
    "udp_flood": (
        "Sends large numbers of UDP packets to random ports of one target, to use up its bandwidth and processing power.",
        "One host hits hundreds of UDP ports on one target, which normal traffic never does."),
    "icmp_flood": (
        "Sends pings far faster than any normal test, so the target is busy answering them.",
        "The ping rate of a single host is the clear sign. The overall packet rate rises only a little."),
    "retransmission_storm": (
        "A network fault, not an attack: packets get lost again and again, so the sender keeps repeating them and connections become slow.",
        "Repeated packets and duplicate ACKs rise. The worst single connection shows it best, because healthy connections would hide it in an average."),
    "ssh_brute_force": (
        "Tries many passwords on an SSH server by opening one short login connection after another.",
        "Many new connections from one source to the same service. Each one looks normal by itself, so only the count gives it away."),
    "dns_tunnel": (
        "Hides data inside DNS queries, which most firewalls let through. The secret data is written into the name that is looked up.",
        "The names become very long, and there are many more DNS queries than usual."),
    "arp_spoof": (
        "A computer claims to own the gateway's IP address, so that other devices send their traffic to it first.",
        "One IP address is suddenly claimed by a second MAC address, and ARP replies arrive that nobody needed."),
    "host_sweep": (
        "One computer tries many addresses in the network to find out which devices exist.",
        "The number of targets tried by one host jumps. It works the same for sweeps with ARP, ping or TCP."),
    "http_flood": (
        "One client sends web requests as fast as it can, to overload a web server. Every request is valid.",
        "The connections are complete and normal, so only their number from one source to one service stands out."),
    "slowloris": (
        "Opens many connections to a web server and keeps them alive with tiny pieces of a request that never ends, until no connection is left for others.",
        "Many connections stay open in parallel and carry only tiny packets. There is little traffic, so volume features barely help."),
    "fragment_flood": (
        "Sends IP fragments that never form a complete packet. The target keeps them in memory while it waits for the rest.",
        "Fragments are rare in normal traffic, so their share of all packets rises sharply."),
    "dns_amplification": (
        "The attacker sends small DNS questions with the victim's address as sender. DNS servers then send their much larger answers to the victim.",
        "The victim receives DNS answers it never asked for, and the average packet gets larger."),
    "land_attack": (
        "Sends a packet whose source and target address are the same, so an old or faulty system answers itself.",
        "Source and target never match in normal traffic, so even a few of these packets are a certain sign."),
    "rst_injection": (
        "Sends forged reset packets that pretend to come from the server, to break other people's connections.",
        "Resets arrive for connections that were never seen, and the share of resets among TCP packets rises."),
    "data_exfiltration": (
        "A computer inside the network uploads a large amount of data to an outside server, for example stolen files.",
        "The upload rate from one host to one service rises far above normal. The content itself is encrypted and is not needed."),
    "broadcast_storm": (
        "A network fault: a loop or a broken device floods the network with packets addressed to everyone, and every device has to read them.",
        "The number of broadcast packets per second jumps from almost none."),
    "zero_window": (
        "A receiver's buffer is full, so it tells the sender to stop. The connection stands still. It can be a slow program or an attack that holds connections open.",
        "Packets that announce a window of 0 are very rare in normal traffic, so their rate stands out."),
    "cic_ftp_patator": (
        "Tries many passwords on an FTP server with the tool Patator.",
        "Repeated short logins to one service. Other traffic in the same windows can be louder than the logins."),
    "cic_ssh_patator": (
        "Tries many passwords on an SSH server with the tool Patator.",
        "Repeated short logins to port 22, as in the generated SSH brute force."),
    "cic_slowloris": (
        "The real Slowloris tool: many web connections kept open with unfinished requests.",
        "More connections from one source to one service, and unanswered or repeated packets once the server is full."),
    "cic_slowhttptest": (
        "Holds a web server's connections open by sending or reading data very slowly.",
        "The connections stay within what this busy network reaches anyway, so the features barely show it."),
    "cic_hulk": (
        "Floods a web server with requests that all look slightly different, so that a cache cannot answer them.",
        "Connections from one source to one service rise enormously."),
    "cic_goldeneye": (
        "Floods a web server with requests and keeps the connections open to use them up.",
        "More connections to one service and much more data."),
    "cic_heartbleed": (
        "Uses a bug in old OpenSSL versions to read pieces of a server's memory, which can hold passwords and keys.",
        "The attack is in the content of the messages. The features only see somewhat more data, so it is hard to detect here."),
    "cic_web_brute_force": (
        "Tries many passwords in the login form of a website.",
        "It looks like a person using a website quickly, so the features change very little."),
    "cic_web_xss": (
        "Puts harmful script code into a web page, which then runs in the browser of other visitors.",
        "The attack is in the text of the request, which the features do not read. They cannot show it directly."),
    "cic_infiltration": (
        "A computer that was already taken over looks for other devices and open services inside the network.",
        "It resembles a sweep or scan, but at a pace that is hard to tell from normal traffic."),
    "cic_botnet": (
        "Infected computers contact a control server and wait for commands.",
        "Short, regular contacts that resemble normal web traffic, so the features change very little."),
    "cic_port_scan": (
        "A real port scan: one computer looks for open ports on one target.",
        "The number of ports tried by one host rises. Slow parts of the scan show only a few ports per window."),
    "cic_ddos": (
        "Several computers flood one web server at the same time with the tool LOIT.",
        "Connections to one target and small requests rise together."),
}


def attack_guide(bench: Workbench) -> dict:
    """Every attack with the features that its typical window moves out of their usual range, the strongest first."""
    attacks = []
    for source in ["generated", "cic"] if bench.has_cic() else ["generated"]:
        def rows(cid):
            return bench.features(cid, "window", "time", SIZE)

        normal = np.vstack([rows(c)[0] for c in SOURCES[source]["normal"]])
        mixed = SOURCES[source]["mixed"]
        X = np.vstack([rows(c)[0] for c in mixed])
        kinds = np.concatenate([bench.labels(c, "window", rows(c)[1]).astype(str) for c in mixed])
        scaler = Scaler(WINDOW).fit(normal)
        usual, low, high = np.quantile(normal, [0.5, 0.05, 0.95], axis=0)
        for kind in [k for k in ATTACKS if k.startswith("cic_") == (source == "cic")]:
            mine = X[kinds == kind]
            does, shows = ABOUT[kind]
            attack = {"key": kind, "label": ATTACKS[kind], "source": source, "windows": len(mine),
                      "does": does, "shows": shows, "changes": []}
            attacks.append(attack)
            if not len(mine):  # the training part of the dataset has no clear window of it
                continue
            # 0 = as usual, about 2.6 = as rare as the most extreme 0.5 % of normal traffic
            shift = np.median(scaler.transform(mine), axis=0)
            during = np.median(mine, axis=0)
            attack["changes"] = [
                {"key": WINDOW[j].key, "usual": float(usual[j]), "low": float(low[j]), "high": float(high[j]),
                 "during": float(during[j]), "shift": float(shift[j])}
                for j in np.argsort(-np.abs(shift), kind="stable")
                if abs(shift[j]) >= 1 and not low[j] <= during[j] <= high[j]]  # only what left its usual range
    return {
        "size": SIZE,
        "features": [{"key": f.key, "label": f.label, "group": f.group, "about": f.about, "unit": f.unit} for f in WINDOW],
        "attacks": attacks,
    }
