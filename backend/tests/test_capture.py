import io
import socket

import dpkt
import numpy as np
import pytest

from anomalynet.pcap_reader import ACK, SYN, CaptureError, read_capture
from anomalynet.features import WINDOW, window_bounds, window_features, window_labels

A, B = "10.0.0.1", "10.0.0.2"


def seg(src, dst, seq, ack, flags, data=b"", sp=1000, dp=80, win=500):
    t = dpkt.tcp.TCP(sport=sp, dport=dp, seq=seq, ack=ack, flags=flags, win=win, data=data)
    ip = dpkt.ip.IP(src=socket.inet_aton(src), dst=socket.inet_aton(dst), p=6, data=t)
    ip.len = len(ip)
    return bytes(dpkt.ethernet.Ethernet(src=b"\1" * 6, dst=b"\2" * 6, type=0x800, data=ip))


def pcap(frames, step=0.01, snap=None):
    buf = io.BytesIO()
    w = dpkt.pcap.Writer(buf)
    for i, f in enumerate(frames):
        w.writepkt(f[:snap], ts=100 + i * step)
    return buf.getvalue()


def col(frames, name, **kw):
    return read_capture(pcap(frames, **kw), "t").cols[name].astype(int).tolist()


def test_retransmission_is_the_second_copy_only():
    f = [seg(A, B, 100, 1, ACK, b"x" * 50), seg(A, B, 150, 1, ACK, b"y" * 50),
         seg(A, B, 100, 1, ACK, b"x" * 50)]
    assert col(f, "retrans") == [0, 0, 1]
    assert col(f, "ooo") == [0, 0, 0]


def test_retransmission_survives_short_snaplen():
    f = [seg(A, B, 100, 1, ACK, b"x" * 500), seg(A, B, 100, 1, ACK, b"x" * 500)]
    assert col(f, "retrans", snap=54) == [0, 1]
    assert col(f, "payload", snap=54) == [500, 500]


def test_same_sequence_in_other_flow_is_not_a_retransmission():
    f = [seg(A, B, 100, 1, ACK, b"x" * 50), seg(A, B, 100, 1, ACK, b"x" * 50, sp=1001)]
    assert col(f, "retrans") == [0, 0]


def test_syn_retry_counts_and_port_reuse_does_not():
    f = [seg(A, B, 5, 0, SYN), seg(A, B, 5, 0, SYN), seg(A, B, 9999, 0, SYN)]
    assert col(f, "retrans") == [0, 1, 0]


def test_out_of_order():
    f = [seg(A, B, 100, 1, ACK, b"x" * 10), seg(A, B, 120, 1, ACK, b"z" * 10),
         seg(A, B, 110, 1, ACK, b"y" * 10)]
    assert col(f, "ooo") == [0, 0, 1]


def test_duplicate_ack_needs_outstanding_data():
    f = [seg(B, A, 1, 100, ACK, sp=80, dp=1000), seg(B, A, 1, 100, ACK, sp=80, dp=1000),
         seg(A, B, 100, 1, ACK, b"x" * 50), seg(B, A, 1, 100, ACK, sp=80, dp=1000)]
    assert col(f, "dupack") == [0, 0, 0, 1]


def test_sequence_wraparound():
    top = 2**32 - 10
    f = [seg(A, B, top, 1, ACK, b"x" * 20), seg(A, B, 10, 1, ACK, b"y" * 20), seg(A, B, top, 1, ACK, b"x" * 20)]
    assert col(f, "ooo") == [0, 0, 0]
    assert col(f, "retrans") == [0, 0, 1]


@pytest.mark.parametrize("junk", [b"", b"hello world, not a capture"])
def test_rejects_non_captures(junk):
    with pytest.raises(CaptureError):
        read_capture(junk, "x")


def test_cut_off_file_keeps_the_readable_part():
    data = pcap([seg(A, B, 100 + i, 1, ACK, b"x") for i in range(20)])
    cap = read_capture(data[:-10], "x")
    assert len(cap) in (19, 20)  # the partial last packet may still have usable headers


def test_window_retransmission_rate_and_modes():
    f = [seg(A, B, 100 + 10 * (i // 2), 1, ACK, b"x" * 10) for i in range(40)]
    cap = read_capture(pcap(f), "x")
    j = [w.key for w in WINDOW].index("retrans_rate")
    for mode, size, n in (("count", 20, 2), ("time", 0.2, 2)):
        b = window_bounds(cap, mode, size)
        assert len(b) == n
        assert np.allclose(window_features(cap, b, mode, size)[:, j], 0.5)


def test_window_labels_ignore_one_or_two_strays():
    f = [seg(A, B, 100 + i, 1, ACK, b"x") for i in range(30)]
    lab = ["normal"] * 9 + ["port_scan"] + ["port_scan"] * 5 + ["normal"] * 15
    cap = read_capture(pcap(f), "x", lab)
    assert window_labels(cap, window_bounds(cap, "count", 10)).tolist() == ["", "port_scan", "normal"]
