"""Where live packets come from: a network adapter (through Npcap) or a capture replayed in real time."""
from __future__ import annotations

import ctypes as C
import io
import os
import socket
import sys
import time
from pathlib import Path

import dpkt

BATCH = 4000
WAIT = 0.1  # seconds a read may block


class SourceLost(RuntimeError):
    """The adapter stopped delivering, for example because Wi-Fi was switched off."""


class SourceEnded(Exception):
    """A replay reached its end."""


# --- Npcap ---------------------------------------------------------------------
class _Timeval(C.Structure):
    _fields_ = [("sec", C.c_long), ("usec", C.c_long)]


class _Header(C.Structure):
    _fields_ = [("ts", _Timeval), ("caplen", C.c_uint32), ("len", C.c_uint32)]


class _Addr(C.Structure):
    pass


_Addr._fields_ = [("next", C.POINTER(_Addr)), ("addr", C.c_void_p), ("netmask", C.c_void_p),
                  ("broadaddr", C.c_void_p), ("dstaddr", C.c_void_p)]


class _If(C.Structure):
    pass


_If._fields_ = [("next", C.POINTER(_If)), ("name", C.c_char_p), ("description", C.c_char_p),
                ("addresses", C.POINTER(_Addr)), ("flags", C.c_uint32)]


class _Stat(C.Structure):
    # Npcap may fill more fields than classic libpcap, so leave room.
    _fields_ = [("recv", C.c_uint), ("drop", C.c_uint), ("ifdrop", C.c_uint), ("spare", C.c_uint * 8)]


_lib = None


def _load():
    """The Npcap library, or None when Npcap is not installed. Checked again on every call."""
    global _lib
    if _lib is None:
        if sys.platform == "win32":
            system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
            found = [p for p in (system / "Npcap" / "wpcap.dll", system / "wpcap.dll") if p.exists()]
        else:
            from ctypes.util import find_library
            found = [p for p in [find_library("pcap")] if p]
        for path in found:
            try:
                _lib = _prepare(C.CDLL(str(path)))
                break
            except (OSError, AttributeError):  # damaged install, or WinPcap that is too old
                continue
    return _lib


def _prepare(lib):
    p, s, i = C.c_void_p, C.c_char_p, C.c_int
    for name, result, args in (
        ("pcap_findalldevs", i, [C.POINTER(C.POINTER(_If)), s]),
        ("pcap_freealldevs", None, [C.POINTER(_If)]),
        ("pcap_create", p, [s, s]),
        ("pcap_set_snaplen", i, [p, i]),
        ("pcap_set_promisc", i, [p, i]),
        ("pcap_set_timeout", i, [p, i]),
        ("pcap_set_buffer_size", i, [p, i]),
        ("pcap_activate", i, [p]),
        ("pcap_geterr", s, [p]),
        ("pcap_datalink", i, [p]),
        ("pcap_next_ex", i, [p, C.POINTER(C.POINTER(_Header)), C.POINTER(p)]),
        ("pcap_stats", i, [p, C.POINTER(_Stat)]),
        ("pcap_close", None, [p]),
    ):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
    return lib


def npcap_installed() -> bool:
    return _load() is not None


def _own_address() -> str:
    """This computer's address on the route to the internet. Connecting a UDP socket sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return ""


def adapters() -> list[dict]:
    """Usable adapters, the one that carries the internet connection first."""
    lib = _load()
    if lib is None:
        return []
    first, err = C.POINTER(_If)(), C.create_string_buffer(256)
    if lib.pcap_findalldevs(C.byref(first), err) != 0:
        return []
    out, own, node = [], _own_address(), first
    try:
        while node:
            d = node.contents
            name = (d.name or b"").decode("utf-8", "replace")
            title = (d.description or d.name or b"").decode("utf-8", "replace")
            ips, a = [], d.addresses
            while a:
                raw = a.contents.addr
                if raw and C.cast(raw, C.POINTER(C.c_uint16)).contents.value == socket.AF_INET:
                    ips.append(socket.inet_ntoa(C.string_at(raw + 4, 4)))
                a = a.contents.next
            if name and "WAN Miniport" not in title:
                out.append({"id": "adapter:" + name, "title": title, "address": ", ".join(ips),
                            "main": bool(own) and own in ips, "connected": (d.flags & 0x30) != 0x20})
            node = d.next
    finally:
        lib.pcap_freealldevs(first)
    return sorted(out, key=lambda x: (not x["main"], not x["connected"], not x["address"], x["title"]))


class Adapter:
    """Packets that reach or leave this computer on one adapter."""
    speed = 1.0

    def __init__(self, name: str):
        lib = _load()
        if lib is None:
            raise SourceLost("Npcap is not installed.")
        self.lib = lib
        err = C.create_string_buffer(256)
        self.handle = lib.pcap_create(name.encode(), err)
        if not self.handle:
            raise SourceLost(err.value.decode("utf-8", "replace") or "The adapter could not be opened.")
        lib.pcap_set_snaplen(self.handle, 65535)
        lib.pcap_set_promisc(self.handle, 0)
        lib.pcap_set_timeout(self.handle, int(WAIT * 1000))
        lib.pcap_set_buffer_size(self.handle, 32 << 20)
        if lib.pcap_activate(self.handle) < 0:  # above 0 is only a warning
            reason = self._error()
            self.close()
            raise SourceLost(f"The adapter could not be opened: {reason}")
        self.linktype = lib.pcap_datalink(self.handle)

    def _error(self) -> str:
        return (self.lib.pcap_geterr(self.handle) or b"").decode("utf-8", "replace") or "unknown reason"

    def read(self) -> list[tuple[float, bytes]]:
        head, data = C.POINTER(_Header)(), C.c_void_p()
        out, until = [], time.monotonic() + WAIT
        while len(out) < BATCH:
            got = self.lib.pcap_next_ex(self.handle, C.byref(head), C.byref(data))
            if got == 1:
                h = head.contents
                out.append((h.ts.sec + h.ts.usec / 1e6, C.string_at(data.value, h.caplen)))
                if time.monotonic() > until:
                    break
            elif got == 0:
                break
            else:
                raise SourceLost(f"The adapter stopped: {self._error()}")
        return out

    def dropped(self) -> int:
        st = _Stat()
        return int(st.drop) if self.lib.pcap_stats(self.handle, C.byref(st)) == 0 else 0

    def close(self):
        if self.handle:
            self.lib.pcap_close(self.handle)
            self.handle = None


# --- replay ----------------------------------------------------------------------
class Replay:
    """Plays a capture file with its original timing, moved to the present."""

    def __init__(self, data: bytes, speed: float = 1.0):
        reader = dpkt.pcap.UniversalReader(io.BytesIO(data))
        self.linktype, self.speed = reader.datalink(), speed
        self.packets = sorted(((float(ts), buf) for ts, buf in reader), key=lambda p: p[0])
        self.at = 0
        self.first = self.packets[0][0]
        self.wall, self.began = time.time(), time.monotonic()

    def read(self) -> list[tuple[float, bytes]]:
        if self.at >= len(self.packets):
            raise SourceEnded
        time.sleep(WAIT / 2)
        due = self.first + (time.monotonic() - self.began) * self.speed
        out = []
        while self.at < len(self.packets) and len(out) < BATCH and self.packets[self.at][0] <= due:
            ts, buf = self.packets[self.at]
            out.append((self.wall + ts - self.first, buf))
            self.at += 1
        return out

    @property
    def progress(self) -> float:
        return self.at / len(self.packets)

    def dropped(self) -> int:
        return 0

    def close(self):
        pass
