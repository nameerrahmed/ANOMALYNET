"""AnomalyNet as a desktop app: the same server and page as start.bat, in a window of its own.

Run from source:  .venv\\Scripts\\python desktop.py
Build the app:    build-desktop.bat in the project folder
"""
from __future__ import annotations

import ctypes
import html
import logging
import multiprocessing
import os
import socket
import sys
import threading
import time
from pathlib import Path

from anomalynet.paths import DATA

TITLE = "AnomalyNet - Network Traffic Anomaly Detection"
APP_ID = "AnomalyNet.Desktop"  # gives the window its own taskbar button instead of grouping it with Python
PORT = 8765  # a fixed address lets the page remember its theme; another one is used when it is taken
ICON = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "desktop.ico"

PAGE = """<!doctype html><meta charset="utf-8"><style>
body{margin:0;height:100vh;display:grid;place-items:center;font:16px 'Segoe UI',sans-serif;background:#191919;color:#ddd}
div{max-width:640px;text-align:center}h1{color:#fff;font-size:30px;margin:0 0 10px}p{line-height:1.5}
</style><div><h1>AnomalyNet</h1><p>%s</p></div>"""


def already_running() -> bool:
    """True when another window is open; that one is brought to the front."""
    kernel, user = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("user32")
    kernel.CreateMutexW.restype = ctypes.c_void_p
    already_running.handle = kernel.CreateMutexW(None, False, APP_ID)  # held until the process ends
    if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
        return False
    user.FindWindowW.restype = ctypes.c_void_p
    window = ctypes.c_void_p(user.FindWindowW(None, TITLE))
    if window:
        if user.IsIconic(window):
            user.ShowWindow(window, 9)  # SW_RESTORE
        user.SetForegroundWindow(window)
    return True


def open_socket() -> socket.socket:
    for port in (PORT, 0):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            s.bind(("127.0.0.1", port))  # this computer only
            return s
        except OSError:
            s.close()
    raise OSError("No free local port was found.")


class Backend:
    """The server, on a thread of its own so that the window opens at once."""

    def __init__(self):
        self.server = self.thread = None
        self.closed = False

    def start(self, window):
        try:
            import uvicorn
            from anomalynet.api import app  # slow: loads PyTorch and scikit-learn
            if self.closed:
                return
            sock = open_socket()
            self.server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_config=None))
            self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [sock]}, daemon=True)
            self.thread.start()
            while not self.server.started:
                if not self.thread.is_alive():
                    raise RuntimeError("The server stopped while starting.")
                time.sleep(0.05)
            if not self.closed:
                window.load_url(f"http://127.0.0.1:{sock.getsockname()[1]}/")
        except Exception as e:
            logging.exception("start failed")
            if not self.closed:
                window.load_html(PAGE % html.escape(f"AnomalyNet could not start: {e} Details: {DATA / 'desktop.log'}"))

    def stop(self):
        self.closed = True
        if self.server:
            self.server.should_exit = True
            self.thread.join(10)


def main():
    if already_running():
        return
    DATA.mkdir(parents=True, exist_ok=True)
    log = (DATA / "desktop.log").open("w", encoding="utf-8", buffering=1)
    # An app without a console has no output streams, and some libraries expect them.
    sys.stdout, sys.stderr = sys.stdout or log, sys.stderr or log
    logging.basicConfig(stream=log, level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)

    import webview
    webview.settings["ALLOW_DOWNLOADS"] = True  # "Export CSV" and "Download PCAP"
    backend = Backend()
    window = webview.create_window(TITLE, html=PAGE % "Starting&hellip;", width=1360, height=860, min_size=(900, 600),
                                   background_color="#191919", text_select=True, zoomable=True)
    webview.start(backend.start, (window,), private_mode=False, storage_path=str(DATA.parent / "webview") if
                  getattr(sys, "frozen", False) else str(DATA / "webview"), icon=str(ICON))
    backend.stop()
    logging.shutdown()
    os._exit(0)  # training may still be running on a worker thread; nothing is left to save


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
