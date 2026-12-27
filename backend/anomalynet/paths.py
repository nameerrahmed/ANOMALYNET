"""Where AnomalyNet finds the built page and keeps its data."""
from __future__ import annotations

import os
import sys
from pathlib import Path

if getattr(sys, "frozen", False):  # the packaged desktop app: its own folder may be read-only
    DIST = Path(sys._MEIPASS) / "frontend" / "dist"
    DATA = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "AnomalyNet" / "data"
else:
    DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    DATA = Path(__file__).resolve().parents[1] / "data"
