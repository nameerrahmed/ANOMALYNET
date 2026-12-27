"""Windows notification, sent through PowerShell so that no extra package is needed."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

# The texts travel as environment variables and are inserted as XML text, never as code.
SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[void][Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent('ToastText02')
$t = $x.GetElementsByTagName('text')
[void]$t.Item(0).AppendChild($x.CreateTextNode($env:AN_TITLE))
[void]$t.Item(1).AppendChild($x.CreateTextNode($env:AN_TEXT))
$id = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($id).Show([Windows.UI.Notifications.ToastNotification]::new($x))
"""


def toast(title: str, text: str):
    if sys.platform != "win32":
        return None
    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    try:
        return subprocess.Popen([str(exe), "-NoProfile", "-NonInteractive", "-Command", SCRIPT],
                                env={**os.environ, "AN_TITLE": "AnomalyNet: " + title, "AN_TEXT": text},
                                creationflags=subprocess.CREATE_NO_WINDOW,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except OSError:
        logging.getLogger("anomalynet.live").exception("notification failed")
        return None
