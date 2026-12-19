"""Offline desktop notifications through the operating system's own toast service.

Nothing leaves the machine: on Windows the toast is raised by the built-in
Windows Runtime notification API through PowerShell, which ships with Windows.
Text reaches the script only through environment variables and is inserted as
XML text nodes, so reminder titles can never alter the script or the toast
markup. Other platforms report the channel as unavailable instead of faking it.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Any
from openagent.infrastructure.process_control import NO_WINDOW

_TIMEOUT_SECONDS = 15
_MAX_TEXT = 300
# Toasts must name a registered application. PowerShell is registered on every
# Windows installation, so the toast is attributed to it and labelled OpenAgent.
_APP_ID = (
    r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
)
_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml("<toast><visual><binding template='ToastGeneric'><text/><text/><text placement='attribution'/></binding></visual></toast>")
$texts = $xml.GetElementsByTagName('text')
$texts.Item(0).AppendChild($xml.CreateTextNode($env:OPENAGENT_TOAST_TITLE)) | Out-Null
$texts.Item(1).AppendChild($xml.CreateTextNode($env:OPENAGENT_TOAST_BODY)) | Out-Null
$texts.Item(2).AppendChild($xml.CreateTextNode('OpenAgent')) | Out-Null
$toast = New-Object Windows.UI.Notifications.ToastNotification $xml
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($env:OPENAGENT_TOAST_APP).Show($toast)
"""


def _clip(text: str) -> str:
    # NUL cannot enter an environment variable; other controls and lone surrogates are not valid XML.
    clean = "".join(c for c in " ".join(str(text).split()) if c.isprintable())
    return clean if len(clean) <= _MAX_TEXT else clean[: _MAX_TEXT - 1] + "…"


class DesktopNotifier:
    """Shows one local desktop notification and reports exactly what happened."""

    def __init__(self, *, powershell: Path | None = None) -> None:
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        self.powershell = (
            powershell
            or Path(system_root)
            / "System32"
            / "WindowsPowerShell"
            / "v1.0"
            / "powershell.exe"
        )

    def available(self) -> bool:
        return os.name == "nt" and self.powershell.is_file()

    def show(self, title: str, body: str = "") -> dict[str, Any]:
        if not self.available():
            return {
                "shown": False,
                "reason": "Desktop notifications are available on Windows only.",
            }
        environment = {
            **os.environ,
            "OPENAGENT_TOAST_TITLE": _clip(title) or "OpenAgent",
            "OPENAGENT_TOAST_BODY": _clip(body),
            "OPENAGENT_TOAST_APP": _APP_ID,
        }
        try:
            completed = subprocess.run(
                [
                    str(self.powershell),
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    _SCRIPT,
                ],
                env=environment,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=_TIMEOUT_SECONDS,
                creationflags=NO_WINDOW,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {
                "shown": False,
                "reason": f"Desktop notification could not start: {exc}",
            }
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip().splitlines()
            return {
                "shown": False,
                "reason": detail[0][:200] if detail else f"exit {completed.returncode}",
            }
        return {"shown": True, "reason": ""}
