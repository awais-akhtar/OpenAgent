"""Local application package file generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_app_package_files(package_path: Path, manifest: dict[str, Any]) -> None:
    app_type = str(manifest.get("app_type", "desktop"))
    run_command = (
        "openagent-desktop"
        if app_type == "desktop"
        else "python -m openagent --port 8765"
    )
    (package_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    (package_path / "README.md").write_text(
        "\n".join(
            [
                "# OpenAgent App Package",
                "",
                f"Type: {manifest['app_type']}",
                f"Platform: {manifest['platform']}",
                "",
                "Run locally:",
                "",
                "```bash",
                run_command,
                "```",
                "",
                "Desktop packages launch the native OpenAgent shell. Web and PWA packages point at the self-hosted OpenAgent runtime.",
                "",
                "Privacy: this package does not add telemetry. Data remains in the configured local OpenAgent data directory.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (package_path / "openagent-desktop.ps1").write_text(
        '$ErrorActionPreference = "Stop"\nopenagent-desktop @args\n',
        encoding="utf-8",
    )
    (package_path / "OpenAgent.cmd").write_text(
        "@echo off\nopenagent-desktop %*\n",
        encoding="utf-8",
    )
    (package_path / "openagent-desktop.sh").write_text(
        '#!/usr/bin/env sh\nopenagent-desktop "$@"\n',
        encoding="utf-8",
    )
    (package_path / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>OpenAgent</title><script>location.href="http://127.0.0.1:8765"</script>',
        encoding="utf-8",
    )
    (package_path / "manifest.webmanifest").write_text(
        json.dumps(
            {
                "name": manifest.get("name", "OpenAgent"),
                "short_name": "OpenAgent",
                "start_url": "http://127.0.0.1:8765",
                "display": "standalone",
                "background_color": "#101418",
                "theme_color": "#101418",
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (package_path / "service-worker.js").write_text(
        "self.addEventListener('install', event => self.skipWaiting());\n"
        "self.addEventListener('fetch', event => event.respondWith(fetch(event.request)));\n",
        encoding="utf-8",
    )
