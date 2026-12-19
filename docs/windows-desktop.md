# Windows Desktop App

The Windows desktop entry point runs the local server on `127.0.0.1:8765` and opens the web workbench in an Edge (or other Chromium) app-mode window. It is the supported way to run OpenAgent. This page covers installation, launching, the single-instance lock and removal. The installer's own notes are in `installers/windows/README.md`.

## Runtime behaviour

One server owns port 8765. A user-level lock stops a source launch and an installed launch from starting competing servers; opening the shortcut again focuses the existing window. Closing the window stops the HTTP server and its accelerator worker. The port is fixed; routine launches do not pick another one.

## What the installer creates

`installers/windows/install.ps1` installs the package into a private virtual environment and creates shortcuts:

- `%LOCALAPPDATA%\OpenAgent\.venv`, the private environment (requires Python 3.11 or newer on the machine).
- `%LOCALAPPDATA%\OpenAgent\data`, the data directory, shared with source launches.
- Start Menu and Desktop shortcuts that run `OpenAgent.cmd`, which starts `openagent-desktop`.
- The console commands `openagent-desktop` and `openagent-workbench` inside that environment.

The code starts no telemetry.

```powershell
.\installers\windows\install.ps1                                   # from the repository root
.\installers\windows\install.ps1 -SourcePath "C:\src\OpenAgent"    # another source tree
.\installers\windows\install.ps1 -NoDesktopShortcut
.\installers\windows\install.ps1 -SkipVoiceExtras                  # no Vosk
.\installers\windows\install.ps1 -UpgradePip                       # force the latest pip; default uses pip>=26.2,<27
.\installers\windows\install.ps1 -InstallDir D:\OpenAgent -CreateShortcutsForCustomInstall
```

Installing to a custom `-InstallDir` leaves the normal shortcuts untouched unless `-CreateShortcutsForCustomInstall` is passed. By default the installer includes the optional Vosk runtime for partial streaming transcription. Batch transcription needs a separately configured whisper.cpp executable and a model file on NVMe. Rerun the installer to pick up source changes or new dependencies: the installed launcher always uses its own private environment, never a checkout's `.venv`.

## Launching

```powershell
& "$env:LOCALAPPDATA\OpenAgent\OpenAgent.cmd"        # installed
python -m openagent.desktop                           # development
.\.venv\Scripts\python.exe -m openagent.workbench     # source checkout, no desktop shell
openagent-desktop --legacy-tk                         # Tk fallback; needs Python built with tkinter
```

Checks that start no window:

```powershell
openagent-desktop --status-json
openagent-workbench --status-json          # data directory, runtime directory, asset fingerprint, port
openagent-desktop --feature-manifest-json
openagent-desktop --feature-smoke-json --project core
openagent-desktop --hard-audit-json --project hard-audit
openagent-hard-check --pretty --project hard-audit
```

`python -m openagent`, `openagent-workbench` and the installed shortcut are alternative launchers for one runtime, not separate products. The lock keeps one desktop workbench active.

## Privacy boundary

The server serves the UI from loopback and keeps state in the configured data directory. Configured external model providers and explicitly enabled tools can make network requests when they are used. Desktop launch and user actions write local records or audit events.

## Stale pages and ports

Every launch puts a content fingerprint in the app URL. The service worker caches only versioned static files, and HTML is always fetched from the live server, so a stopped server cannot show a cached page that looks live. Addresses such as `8777`, `8789` or `8897` come from older builds and are not served; close those tabs, and clear that origin's site data if the browser kept an old service worker. A source-backed installation reads Python and web assets from the checkout recorded at install time; one without that checkout uses its bundled files.

## Limits

The terminal adapter and a capability-aware planning view are the parts of the unified tool runtime exposed in the Developer screen. MCP servers can be called only through their registered tool, schema, transport, output limit and approval rules. Long-lived SSE sessions, vendor authentication flows and accelerator backends other than CPU are not available in the desktop app. The Intel GPU and NPU on the development machine were visible to OpenVINO but unused ([production-readiness.md](production-readiness.md)).

## Uninstall

```powershell
.\installers\windows\uninstall.ps1               # removes shortcuts and the private environment; keeps data
.\installers\windows\uninstall.ps1 -RemoveData   # also removes the data directory
```
