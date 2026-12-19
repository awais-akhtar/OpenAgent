# Windows desktop installer

The `install.ps1` script installs OpenAgent for the current Windows user. It builds the React interface from `frontend/`, installs the Python package in a private virtual environment, and creates Start Menu and Desktop shortcuts for `openagent-desktop`. The application opens in a Chromium app-mode window, using Microsoft Edge by default.

## Requirements

- Python 3.11 or newer.
- Node.js with npm. The installer runs `npm ci` and `npm run build` in a temporary copy of `frontend/` and stops if the build fails; it does not fall back to an older UI.
- Microsoft Edge, or another Chromium browser that supports app mode, for the window.
- Python built with `tkinter`, only for the `--legacy-tk` fallback shell.

## Install

Run from the repository root in PowerShell:

```powershell
.\installers\windows\install.ps1
```

Parameters:

| Parameter | Effect |
| --- | --- |
| `-SourcePath` | Repository to install from (default: detected from the script location) |
| `-InstallDir` | Install location (default `%LOCALAPPDATA%\OpenAgent`) |
| `-NoDesktopShortcut` | Skip the Desktop shortcut |
| `-CreateShortcutsForCustomInstall` | Create shortcuts for a custom `-InstallDir`; without it a custom install leaves the user's shortcuts unchanged |
| `-UpgradePip` | Force `pip` to its latest available version; the default install ensures `pip>=26.2,<27` |
| `-SkipVoiceExtras` | Install the `media` and `rag` extras instead of `full`, which includes the Vosk runtime |

Layout under the install directory: `.venv` (private environment), `ui` (built front end), `data` (default data directory), `OpenAgent.cmd` (launcher) and `install-manifest.json`. The update keeps the previous UI in `ui.previous` and validates the new one before switching.

**Vector storage.** SQLite is the source of truth and FAISS is the default optional local accelerator. ChromaDB is excluded from standard installs because current upstream releases have unresolved critical and high severity security advisories. In a source checkout, install `python -m pip install -e ".[rag-chroma]"` only when you explicitly choose that trade-off; the adapter uses an in-process persistent client. The standard `rag` and `full` extras, including `-SkipVoiceExtras`, do not install ChromaDB.

**Voice.** Batch transcription requires a configured whisper.cpp executable and an NVMe-admitted model file. Vosk partial streaming requires an NVMe-backed model directory; the model is loaded only while a stream is active and released when the last stream closes. Resident faster-whisper, open-source Whisper, custom-command and Windows Speech routes are disabled.

## Launch

Use a shortcut or run `%LOCALAPPDATA%\OpenAgent\OpenAgent.cmd`. The launcher owns one runtime at `127.0.0.1:8765` under a user-level instance lock. Starting it again focuses the existing window. Closing the window stops the runtime. Source and installed launches share `%LOCALAPPDATA%\OpenAgent\data` and the same lock unless the data or runtime directory is overridden.

## Uninstall

```powershell
.\installers\windows\uninstall.ps1              # removes shortcuts and the private environment, keeps data
.\installers\windows\uninstall.ps1 -RemoveData  # also removes the data directory
```

## Network behaviour

The desktop app reads and writes the configured data directory and serves its UI on localhost. It starts no telemetry and calls no external provider unless a configured action is explicitly approved.

## Other scripts

`setup-accelerator.ps1` installs an isolated OpenVINO runtime for local CPU model work; `convert-openvino-model.ps1` converts a local Transformers checkpoint to an INT4 OpenVINO GenAI model (run `setup-accelerator.ps1 -WithConversionTools` first).
