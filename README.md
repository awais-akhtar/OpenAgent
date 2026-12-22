# OpenAgent

OpenAgent is an AI workspace for one person on one machine. A Python service keeps workspace data in SQLite, sends requests to language models, and runs agents, workflows and tools. A React app is the interface. Nothing leaves the machine unless you configure an external provider and approve a specific request to it.

We only support the single-user case: a desktop install or a source checkout, with the service bound to loopback. Multi-user and internet-facing setups are not supported (see [Scope and limits](#scope-and-limits)).

## Interface

| Home | Chat |
| --- | --- |
| ![OpenAgent home workspace](docs/assets/interface/home.png) | ![OpenAgent chat workspace](docs/assets/interface/chat.png) |

| CodeQ | Settings |
| --- | --- |
| ![CodeQ project workspace](docs/assets/interface/codeq.png) | ![OpenAgent appearance settings](docs/assets/interface/settings.png) |

These screenshots were taken before any project or model was connected.

## Component responsibilities

| Component | Location | Role |
| --- | --- | --- |
| Local core | `openagent/` (Python 3.11+) | HTTP API on `127.0.0.1:8765`, SQLite store, context engine, agents, workflows, knowledge and retrieval, model gateway |
| User interface | `frontend/` (React 19, TypeScript, Vite) | Workspace UI; the core serves its built `dist/` directory |
| Desktop shell | `openagent-desktop` command | Starts the core and opens the UI in an Edge app-mode window; `--legacy-tk` selects an older Tk shell |
| CodeQ | `openagent/codebase/` | Software-engineering workspace: protected working copy, task graph, tools, review and write-back to the selected folder |
| Inference engine | `openagent/adaptive_engine/` | Local CPU inference, planning and model-family adapters |
| Model servers | external, optional | Ollama, llama.cpp or an OpenAI-compatible endpoint |

The desktop app stores its data in `%LOCALAPPDATA%\OpenAgent\data`. Set `OPENAGENT_HOME` or pass `--data-dir` to use a different folder. More detail is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Install and run

### Windows desktop

Requirements: Windows, Python 3.11 or newer, Node.js with npm (the installer builds the UI with `npm ci` and `npm run build`), and Microsoft Edge or another Chromium browser for the app window.

```powershell
.\installers\windows\install.ps1
```

The installer builds the UI, installs the package into a private virtual environment under `%LOCALAPPDATA%\OpenAgent`, and creates Start Menu and Desktop shortcuts. By default it installs the `full` extras, which include the Vosk voice runtime. With `-SkipVoiceExtras` it installs only the `media` and `rag` extras. Neither install includes ChromaDB, because current releases have unresolved security advisories. SQLite stays the store of record, and FAISS is still there for local vector acceleration. If you want ChromaDB anyway, ask for it with the `rag-chroma` extra. The other installer parameters are `-InstallDir`, `-NoDesktopShortcut`, `-CreateShortcutsForCustomInstall`, `-UpgradePip` and `-SourcePath`; see [installers/windows/README.md](installers/windows/README.md).

Start it from a shortcut or from `%LOCALAPPDATA%\OpenAgent\OpenAgent.cmd`. The launcher runs a single instance at `127.0.0.1:8765` (guarded by a per-user lock) and shuts it down when the window closes. To check an installation without opening the GUI:

```powershell
openagent-desktop --status-json
openagent-desktop --feature-manifest-json
openagent-desktop --feature-smoke-json --project core
openagent-hard-check --pretty
```

### Run a repository checkout on Windows

Clone or download the repository, open PowerShell in its root, and point the installer at the checkout:

```powershell
.\installers\windows\install.ps1 -SourcePath (Get-Location).Path
```

This builds the interface and sets up a private desktop runtime. Start OpenAgent from the shortcut or `%LOCALAPPDATA%\OpenAgent\OpenAgent.cmd`. The local service listens on `127.0.0.1:8765`, and you do not need to install the package separately. For work on the interface itself, see [frontend/README.md](frontend/README.md).

### Console commands

`pyproject.toml` defines these commands: `openagent`, `openagent-desktop`, `openagent-workbench`, `openagent-hard-check`, `openagent-worker`, `openagent-backup`, `openagent-production-proof`, `openagent-codeq`, `openagent-codeq-grammars`, plus the engine commands `openagent-olmoe`, `openagent-native-olmoe`, `openagent-olmoe-serve`, `openagent-hf-moe`, `openagent-publisher-v41`, `openagent-publisher-k3` and `openagent-checkpoint-recovery`.

## Model providers

The gateway tries local model servers first. If none responds, it falls back to a built-in offline `local` provider. That provider is deterministic and is not a language model. Providers are set through environment variables:

| Provider | Variables | Default URL |
| --- | --- | --- |
| Ollama | `OPENAGENT_OLLAMA_URL`, `OPENAGENT_OLLAMA_MODEL` | `http://127.0.0.1:11434` |
| llama.cpp server | `OPENAGENT_LLAMACPP_URL`, `OPENAGENT_LLAMACPP_MODEL` | `http://127.0.0.1:8080` |
| OpenAI-compatible | `OPENAGENT_OPENAI_BASE_URL`, `OPENAGENT_OPENAI_API_KEY`, `OPENAGENT_OPENAI_MODEL` | none |

An external provider is only used when the caller approves it for that request. How requests are routed, and the privacy decisions behind that, are in [docs/model-gateway.md](docs/model-gateway.md). Running models on the CPU through OpenVINO GenAI is optional (`installers\windows\setup-accelerator.ps1`). Model weights are not part of this repository.

## API

The API speaks JSON over HTTP on the same origin as the UI. A few example calls:

```bash
curl http://127.0.0.1:8765/api/health
curl http://127.0.0.1:8765/api/models
curl -X POST http://127.0.0.1:8765/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Plan a local-first model gateway","provider":"local"}'
curl -X POST http://127.0.0.1:8765/api/agents/run \
  -H "Content-Type: application/json" \
  -d '{"agent":"executive","goal":"Plan the next milestone"}'
```

Other read routes: `/api/context`, `/api/capabilities`, `/api/model-policy`, `/api/semantic/status`, `/api/media/status`, `/api/voice/status` and `/api/production/status`. Some write routes: `POST /api/events`, `/api/workflows` and `/api/semantic/memories`. The route modules live in `openagent/routes/`.

## System architecture

```mermaid
flowchart LR
    UI[React workspace] --> API[Local HTTP API]
    API --> Context[Context and memory]
    API --> Agents[Agents and workflows]
    API --> Knowledge[Knowledge and retrieval]
    API --> CodeQ[CodeQ workspace]
    API --> Gateway[Model gateway]
    Context --> Store[(SQLite store)]
    Agents --> Store
    Knowledge --> Store
    CodeQ --> Workspace[Protected project copy]
    Gateway --> Local[Local model servers]
    Gateway --> Fallback[Offline fallback]
    Gateway --> External[Approved external providers]
    API --> Controls[Audit, permissions, and egress policy]
```

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes each box. For the source layout and where new code goes, see [docs/repository-structure.md](docs/repository-structure.md) and [docs/CONTRIBUTING-STRUCTURE.md](docs/CONTRIBUTING-STRUCTURE.md).

## Scope and limits

- It is built for one user on one machine over loopback. Measured capacity, drills and open blockers are in [docs/production-readiness.md](docs/production-readiness.md).
- Shared multi-user deployment has not been shown to work, and exposing the service to the internet is not supported. The Docker and Kubernetes files are kept as legacy references ([docs/deployment.md](docs/deployment.md)).
- Only Windows has an installer. The source runs elsewhere, but we have not packaged or measured it there.
- Some areas only keep records or plans and have no live external service behind them (connectors, some provider integrations). [docs/feature-status.md](docs/feature-status.md) lists what exists in each area.
- The test suite and the local verification scripts are not in the published tree.
- Support for large model families in the engine stops at the equation-level and fixture-level checks documented in [docs/engine/](docs/engine/). We do not claim hardware certification beyond the machines on record.

## Documentation

[docs/README.md](docs/README.md) is the index. [CONTRIBUTING.md](CONTRIBUTING.md) covers contribution rules and [SECURITY.md](SECURITY.md) covers reporting vulnerabilities.

## License

MIT. See [LICENSE](LICENSE).
