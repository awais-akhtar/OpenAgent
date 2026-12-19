# OpenAgent

This repository implements OpenAgent, a single-user AI workspace designed to run on a desktop computer or from a source checkout. Its Python service stores workspace data in SQLite, routes requests to language models, and executes agents, workflows, and tools; a React application provides the user interface. Data remains on the local machine unless an external provider is configured and the user approves a request to that provider.

The supported deployment scope is one user on a desktop or source checkout, with the service bound to loopback. Multi-user and internet-facing deployments are outside the supported scope; see [Scope and limits](#scope-and-limits).

## Interface

| Home | Chat |
| --- | --- |
| ![OpenAgent home workspace](docs/assets/interface/home.png) | ![OpenAgent chat workspace](docs/assets/interface/chat.png) |

| CodeQ | Settings |
| --- | --- |
| ![CodeQ project workspace](docs/assets/interface/codeq.png) | ![OpenAgent appearance settings](docs/assets/interface/settings.png) |

The captures show the workspace before a project or model is connected.

## Component responsibilities

| Component | Location | Role |
| --- | --- | --- |
| Local core | `openagent/` (Python 3.11+) | HTTP API on `127.0.0.1:8765`, SQLite store, context engine, agents, workflows, knowledge and retrieval, model gateway |
| User interface | `frontend/` (React 19, TypeScript, Vite) | Workspace UI; the core serves its built `dist/` directory |
| Desktop shell | `openagent-desktop` command | Starts the core and opens the UI in an Edge app-mode window; `--legacy-tk` selects an older Tk shell |
| CodeQ | `openagent/codebase/` | Software-engineering workspace: protected working copy, task graph, tools, review and write-back to the selected folder |
| Inference engine | `openagent/adaptive_engine/` | Local CPU inference, planning and model-family adapters |
| Model servers | external, optional | Ollama, llama.cpp or an OpenAI-compatible endpoint |

The desktop app keeps its data in `%LOCALAPPDATA%\OpenAgent\data`. `OPENAGENT_HOME` or `--data-dir` can select a different data folder. Details are in [docs/architecture.md](docs/architecture.md).

## Install and run

### Windows desktop

Requirements: Windows, Python 3.11 or newer, Node.js with npm (the installer builds the UI with `npm ci` and `npm run build`), and Microsoft Edge or another Chromium browser for the app window.

```powershell
.\installers\windows\install.ps1
```

The installer builds the UI, installs the package into a private virtual environment under `%LOCALAPPDATA%\OpenAgent`, and creates Start Menu and Desktop shortcuts. It installs the `full` extras (including the Vosk voice runtime) unless `-SkipVoiceExtras` is passed, in which case it installs the `media` and `rag` extras only. Both standard installs omit ChromaDB because current releases have unresolved security advisories; SQLite remains authoritative and FAISS remains available for local vector acceleration. ChromaDB is available only through the explicit `rag-chroma` extra. Other installer parameters are `-InstallDir`, `-NoDesktopShortcut`, `-CreateShortcutsForCustomInstall`, `-UpgradePip` and `-SourcePath`. See [installers/windows/README.md](installers/windows/README.md).

Launch from a shortcut or `%LOCALAPPDATA%\OpenAgent\OpenAgent.cmd`. The launcher owns one runtime at `127.0.0.1:8765` under a user-level instance lock and closes it when the window closes. Check an installation without a GUI:

```powershell
openagent-desktop --status-json
openagent-desktop --feature-manifest-json
openagent-desktop --feature-smoke-json --project core
openagent-hard-check --pretty
```

### Run a repository checkout on Windows

Clone or download the repository, open PowerShell in its root, and run the desktop installer against that checkout:

```powershell
.\installers\windows\install.ps1 -SourcePath (Get-Location).Path
```

The installer builds the interface and creates a private desktop runtime. Start OpenAgent from its shortcut or `%LOCALAPPDATA%\OpenAgent\OpenAgent.cmd`. The desktop app keeps the local service on `127.0.0.1:8765`; it does not require a separate package installation. For interface development, see [frontend/README.md](frontend/README.md).

### Console commands

`openagent`, `openagent-desktop`, `openagent-workbench`, `openagent-hard-check`, `openagent-worker`, `openagent-backup`, `openagent-production-proof`, `openagent-codeq`, `openagent-codeq-grammars`, and several engine commands (`openagent-olmoe`, `openagent-native-olmoe`, `openagent-olmoe-serve`, `openagent-hf-moe`, `openagent-publisher-v41`, `openagent-publisher-k3`, `openagent-checkpoint-recovery`) are defined in `pyproject.toml`.

## Model providers

The gateway tries local model servers first and falls back to a built-in offline `local` provider when none answers. The offline provider is a deterministic fallback, not a language model. Providers are configured with environment variables:

| Provider | Variables | Default URL |
| --- | --- | --- |
| Ollama | `OPENAGENT_OLLAMA_URL`, `OPENAGENT_OLLAMA_MODEL` | `http://127.0.0.1:11434` |
| llama.cpp server | `OPENAGENT_LLAMACPP_URL`, `OPENAGENT_LLAMACPP_MODEL` | `http://127.0.0.1:8080` |
| OpenAI-compatible | `OPENAGENT_OPENAI_BASE_URL`, `OPENAGENT_OPENAI_API_KEY`, `OPENAGENT_OPENAI_MODEL` | none |

External providers are used only when the caller approves that boundary for the request. Behaviour, routing and privacy decisions are in [docs/model-gateway.md](docs/model-gateway.md). Local CPU execution through OpenVINO GenAI is optional (`installers\windows\setup-accelerator.ps1`); model weights are not part of the repository.

## API

The API is JSON over HTTP on the same origin as the UI. Representative routes:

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

Other read routes include `/api/context`, `/api/capabilities`, `/api/model-policy`, `/api/semantic/status`, `/api/media/status`, `/api/voice/status` and `/api/production/status`. Write routes include `POST /api/events`, `/api/workflows` and `/api/semantic/memories`. The route modules are in `openagent/routes/`.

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

Each box is described in [docs/architecture.md](docs/architecture.md). Source layout and where new code goes: [docs/repository-structure.md](docs/repository-structure.md) and [docs/contributing-structure.md](docs/contributing-structure.md).

## Scope and limits

- One user, one machine, loopback. Measured capacity, drills and blockers are in [docs/production-readiness.md](docs/production-readiness.md).
- Shared multi-user deployment is not proven; internet exposure is not supported. The Docker and Kubernetes files are legacy references ([docs/deployment.md](docs/deployment.md)).
- Windows is the only platform with an installer. The source runs elsewhere but is not packaged or measured there.
- Some areas are record or planning layers without a live external service (connectors, some provider integrations). [docs/feature-status.md](docs/feature-status.md) lists what exists per area.
- The test suite and local verification scripts are not part of the published tree.
- Engine support for large model families is limited to the documented equation-level and fixture-level checks; hardware certification beyond the recorded machines is not claimed. See [docs/engine/](docs/engine/).

## Documentation

[docs/README.md](docs/README.md) indexes the documentation. [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) cover contribution rules and vulnerability reporting.

## License

MIT. See [LICENSE](LICENSE).
