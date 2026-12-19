# Repository structure

This page maps directories to what they contain and whether they are source, generated output or local data. Placement rules for new files are in [contributing-structure.md](contributing-structure.md).

## Top level

| Path | Contents | Notes |
| --- | --- | --- |
| `openagent/` | Python product runtime | Backend source. Route modules in `openagent/routes/` expose the domain code over HTTP. |
| `openagent/adaptive_engine/` | Local inference engine | Family adapters and shared lifecycle code. Unsupported combinations fail closed. |
| `frontend/` | React application | Source of the desktop and web UI. `dist/` is build output. |
| `docs/` | Documentation | Index in [README.md](README.md). |
| `installers/` | Windows installer scripts | Installer definitions, not runtime state. |
| `deploy/` | Kubernetes manifests and a reverse-proxy example | Legacy deployment reference; see [deployment.md](deployment.md). |
| `Dockerfile`, `docker-compose.yml` | Container build | Legacy reference. |
| `pyproject.toml`, `package.json` | Packaging and root npm scripts | Python extras and console commands are defined in `pyproject.toml`. |

Not published, because `.gitignore` excludes them: `tests/`, `scripts/` (see below), `.github/workflows/`, `.qa/`, audit and design working files, model weights (`models/`), databases, virtual environments, `node_modules/`, build output and archives.

## Scripts

`scripts/` is grouped by function: `bench/` (benchmarks), `verify/` (CPU baseline and budget checks), `capture/` (UI and evidence captures), `gates/` (API sweep, load drill, live route probe, release gate), `dev/` (fixture servers, sample data) and `install/` (installation helpers). The directory is not published; only `install/` is intended for users.

## Python package

```text
openagent/
  domain/            agents, assistant, automation, calendar, chat, communications,
                     developer, documents, knowledge, media, models, research,
                     security (auth, crypto, vault, egress), training, voice, workspace
  application/       mission control, production runtime and proof, safe terminal and
                     terminal sessions (terminal_sessions.py), worker
  infrastructure/    admission/ (CPU budget and model admission), observability/,
                     persistence/ (storage, migrations, scoping, backup), runtime/, util/
  routes/            HTTP route modules (one *_routes.py per area, for example
                     advanced_routes.py, terminal_routes.py) and handlers/
  services/          auth, calendar_sync, communication, documents, model_ops
  codebase/          CodeQ service, project graph and indexing; sandbox/ holds the preview sandbox
  adaptive_engine/   local inference engine (below)
  providers/ policies/ runtimes/ science/ tools/    supporting packages
  server.py, config.py, desktop.py, model_gateway.py, workbench.py, __main__.py    entry points
```

Import from the module's real location, for example `openagent.domain.security.auth`.

## Adaptive engine

`openagent/adaptive_engine/` keeps shared lifecycle and orchestration modules at its root (`runtime.py`, `execution_service.py`, `universal_engine.py`, `source_scope.py`, `execution_factories.py` and others) and groups the rest by function:

- Shared groups: `accelerators`, `cpu_kernels`, `distributed`, `evidence` (capture and verification modules with descriptive names, for example `cpu_evidence.py` and `route_binding_evidence.py`), `experts`, `native_ops`, `publisher_loading`, `recovery`, `residency`, `segments`, `serving`, `speculative`.
- Per-family groups under `families/`: `deepseek`, `glm`, `inkling`, `kimi`, `mixtral`, `olmoe`, `qwen35`, `qwen3moe`, `qwen4`.
- Subsystems: `k3_execution`, `v41_execution`, `scalable_execution`, `wholemodel_validation`, `platform_certification`, `publisher_checkpoint`.
- `native/` holds the shared C code (segment bridge and executor, headers, CMake file). Family-specific C sits next to its Python module.
- `engine_paths.py` resolves engine files by short name (`locate_engine_module`, `locate_engine_file`, `import_engine_module`). Catalogs and receipts name files by short name, so a file can move between groups without editing them. A short name that matches more than one file is ambiguous and does not resolve.

See [the engine source map](../openagent/adaptive_engine/README.md) and [the adaptive execution engine](adaptive-execution-engine.md).

## Generated and local data

Model weights, virtual environments, dependency directories, databases, runtime state, build output, archives, screenshots and temporary directories are local artifacts excluded by `.gitignore`. The installed desktop app keeps its UI build and data under `%LOCALAPPDATA%\OpenAgent`.

## Evidence

Large evidence packages are release artifacts, not repository content. Track a small manifest that records the source revision, file hashes, environment, commands, results and the external location of the artifact. Do not commit a copied source tree as proof of what was tested.
