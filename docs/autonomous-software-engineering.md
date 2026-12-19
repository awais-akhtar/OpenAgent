# Autonomous Software Engineering (CodeQ)

CodeQ is the repository-engineering subsystem (`openagent/codebase/`, routes in `openagent/routes/codebase_routes.py`). A user opens a folder and states a goal. A controller plans, edits, and validates in a copied workspace with a local or hosted model, and writes changed files back to the chosen folder only after all completion gates pass. The `/api/codebase/*` routes are the interface the desktop application uses.

## Run lifecycle

```mermaid
flowchart TD
    U["Goal"] --> R["Repository scan"]
    R --> A["Specialist review: architecture, frontend, backend, data, security, tests"]
    A --> P["Task graph"]
    P --> T["Tools in copied workspace"]
    T --> V["Build, test, lint, typecheck, runtime checks"]
    V -->|failure| D["Command output fed back to the model"]
    D --> T
    V -->|pass| W["Whole-project acceptance audit"]
    W -->|missing work| P
    W -->|complete| C["Independent diff review"]
    C -->|blocking finding| T
    C -->|pass| F["Snapshot, publish changed files"]
```

A run is `completed` only when every task is done, every enabled completion command exits 0, the error-artifact scan passes, and the reviewer reports no critical or high finding. A model's own "done" claim is not accepted without evidence: a successful file change can close an implementation task, and a successful test, build or inspection can close a validation task.

Limits on a run:

- Iteration ceiling: chosen from repository size and prompt length (24, 64, 120 or 200), or set explicitly (1-200). The run stops earlier when the gates pass; if the ceiling is reached with unfinished tasks it fails with reason `iteration_limit`.
- A model that produces no file change or validation result for repeated repair attempts fails the run with reason `model_stalled`.
- Identical failing commands with no intervening repository change are not retried indefinitely.
- At most 24 actions are accepted from a model in one turn.

## Planning

The scan records languages, framework hints, entry points, test files, install/test/build/lint/typecheck commands, dependencies, symbols, imports, call edges (Python), route declarations, Git state and a bounded lexical index. Generated and dependency directories are excluded.

Specialist roles run concurrently on the request and repository and produce an architecture and acceptance contract. A project-manager model turns that into a dependency graph. The plan must contain implementation and validation work; otherwise a stack-neutral deterministic plan is used. Dependencies given by title are converted to ids, and duplicate, self-referential, cyclic and nonexistent edges are dropped and recorded (`plan.dependencies_repaired`). Tasks without dependencies run concurrently. Writes are applied in a stable order and a second proposal for the same path is regenerated against the updated file.

A framework preflight (`POST /api/codebase/preflight`, `GET /api/codebase/frameworks`) classifies the requested stack, checks the host and looks up the needed executables on `PATH`. It records what is missing; it installs nothing. Catalogued stacks include React, Next.js, Vue, Svelte, Angular, Django, FastAPI, Flask, Node, Go, Rust, Tauri, .NET, Spring, Flutter, React Native, Electron, Solidity, Rails, Laravel, Phoenix, Godot, Unity, Unreal, CMake and Zig. A stack without its toolchain installed (for example Xcode on Windows) yields a failed validation, not a pass. A request naming a stack is planned and checked for that stack's required files; a request naming none is `model-selected`.

## Workspaces and publishing

Each project has a workspace copied under the data directory. Backends (`sandbox backend`):

| Backend | Isolation |
|---|---|
| `local` | Process and filesystem boundary only. Not an operating-system security boundary |
| `restricted` | Windows only |
| `docker` | Workspace mounted at `/workspace`, `--network none`, `--memory 1g`, `--cpus 2`. Requires Docker |
| `hosted` | Delegates to the command in `OPENAGENT_HOSTED_SANDBOX_COMMAND` using the `openagent.sandbox.v1` JSON protocol on stdin/stdout |

Use `docker` or a hardened worker for untrusted repositories. A snapshot is taken before a run and after verification; restore rejects paths that leave the target directory. When all gates pass, only the files the run changed are copied to the selected folder, and any file replaced is first saved under `codebase-source-backups/<run-id>` in the data directory. Failed, cancelled or blocked runs publish nothing. Interrupted runs are marked `interrupted` at startup and can be resumed.

## Tool policy

| Risk | Behaviour | Examples |
|---|---|---|
| 0 | Automatic | read, list, grep, symbol search, Git status/diff/log, process status, local URL probe |
| 1 | Automatic inside the copied workspace | write, patch, delete, move, tests, build, lint, typecheck, recognised runners (`python`, `node`, `npm`, `cargo`, ...), dependency installs through recognised package managers, loopback browser actions |
| 2 | Pauses for approval | unrecognised executables, external browser URLs, Git commit/checkout/revert/reset and mutating Git commands |
| 3 | Refused | Git push, deploy, drop database, email, purchases, DNS, package publish, system administration commands (`sudo`, `shutdown`, `netsh`, ...), a dependency command that is not a recognised package manager |

Commands run without a shell. Inherited secrets are removed from the process environment and token-like strings are redacted from stored output. `browser_inspect` and `browser_automate` use the Playwright runtime described in `docs/browser-automation.md`; they need a full HTTP URL, and external URLs need approval.

A workspace whose files may have been changed by a preview is treated as untrusted: executing tools need approval before first use (`accept_untrusted_files`).

## Review findings

The reviewer receives the goal and the Git diff, not the coder's reasoning, and returns findings with `severity`, `file`, `line`, `issue` and `evidence`. A critical or high finding blocks completion only if the cited file and evidence text appear in the reviewed diff.

## Stored data

SQLite tables hold projects, workspaces, runs, tasks, tool calls, file-change hashes and patches, validation runs, events, approvals, snapshots and project memory (detected stack, commands, recent run outcomes, Git state, last successful validation).

## Events

`GET /api/codebase/runs/{id}/events/stream` emits server-sent events; `GET .../events` returns the stored ones. Event types include `run.created`, `run.completed`, `run.failed`, `run.cancelled`, `repository.analysed`, `environment.preflight.completed`, `plan.created`, `plan.dependencies_repaired`, `agent.started`, `task.created`, `task.completed`, `repair.requested`, `tool.started`, `tool.completed`, `tool.failed`, `command.stdout`, `command.stderr`, `approval.required`, `approval.resolved`, and `source.publish.*`.

## Routes

| Purpose | Routes |
|---|---|
| Projects | `GET`/`POST /api/codebase/projects`, `POST .../projects/blank`, `GET .../projects/{id}`, `.../tree`, `.../file` (`GET`/`POST`), `.../graph`, `POST .../paths`, `.../scan`, `.../rebuild-workspace`, `.../refresh-file`, `.../ask`, `.../propose-edit`, `.../tools`, `POST /api/codebase/folder-picker` |
| Preview | `GET`/`POST .../projects/{id}/preview`, `.../preview/logs`, `.../preview/stop` |
| Runs | `GET`/`POST /api/codebase/runs`, `GET .../runs/{id}`, `POST .../cancel`, `.../resume`, `.../tools`, `GET .../events`, `.../events/stream`, `POST .../snapshots/{snapshot_id}/restore`, `GET /api/codebase/run-admission` |
| Approvals | `POST /api/codebase/approvals/{id}/resolve` |
| Goals | `GET`/`POST /api/codebase/goals`, `GET .../goals/{id}`, `POST .../goals/{id}/update` |
| Other | `GET /api/codebase/frameworks`, `POST .../preflight`, `GET .../project-identities` |

With authentication enforced, reads need the `codebase:read` scope and writes `codebase:write`.

## Privacy and external models

Opening a repository copies files into the data directory. With a local model, selected code stays on the machine. Choosing an external provider and enabling `allow_external` for a run lets selected repository context leave the machine; the flag is stored with the run. Docker networking is off. Dependency installs through recognised package managers run automatically in the workspace and may contact a package registry.

## Unsupported surfaces

`openagent.codebase.sdk` and the `openagent-codeq` console script (declared in `pyproject.toml`) exist in the source tree. They are not a supported API; framework profiles and contracts may change with the desktop service.
