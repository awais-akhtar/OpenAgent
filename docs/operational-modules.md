# Operational Modules

Reference for the local HTTP route groups that support model serving, documents, images, scheduling, terminal runs, MCP records and the agent bridge. Each group is a file in `openagent/routes/` backed by a domain module; state is in the local SQLite database or the data directory. For each group the route list below matches the route tables in the code.

## Route handler registry

`GET /api/routes/handlers` reports which handler module owns which route prefix (`openagent/routes/handlers/`). It reports metadata only.

## Model cookbook

`openagent/domain/models/model_cookbook.py`, `routes/model_cookbook_routes.py`.

Routes: `GET`/`POST /api/model-cookbook/hosts`, `GET .../sessions`, `GET .../cached`, `POST .../serve`, `POST .../adopt`, `POST .../stop/{id}`, `GET .../logs/{id}`, `GET .../hardware-fit`, `GET .../certifications`, `POST .../certify`, `POST .../certifications/{id}/revoke`.

`cached` lists models found in local model folders. `serve` records a plan by default. With `allow_process` true it starts the runner as a local process (allow-listed runner name resolved to an installed executable, `shell=False`, stdio discarded, bound to the OpenAgent process so it ends with it). For `ollama` it picks a free loopback port. If the runner is not installed, the call fails and no process starts.

## Document processing

`routes/document_processing_routes.py`. Import: `POST /api/documents/import-pdf`, `POST /api/documents/import`. Per document: `extract-pdf-text`, `render-preview`, `render-page`, `ocr-page`, `ocr-overlay`, `annotations`, `redact`, `export-pdf`, `export-docx`, `export-pptx`, `export-xlsx`, `GET source`. Also `POST /api/documents/compare` and `POST /api/documents/export-zip`. PDF text uses `pypdfium2`, then `pypdf`, then a crude content scan. Rendering and OCR need the optional document extras and, for OCR, a local OCR engine; without them the call reports the missing dependency. Files and artifacts stay in the data directory.

## Image studio

`openagent/domain/media/image_studio.py`, `routes/image_studio_routes.py`. Routes under `/api/gallery/`: `upload`, `library`, `{id}/content`, `{id}/operations`, `{id}/versions`, `{id}/rotate`, `{id}/replace`, `{id}/transform`, `{id}/undo`, `{id}/metadata`, `upscale`, `albums` (and `albums/{id}/assets`), `batch-tags`, `deduplicate`. Supported transform names: `rotate`, `upscale`, `inpaint`, `remove-background`, `restore`, `style`, `sharpen`, `denoise`. Upscale factor is clamped to 1-8. Derivatives are stored as versions beside the original and each operation is audited.

## Scheduler and notifications

`openagent/domain/automation/scheduler.py`, `routes/scheduler_routes.py`. Tasks are rows with a schedule, payload, status (`active`, `paused`, `cancelled`, `completed`) and next-run time. Routes: `GET`/`POST /api/tasks`, `POST /api/tasks/parse`, `GET /api/tasks/{id}` and `.../runs`, `.../destinations`, `.../deliveries`, `POST .../pause`, `.../resume`, `.../stop`, `.../revert`, `.../clear-cache`, `.../dependencies`, `.../webhook`, `.../delete`, `POST /api/tasks/run-due`, and notifications at `/api/tasks/notifications` (`POST .../{id}/read`). An autonomous loop is controlled with `/api/scheduler/autonomous/{status,start,stop,execute-once}`. The durable worker (`/api/worker/`: `status`, `jobs`, `run-once`, retry, cancel, dead letters) handles the `tasks.run_due` job type.

## Terminal

`openagent/application/safe_terminal.py`, `routes/terminal_routes.py`. Routes: `GET`/`POST /api/terminal/runs`, `GET /api/terminal/runs/{id}`, `POST /api/terminal/stream`, and sessions under `/api/terminal/sessions`. Commands run as an argument list without a shell. An argument containing shell metacharacters is rejected. A command outside the built-in safe list needs `approved=true`. The working directory must be inside the workspace or the data directory. Output is redacted for secret-like strings before it is stored.

## MCP records

`routes/mcp_runtime_routes.py`: servers, tools and permissions as local records, with `reconnect` and tool `invoke`. Registration alone starts nothing; invoking a stdio tool launches that server for the call. Details are in `docs/unified-runtime-and-capability-routing.md`.

## Agent bridge

`openagent/domain/agents/agent_bridge.py`, `routes/agent_bridge_routes.py`. A narrow namespace for an outside agent: `GET /api/agent-bridge/capabilities`, and `GET`/`POST` for `tasks`, `memory`, `calendar/events` and `documents`. It reads and writes only those OpenAgent records.

## Tests

```powershell
python -m unittest tests.model_providers.test_model_cookbook tests.model_providers.test_provider_certification tests.product.test_deep_operational_modules tests.routes.test_route_handler_registry
```
