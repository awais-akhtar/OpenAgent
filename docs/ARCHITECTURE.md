# Architecture

OpenAgent is a local service with a React front end. This page describes the layers of the Python core, what each one owns, and where data may cross the machine boundary. Component pages under `docs/` give the detail.

```mermaid
flowchart TB
  UI["Workspace UI (React)"]
  API["Local core API"]
  Context["Context engine"]
  Store["SQLite store"]
  Agents["Agent runtime"]
  Tools["Tool and action layer"]
  Models["Model gateway"]
  Knowledge["Knowledge and retrieval"]
  Connectors["Connectors"]
  Audit["Audit and permissions"]
  Science["Scientific tools"]

  UI --> API
  API --> Context
  API --> Agents
  API --> Store
  Context --> Store
  Agents --> Context
  Agents --> Tools
  Agents --> Models
  Knowledge --> Store
  Connectors --> Store
  Tools --> Audit
  Models --> Audit
  Connectors --> Audit
  Science --> Context
  Science --> Tools
  Science --> Knowledge
  Science --> Audit
```

## Layers

**Workspace UI.** `frontend/` is a React 19 and TypeScript application built with Vite. The core serves the built `dist/` directory and the application calls the API on the same origin. It holds no data of its own; when the backend is unreachable it shows a connection error rather than substitute records.

**Local core API.** An HTTP server bound to `127.0.0.1:8765` by default. `openagent/server.py` is the entry point; handlers live in `openagent/routes/`, one module per area (health, chat, models, agents, knowledge, workflows, CodeQ, research, voice, developer, production). Rate limits and request-origin checks are applied before routing.

**Context engine.** Builds a snapshot from local events, conversations, documents and project-scoped records. Retrieval is selective: a model call receives the records relevant to the request, not the whole database.

**Data store.** SQLite is the authoritative store. Vector indexes, graph records and the encrypted secret vault sit behind their own services but are derived from or referenced by SQLite records.

**Agent runtime.** Runs role-specific agents over the shared context. Agents call the model gateway; when no model server answers, a deterministic local fallback produces a basic plan. Delegation, permissions, parallel execution and approvals are described in [multi-agent-runtime.md](multi-agent-runtime.md).

**Tool and action layer.** File, terminal, browser, communication and workflow actions. The shared runtime gives these typed requests, policy decisions, trace identifiers and bounded output ([unified-runtime-and-capability-routing.md](unified-runtime-and-capability-routing.md)). CodeQ and the workflow engine keep their own contracts and are not yet routed through it.

**Model gateway.** One interface to the offline fallback provider, Ollama, llama.cpp servers and OpenAI-compatible endpoints, with routing, fallback and streaming ([model-gateway.md](model-gateway.md)). The adaptive engine (`openagent/adaptive_engine/`) adds local CPU execution and planning when its optional runtime is installed. The gateway reports whether a backend is usable and does not assume that CUDA, Metal or an NPU is present.

**Knowledge and retrieval.** Document ingestion, full-text search, local vectors, optional FAISS and Chroma adapters, reranking, source attribution and a graph of entities ([knowledge-engine.md](knowledge-engine.md)). Web evidence is gathered only through the research or connector path, subject to approval.

**Connectors.** Email, calendar, chat, CRM, file and API records. Local fixtures and configured adapters exist; live exchange with a provider needs credentials, is opt-in and is scoped by permission.

**Audit and permissions.** Approvals, egress policy, the secret vault, tool-execution logs, rollback hooks and the user-visible history.

**Scientific tools.** A planner selects typed local tools, a memory records assumptions and measurements, and a verifier checks results before a report is returned. It uses the same gateway and audit path as the rest of the system ([scientific-ai.md](scientific-ai.md)).

## Data boundary

Data stays on the machine unless an external provider or connector is configured and the specific call is approved. Approved outbound calls are recorded. Some older network integrations do not yet use the shared egress path; see [../SECURITY.md](../SECURITY.md).

## Related

[repository-structure.md](repository-structure.md) maps these layers to directories.
