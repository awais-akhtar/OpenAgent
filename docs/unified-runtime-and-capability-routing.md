# Unified Runtime and Capability Routing

Two small components sit beside the main services. `ToolRuntime` gives registered tools one request format, one policy check, one result envelope and one audit record. `ComputeRouter` ranks the model providers that the gateway reports and returns a plan. Neither replaces the service it fronts.

## Tool runtime

Code: `openagent/tools/runtime/` (`executor.py`, `policy.py`, `registry.py`, `schema.py`, `adapters.py`).

- `ToolSpec`: id, description, input schema, risk level (integer), network boundary (`none` or `external`), capability tags.
- `ToolRequest`: tool, arguments, project, owner, `approval_id`, `timeout_seconds` (default 30), `network`, trace and span ids.
- `ToolResult`: success, status, output, error, trace ids, start and end times, duration.

The registry contains one tool, `terminal.run` (risk 1, no network). It calls `SafeTerminal` (`openagent/application/safe_terminal.py`), which keeps its own command allowlist, workspace boundary and run records. Other services (CodeQ, browser, workflows) have their own routes and are not registered here.

Policy (`PermissionPolicy`):

| Condition | Status |
|---|---|
| risk >= 3 | `denied` |
| network `external` without an approval id | `needs_approval` |
| risk >= 2 without an approval id | `needs_approval` |
| otherwise | `allowed` |

An approval id is accepted only if a human approval for exactly that tool and arguments exists and is spent by this call (`consume_approval`). An id that was not approved is treated as absent. The approval action is `tool.execute` with payload `{tool, arguments}`.

Execution runs the handler in a single-worker thread pool. A timeout cancels the execution context and returns `timeout`; a thread already running may continue until it checks the context. Required arguments from the schema are checked before the call. Output over 100 000 bytes (default) is replaced by a truncated preview. Each request writes a `tool.execute` audit event.

Routes: `GET /api/tools/runtime`, `POST /api/tools/runtime/execute` with `{"tool", "arguments", ...}`.

```bash
curl -X POST http://127.0.0.1:8765/api/tools/runtime/execute \
  -H "Content-Type: application/json" \
  -d '{"tool":"terminal.run","arguments":{"command":["python","--version"]}}'
```

## MCP servers and tools

`openagent/domain/developer/mcp_runtime.py`, routes under `/api/mcp/`: `GET /servers`, `GET /tools`, `GET /permissions`, `POST /servers`, `POST /servers/{id}/reconnect`, `POST /tools/{id}/invoke`, `PATCH /tools/{id}`.

Registering a server records it and its tools. Invocation validates required arguments against the tool schema and applies a timeout (default 30 s, clamped to 0.2-300 s). A stdio server is launched for the call and its process tree is terminated afterwards. An HTTP server receives one bounded request through the egress client. Output beyond the configured limit fails the call or is truncated. A tool that needs approval takes a single-use approval id. Connection events are kept (newest 200 per server) and calls are audited.

Not implemented: long-lived MCP sessions, SSE reconnection and provider-specific MCP authentication.

## Compute router

`openagent/domain/models/compute_router.py`. `GET /api/compute/status` returns providers from `ModelGateway.specs()`, adaptive-engine hardware evidence if available, and the gateway policy. `POST /api/compute/plan` takes `task`, `model`, `allow_external`, `target_latency_ms`, `memory_budget_gb`, `require_streaming`.

Scoring per provider (the `auto` entry is skipped):

| Condition | Score |
|---|---|
| provider unavailable | -100 |
| local | +30 |
| external while `allow_external` is false | -80 |
| external explicitly allowed | +5 |
| requested model name contained in the provider's model | +25 |
| coding task and a model name containing `coder`, `code` or `qwen` | +10 |

The selected candidate is the highest-scoring one that is available and either local or permitted. If none exists the plan status is `needs_setup`. Latency, memory and streaming requests are recorded and reported as not enforced, because providers publish no certified figures for them. A plan loads no model and runs no benchmark.

Module health uses `ComputeRouter.readiness`, which does not probe hardware. Detailed probing happens only on `/api/compute/status`.

```bash
curl -X POST http://127.0.0.1:8765/api/compute/plan \
  -H "Content-Type: application/json" \
  -d '{"task":"code review","allow_external":false}'
```
