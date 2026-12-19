# Dashboard Control Surface

The Home screen of the web interface (`frontend/src/screens/home/HomeDashboard.tsx`) is a telemetry page. It displays values read from the local server and shows "unavailable" states instead of placeholder numbers when a request fails.

## Data sources

| Panel | Route | Refresh |
|---|---|---|
| CPU, memory, disk meters | `GET /api/system/metrics` | 3 s |
| Backend connection and round-trip latency | `GET /api/health` (latency is the browser-measured request time) | 10 s |
| Local runtime (Ollama, llama.cpp) | `GET /api/local-ai/setup/status` | 15 s |
| Active execution | `GET /api/agents/jobs?project=default&limit=20` and `GET /api/local-ai/jobs?limit=20` | 5 s and 10 s |

`/api/system/metrics` (`openagent/infrastructure/observability/system_metrics.py`) returns platform, CPU count and utilisation, memory use and total, and disk use for the data directory. A related route, `GET /api/modules/health?project=`, reports per-module state and is used by other screens.

## Behaviour

- The trend lines keep the last 100 CPU and memory samples in browser memory only and are lost on reload. A control switches the visible window between the last 1 and 5 minutes.
- "Active execution" lists agent and model jobs whose status is queued, running, analysing, waiting for approval or pending.
- The page issues requests to the same origin only. It does not send telemetry anywhere and stores no history on the server.

## Limits

- CPU utilisation is a system-wide figure sampled by the server; it is not per process.
- The page shows no inference latency or throughput, and no audit or incident view. Audit events are available through the security screens and their API routes.
