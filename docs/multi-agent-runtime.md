# Multi-Agent Runtime

`MultiAgentRuntime` (`openagent/domain/agents/multi_agent.py`) wraps the agent registry described in `docs/agents.md` with permission checks, approvals, delegation, parallel runs, verification and background jobs. State is kept in SQLite tables of the OpenAgent store.

## Permissions

Every run requires the scope `agent.run` for the agent in the project. On startup each agent receives six scopes for all projects (`project="*"`, `granted_by="system"`): `agent.run`, `agent.delegate`, `agent.verify`, `memory.read`, `memory.write`, `workflow.plan`. Additional grants are per project and owner. A system grant applies to every owner; a user grant applies only to the owner who made it. The caller cannot set `granted_by`; the route always records `user`.

## Interface

| Method and path | Behaviour |
|---|---|
| `POST /api/agents/run` | Run an agent directly (no permission check or verification). Body: `agent`, `goal`, `project`. Returns 201. |
| `POST /api/agents/run-checked` | Permission-checked run. Optional `require_approval`, `approval_id`, `verify` (default true). Returns `run` and `verification`. |
| `POST /api/agents/delegate` | `from_agent` needs `agent.delegate`, `to_agent` needs `agent.run`. Runs the target with verification and stores a delegation record. `goal` is required. |
| `POST /api/agents/parallel` | Up to 32 tasks, executed on at most 8 threads. Each task is a verified run. Status is `completed` or `partial`; failures are recorded per task. |
| `GET /api/agents/permissions`, `POST /api/agents/permissions/grant` | List or add a grant (`agent`, `scope`, `project`). |
| `GET /api/agents/approvals`, `POST /api/agents/approvals/request`, `POST /api/agents/approvals/resolve` | Human approval records (`action`, `reason`, `payload`; resolve with `approval_id`, `approved`). |
| `GET /api/agents/marketplace` | Built-in agent manifests (id, name, description, version `0.1.0`, permissions, entrypoint `builtin:<id>`). There is no install mechanism. |
| `POST /api/agents/jobs`, `GET /api/agents/jobs?project=` | Start or list background jobs. Start returns 202. |
| `GET /api/agents/jobs/{id}`, `.../events`, `.../events/stream` | Job state, event history, and a server-sent event stream that ends when the job is completed, failed or cancelled. |
| `POST /api/agents/jobs/{id}/cancel`, `.../retry` | Cancel or retry a job. |

## Approvals

With `require_approval`, a run without a matching approved approval creates a pending approval record and fails with `ApprovalRequired`. An approval is bound to the agent and goal and is consumed by one use. Jobs started with `require_approval` check and consume the approval in the same way.

## Verification

`verify_run` is a rule check, not a model review. It requires the `security` agent to hold `agent.verify`, then flags a run with confidence below 0.45, an empty response, or no next actions. Status is `passed` or `warning`.

## Jobs

A job runs in a daemon thread in the server process. Its status moves through `queued`, `running`, `cancelling` and a terminal state. Each job keeps at most 5000 events; events of finished jobs are retained for 30 days. Jobs left unfinished by a previous server process are reconciled at startup.

## Limits

Delegation and parallel execution run agents that only produce text; they do not act on external systems. Approvals gate the run record, not an external side effect.
