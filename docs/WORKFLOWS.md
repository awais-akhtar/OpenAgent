# Workflow Engine

`WorkflowEngine` (`openagent/domain/automation/workflows.py`) runs an ordered list of steps defined per project. A workflow is created, updated, enabled, disabled, run or deleted through the API or the Automation workspace. Each run is stored with the status and output of every step.

```mermaid
flowchart LR
    T[Manual, schedule, or event trigger] --> Q[Ordered action queue]
    Q --> A[Local action runner]
    A --> V{Action passed?}
    V -->|Yes| N[Next action]
    V -->|No| R[Run available rollbacks]
    N --> H[Persist run history]
    R --> H
```

A background worker started with the server polls for due scheduled workflows every 5 seconds and stops when the server stops. It runs with `allow_network=False`, so a scheduled workflow containing `browser_fetch` or `api_request` fails at that step. Only an explicit run with `allow_network=true` may use the network. A step failure stops the run and applies the rollback records collected so far, in reverse order.

## Step actions

- `add_event` - write a local context event
- `run_agent` - run a built-in agent
- `search_context` - search local memory
- `chat` - send a chat message through the model gateway (external providers only if the step sets `allow_external` and the run has `allow_network`)
- `condition` - evaluate workflow state
- `file_read` - read a file inside the workflow file root
- `file_write` - write a file inside the workflow file root
- `file_list` - list files inside the workflow file root
- `spreadsheet_read` - read a CSV file inside the workflow file root
- `spreadsheet_write` - write CSV rows inside the workflow file root
- `database_query` - run a read-only `SELECT` (first 100 rows) against the OpenAgent database or a SQLite file in the file root
- `report_generate` - create a local Markdown report
- `monitor_check` - evaluate a monitoring condition
- `alert` - write an auditable alert event
- `browser_fetch` - fetch a web page when `allow_network=true`
- `api_request` - call an HTTP API when `allow_network=true`
- `audit` - write an audit event

## Triggers

- `manual` - run only when requested
- `scheduled` - run when due; `interval_seconds` is a positive integer, default 3600, with an upper bound
- `event` - run when `POST /api/workflows/event` submits a matching `event_name`

## Example

```json
{
  "name": "Daily local memory review",
  "project": "default",
  "trigger_type": "scheduled",
  "trigger": { "interval_seconds": 86400 },
  "steps": [
    { "action": "search_context", "query": "OpenAgent roadmap" },
    { "action": "run_agent", "agent": "planning", "goal": "Plan the next milestone" },
    { "action": "file_write", "path": "reports/daily.txt", "content": "Daily review complete" },
    { "action": "audit", "audit_action": "workflow.reviewed", "resource": "daily-review" }
  ]
}
```

Create:

```bash
POST /api/workflows
```

Update a definition or change its enabled state:

```bash
PUT /api/workflows/{id}
{
  "name": "Daily local memory review",
  "enabled": false,
  "steps": [
    { "action": "search_context", "query": "OpenAgent roadmap" }
  ]
}
```

Delete the workflow and its stored runs:

```bash
DELETE /api/workflows/{id}
```

Run (optional `allow_network`, `dry_run`; `POST /api/workflows/{id}/run` is the same operation):

```bash
POST /api/workflows/run
{
  "workflow_id": "..."
}
```

Run history: `GET /api/workflow-runs`, `GET /api/workflows/runs/{id}/events`, and a server-sent stream at `.../events/stream`.

Run due scheduled workflows:

```bash
POST /api/workflows/run-due
{}
```

Trigger an event workflow:

```bash
POST /api/workflows/event
{
  "project": "default",
  "event_name": "note.created",
  "payload": { "name": "note.created" }
}
```

Visual builder schema:

```bash
GET /api/workflows/builder
GET /api/workflows/visual?workflow_id=...
GET /api/workflows/layout?workflow_id=...
POST /api/workflows/layout
```

The Automation workspace provides a step editor, trigger configuration, enable and disable controls, a due-schedule button and a run inspector that shows output per step.

## Limits and safety

File, spreadsheet and report steps are confined to a per-account file root under the data directory; a path that resolves outside it raises a safety error. `database_query` accepts only statements beginning with `select`, opens the database read-only, and applies a SQLite authorizer. Against the OpenAgent database it is limited to a fixed table list (`events`, `workflows`, `workflow_runs`, `workflow_run_events`, `workflow_triggers`, `assistant_tasks`, `assistant_goals`, `media_assets`, `media_analyses`) and only the installation owner may use it. `browser_fetch` and `api_request` require `allow_network=true`. File writes create rollback records; rollback restores previous file content and does not undo other step types.

The layout endpoints store node positions for a visual editor. Saving a layout writes a `workflow.layout.save` audit event and does not execute the workflow.
