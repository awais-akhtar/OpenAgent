"""Stage 3 multi-agent runtime."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import json
import os
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from uuid import uuid4

from openagent.infrastructure.persistence.owner_space import carry_account
from openagent.domain.agents.agents import AgentRegistry
from openagent.model_gateway import ModelGateway
from openagent.infrastructure.persistence.models import (
    AuditEvent,
    stable_id,
    utc_now,
    unique_id,
)
from openagent.infrastructure.persistence.retention import keep_newest
from openagent.infrastructure.util.text import stored_error_text
from openagent.infrastructure.persistence.storage import OpenAgentStore


class PermissionDenied(RuntimeError):
    """Raised when an agent lacks a required permission."""


class ApprovalRequired(RuntimeError):
    """Raised when an action requires a human approval checkpoint."""


_LIVE_RUNTIMES: set[str] = set()
_LIVE_RUNTIMES_LOCK = threading.Lock()
MAX_EVENTS_PER_JOB = 5000
FINISHED_JOB_EVENT_RETENTION_DAYS = 30


def _pid_alive(pid: int) -> bool:
    """Best-effort check that a process id still exists (never signals it)."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.GetExitCodeProcess.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ulong),
        ]
        handle = kernel32.OpenProcess(
            0x1000, False, pid
        )  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            # Access denied means the process exists but belongs to someone else.
            return ctypes.get_last_error() == 5
        try:
            code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == 259  # STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class MultiAgentRuntime:
    def __init__(self, store: OpenAgentStore, gateway: ModelGateway | None = None):
        self.store = store
        self.runtime_id = uuid4().hex
        self.gateway = gateway
        self.registry = AgentRegistry(store, gateway)
        self._job_lock = threading.Lock()
        self._closed = False
        self._job_cancellations: dict[str, threading.Event] = {}
        self._job_threads: dict[str, threading.Thread] = {}
        self.initialize()
        with _LIVE_RUNTIMES_LOCK:
            _LIVE_RUNTIMES.add(self.runtime_id)

    def close(self, *, timeout_seconds: float = 5.0) -> None:
        """Cancel jobs and retain ownership until all worker threads have stopped."""
        with self._job_lock:
            self._closed = True
            for cancel in self._job_cancellations.values():
                cancel.set()
            threads = list(self._job_threads.values())
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if any(thread.is_alive() for thread in threads):
            raise TimeoutError("Agent jobs are still stopping.")
        with _LIVE_RUNTIMES_LOCK:
            _LIVE_RUNTIMES.discard(self.runtime_id)

    def initialize(self) -> None:
        with self.store.session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_permissions (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    agent_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    granted_by TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_agent_permissions_lookup
                    ON agent_permissions(project, agent_id, scope);

                CREATE TABLE IF NOT EXISTS human_approvals (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    requested_by TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    resolved_at TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_human_approvals_project_status
                    ON human_approvals(project, status, created_at DESC);

                CREATE TABLE IF NOT EXISTS agent_delegations (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    from_agent TEXT NOT NULL,
                    to_agent TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    run_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_agent_delegations_project_created
                    ON agent_delegations(project, created_at DESC);

                CREATE TABLE IF NOT EXISTS multi_agent_runs (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    tasks_json TEXT NOT NULL,
                    results_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_multi_agent_runs_project_created
                    ON multi_agent_runs(project, created_at DESC);

                CREATE TABLE IF NOT EXISTS agent_verifications (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    agent_run_id TEXT NOT NULL,
                    verifier TEXT NOT NULL,
                    status TEXT NOT NULL,
                    findings_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_agent_verifications_project_created
                    ON agent_verifications(project, created_at DESC);

                CREATE TABLE IF NOT EXISTS agent_execution_jobs (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    current_step TEXT NOT NULL DEFAULT '',
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    attempt INTEGER NOT NULL DEFAULT 1,
                    retry_of TEXT NOT NULL DEFAULT '',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_agent_execution_jobs_owner_project
                    ON agent_execution_jobs(owner, project, updated_at DESC);

                CREATE TABLE IF NOT EXISTS agent_manifests (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    version TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_job_events (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    step TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_agent_job_events_job_id
                    ON agent_job_events(job_id, created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_agent_job_events_project_created
                    ON agent_job_events(project, created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_agent_job_events_type
                    ON agent_job_events(job_id, event_type);
                """
            )
            job_columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(agent_execution_jobs)"
                ).fetchall()
            }
            if "runtime_id" not in job_columns:
                connection.execute(
                    "ALTER TABLE agent_execution_jobs ADD COLUMN runtime_id TEXT NOT NULL DEFAULT ''"
                )
            if "runtime_pid" not in job_columns:
                connection.execute(
                    "ALTER TABLE agent_execution_jobs ADD COLUMN runtime_pid INTEGER NOT NULL DEFAULT 0"
                )
            for table in (
                "agent_permissions",
                "human_approvals",
                "agent_delegations",
                "multi_agent_runs",
                "agent_verifications",
            ):
                columns = {
                    row[1]
                    for row in connection.execute(
                        f"PRAGMA table_info({table})"
                    ).fetchall()
                }
                if "owner" not in columns:
                    connection.execute(
                        f"ALTER TABLE {table} ADD COLUMN owner TEXT NOT NULL DEFAULT 'local'"
                    )
            connection.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_agent_permissions_owner_scope
                    ON agent_permissions(project, owner, agent_id, scope);
                CREATE INDEX IF NOT EXISTS idx_human_approvals_owner_status
                    ON human_approvals(project, owner, status, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_agent_delegations_owner_created
                    ON agent_delegations(project, owner, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_multi_agent_runs_owner_created
                    ON multi_agent_runs(project, owner, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_agent_verifications_owner_created
                    ON agent_verifications(project, owner, created_at DESC);
                """
            )
        self._reconcile_unfinished_jobs()
        self.seed_defaults()

    def _reconcile_unfinished_jobs(self) -> None:
        """Close jobs whose worker thread cannot have survived this process.

        Cancellation remains cancellation. Other unfinished work is marked failed
        with an explicit restart reason so the existing retry operation can resume
        it deliberately; it is never silently replayed during startup.
        """
        now = utc_now()
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT id, runtime_id, runtime_pid FROM agent_execution_jobs WHERE status IN ('queued','running','cancelling')"
            ).fetchall()
            with _LIVE_RUNTIMES_LOCK:
                live = set(_LIVE_RUNTIMES)
            dead_ids = []
            for row in rows:
                rid, pid = row["runtime_id"], int(row["runtime_pid"] or 0)
                if rid and rid == self.runtime_id:
                    continue
                if rid and pid == os.getpid() and rid in live:
                    continue  # another live runtime in this process owns it
                if rid and pid != os.getpid() and _pid_alive(pid):
                    continue  # owned by another running OpenAgent process
                dead_ids.append(row["id"])
            for job_id in dead_ids:
                connection.execute(
                    """UPDATE agent_execution_jobs
                       SET status='cancelled', current_step='Cancelled during application restart',
                           result_json='{}', error='', updated_at=?, completed_at=?
                       WHERE id=? AND status IN ('queued','running','cancelling') AND cancel_requested=1""",
                    (now, now, job_id),
                )
                connection.execute(
                    """UPDATE agent_execution_jobs
                       SET status='failed', current_step='Interrupted by application restart',
                           error='The local agent worker stopped when OpenAgent restarted. Retry this job to continue.',
                           updated_at=?, completed_at=?
                       WHERE id=? AND status IN ('queued','running','cancelling') AND cancel_requested=0""",
                    (now, now, job_id),
                )

    def start_job(
        self,
        agent_id: str,
        goal: str,
        *,
        project: str = "default",
        owner: str = "local",
        retry_of: str = "",
        attempt: int = 1,
    ) -> dict[str, Any]:
        goal = goal.strip()
        project = project.strip() or "default"
        owner = owner.strip() or "local"
        if not goal:
            raise ValueError("A goal is required.")
        self.require_permission(agent_id, "agent.run", project=project, owner=owner)
        if not self.store.claim_agent_run_project(project, owner):
            raise PermissionDenied("Project not found.")
        with self._job_lock:
            if self._closed:
                raise RuntimeError("Agent runtime is closed.")
            job_id = uuid4().hex
            now = utc_now()
            with self.store.session() as connection:
                connection.execute(
                    """
                    INSERT INTO agent_execution_jobs (
                        id, project, owner, agent, goal, status, progress, current_step,
                        attempt, retry_of, created_at, updated_at, runtime_id, runtime_pid
                    ) VALUES (?, ?, ?, ?, ?, 'queued', 0, 'Queued for local execution', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        project,
                        owner,
                        agent_id,
                        goal,
                        max(1, int(attempt)),
                        retry_of,
                        now,
                        now,
                        self.runtime_id,
                        os.getpid(),
                    ),
                )
            cancel = threading.Event()
            worker = threading.Thread(
                target=carry_account(self._execute_job),
                args=(job_id, cancel, owner),
                name=f"openagent-agent-{job_id[:8]}",
                daemon=True,
            )
            self._job_cancellations[job_id] = cancel
            self._job_threads[job_id] = worker
            try:
                worker.start()
            except BaseException:
                self._job_cancellations.pop(job_id, None)
                self._job_threads.pop(job_id, None)
                now = utc_now()
                with self.store.session() as connection:
                    connection.execute(
                        """UPDATE agent_execution_jobs
                           SET status='failed', current_step='Worker could not start',
                               error='Agent worker could not start.', updated_at=?, completed_at=?
                           WHERE id=?""",
                        (now, now, job_id),
                    )
                raise

        return self.get_job(job_id, project=project, owner=owner) or {}

    def _execute_job(self, job_id: str, cancel: threading.Event, owner: str) -> None:
        try:
            job = self.get_job(job_id, owner=owner)
            if not job or cancel.is_set() or job["cancel_requested"]:
                self._finish_cancelled(job_id)
                return
            project = str(job.get("project", "default"))
            owner = str(job.get("owner", "local"))
            # Progress is a lifecycle milestone, not an estimate of model work.
            self._update_job(
                job_id,
                status="running",
                progress=10,
                current_step="Agent invocation started",
            )
            self.record_job_event(
                job_id,
                event_type="started",
                step="invocation",
                project=project,
                owner=owner,
            )
            result = self.run_agent(
                str(job["agent"]),
                str(job["goal"]),
                project=project,
                owner=owner,
                cancelled=cancel.is_set,
            )
            if cancel.is_set() or self._cancel_requested(job_id):
                self._finish_cancelled(job_id)
                return
            if not self._update_job(
                job_id,
                status="running",
                progress=90,
                current_step="Agent response recorded",
            ):
                self._finish_cancelled(job_id)
                return
            self.record_job_event(
                job_id,
                event_type="result",
                step="response_recorded",
                payload={"result_preview": str(result)[:200]},
                project=project,
                owner=owner,
            )
            now = utc_now()
            with self.store.session() as connection:
                completed = connection.execute(
                    """UPDATE agent_execution_jobs SET status='completed', progress=100,
                       current_step='Result persisted', result_json=?, error='', updated_at=?, completed_at=?
                       WHERE id=? AND cancel_requested=0 AND status='running'""",
                    (json.dumps(result, sort_keys=True), now, now, job_id),
                ).rowcount
                if completed:
                    self.record_job_event(
                        job_id,
                        event_type="completed",
                        step="done",
                        project=project,
                        owner=owner,
                        _connection=connection,
                    )
            if not completed:
                self._finish_cancelled(job_id)
        except Exception as exc:
            if cancel.is_set() or self._cancel_requested(job_id):
                self._finish_cancelled(job_id)
                return
            error = stored_error_text(exc, "Agent job failed.")
            now = utc_now()
            with self.store.session() as connection:
                changed = connection.execute(
                    """UPDATE agent_execution_jobs SET status='failed', current_step='Failed', error=?,
                       updated_at=?, completed_at=? WHERE id=? AND status NOT IN ('completed','failed','cancelled')""",
                    (error, now, now, job_id),
                ).rowcount
                if changed:
                    job_meta = connection.execute(
                        "SELECT project, owner FROM agent_execution_jobs WHERE id=?",
                        (job_id,),
                    ).fetchone()
                    self.record_job_event(
                        job_id,
                        event_type="failed",
                        step="error",
                        payload={"error": error},
                        project=job_meta["project"],
                        owner=job_meta["owner"],
                        _connection=connection,
                    )
        finally:
            with self._job_lock:
                self._job_cancellations.pop(job_id, None)
                self._job_threads.pop(job_id, None)

    def jobs(
        self, *, project: str, owner: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                """SELECT * FROM agent_execution_jobs WHERE project=? AND owner=?
                   ORDER BY updated_at DESC LIMIT ?""",
                (project, owner, max(1, min(int(limit), 100))),
            ).fetchall()
        return [agent_job_row(row) for row in rows]

    def get_job(
        self,
        job_id: str,
        *,
        project: str | None = None,
        owner: str = "local",
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM agent_execution_jobs WHERE id=? AND owner=?"
        params: tuple[Any, ...] = (job_id, owner or "local")
        if project is not None:
            sql += " AND project=?"
            params += (project,)
        with self.store.session() as connection:
            row = connection.execute(sql, params).fetchone()
        return agent_job_row(row) if row else None

    def record_job_event(
        self,
        job_id: str,
        *,
        event_type: str,
        step: str = "",
        payload: dict[str, Any] | None = None,
        project: str = "default",
        owner: str = "local",
        _connection: Any = None,
    ) -> dict[str, Any]:
        """Append a structured event to a job's event log."""
        event_id = uuid4().hex
        now = utc_now()
        session = (
            self.store.session() if _connection is None else nullcontext(_connection)
        )
        with session as connection:
            connection.execute(
                """
                INSERT INTO agent_job_events (id, job_id, project, owner, event_type, step, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    job_id,
                    project or "default",
                    owner or "local",
                    str(event_type or "info"),
                    str(step or ""),
                    json.dumps(payload or {}),
                    now,
                ),
            )
            keep_newest(
                connection,
                "agent_job_events",
                {"job_id": job_id},
                MAX_EVENTS_PER_JOB,
                order_by="rowid",
            )
            cutoff = (
                datetime.now(timezone.utc)
                - timedelta(days=FINISHED_JOB_EVENT_RETENTION_DAYS)
            ).isoformat()
            connection.execute(
                "DELETE FROM agent_job_events WHERE project = ? AND created_at < ? AND job_id IN "
                "(SELECT id FROM agent_execution_jobs WHERE status IN ('completed','failed','cancelled'))",
                (project or "default", cutoff),
            )
        return {
            "id": event_id,
            "job_id": job_id,
            "event_type": event_type,
            "step": step,
            "payload": payload or {},
            "created_at": now,
        }

    def job_events(
        self,
        job_id: str,
        *,
        owner: str,
        project: str | None = None,
        after: str = "",
        limit: int = 100,
        event_type: str | None = None,
        status_filter: str | None = None,
    ) -> dict[str, Any]:
        """Return events for a job with cursor-based pagination, filtering, and aggregation.

        Args:
            job_id: The job ID to retrieve events for
            owner: The owner of the job (for authorization)
            after: Cursor ID to retrieve events after (pagination)
            limit: Maximum number of events to return (1-500)
            event_type: Filter by event type (e.g., 'started', 'progress', 'completed', 'failed')
            status_filter: Filter by job status (e.g., 'running', 'completed', 'failed', 'cancelled')
        """
        job = self.get_job(job_id, project=project, owner=owner)
        if not job:
            raise KeyError("Agent job not found.")
        limit = max(1, min(int(limit), 500))

        # Build the WHERE clause based on filters
        event_project = str(job["project"])
        event_owner = str(job.get("owner") or owner or "local")
        where_conditions = ["job_id = ?", "project = ?", "owner = ?"]
        params: list[Any] = [job_id, event_project, event_owner]

        # Apply status filter on the job itself
        if status_filter:
            where_conditions.append(
                "(SELECT status FROM agent_execution_jobs WHERE id = ? AND project = ? AND owner = ?) = ?"
            )
            params.extend([job_id, event_project, event_owner, status_filter])

        # Apply event type filter
        if event_type:
            where_conditions.append("event_type = ?")
            params.append(event_type)

        # Build base query
        base_where = " AND ".join(where_conditions)

        with self.store.session() as connection:
            if after:
                # Get the rowid of the cursor event for stable pagination
                cursor_row = connection.execute(
                    """SELECT rowid FROM agent_job_events
                       WHERE id = ? AND job_id = ? AND project = ? AND owner = ?""",
                    (after, job_id, event_project, event_owner),
                ).fetchone()
                if not cursor_row:
                    # Cursor not found, start from beginning
                    rows = connection.execute(
                        f"SELECT * FROM agent_job_events WHERE {base_where} ORDER BY rowid ASC LIMIT ?",
                        params + [limit],
                    ).fetchall()
                else:
                    cursor_rowid = cursor_row[0]
                    # Match the cursor ordering even when the system clock moves backwards.
                    rows = connection.execute(
                        f"SELECT * FROM agent_job_events WHERE {base_where} AND rowid > ? ORDER BY rowid ASC LIMIT ?",
                        params + [cursor_rowid, limit],
                    ).fetchall()
            else:
                rows = connection.execute(
                    f"SELECT * FROM agent_job_events WHERE {base_where} ORDER BY rowid ASC LIMIT ?",
                    params + [limit],
                ).fetchall()

        events = [
            {
                "id": row["id"],
                "job_id": row["job_id"],
                "event_type": row["event_type"],
                "step": row["step"],
                "payload": json.loads(row["payload_json"] or "{}"),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

        # Compute next cursor: use the last event's ID if we got a full page
        next_cursor = events[-1]["id"] if len(events) == limit else ""

        return {
            "events": events,
            "next": next_cursor,
            "cursor": next_cursor,  # Backward compatibility
            "job_id": job_id,
            "filters": {
                "event_type": event_type,
                "status": status_filter,
            },
        }

    def cancel_job(
        self, job_id: str, *, owner: str, project: str | None = None
    ) -> dict[str, Any]:
        job = self.get_job(job_id, project=project, owner=owner)
        if not job:
            raise KeyError("Agent job not found.")
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        with self._job_lock:
            event = self._job_cancellations.get(job_id)
            if event:
                event.set()
        now = utc_now()
        status = "cancelled" if job["status"] == "queued" else "cancelling"
        with self.store.session() as connection:
            connection.execute(
                """UPDATE agent_execution_jobs SET cancel_requested=1, status=?, progress=CASE WHEN ?='cancelled' THEN 0 ELSE progress END,
                   current_step=?, updated_at=?, completed_at=CASE WHEN ?='cancelled' THEN ? ELSE completed_at END
                   WHERE id=? AND project=? AND owner=? AND status IN ('queued','running','cancelling')""",
                (
                    status,
                    status,
                    "Cancelled before execution"
                    if status == "cancelled"
                    else "Cancellation requested",
                    now,
                    status,
                    now,
                    job_id,
                    str(job["project"]),
                    owner or "local",
                ),
            )
        return self.get_job(job_id, project=str(job["project"]), owner=owner) or job

    def retry_job(
        self, job_id: str, *, owner: str, project: str | None = None
    ) -> dict[str, Any]:
        job = self.get_job(job_id, project=project, owner=owner)
        if not job:
            raise KeyError("Agent job not found.")
        if job["status"] not in {"failed", "cancelled"}:
            raise ValueError("Only failed or cancelled agent jobs can be retried.")
        return self.start_job(
            str(job["agent"]),
            str(job["goal"]),
            project=str(job["project"]),
            owner=owner,
            retry_of=job_id,
            attempt=int(job["attempt"]) + 1,
        )

    def _cancel_requested(self, job_id: str) -> bool:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT cancel_requested FROM agent_execution_jobs WHERE id=?",
                (job_id,),
            ).fetchone()
        return bool(row and row[0])

    def _update_job(
        self, job_id: str, *, status: str, progress: int, current_step: str
    ) -> bool:
        with self.store.session() as connection:
            changed = connection.execute(
                """UPDATE agent_execution_jobs SET status=?, progress=?, current_step=?, updated_at=?
                   WHERE id=? AND cancel_requested=0 AND status NOT IN ('completed','failed','cancelled')""",
                (status, max(0, min(100, progress)), current_step, utc_now(), job_id),
            ).rowcount
        return bool(changed)

    def _finish_cancelled(self, job_id: str) -> None:
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """UPDATE agent_execution_jobs SET status='cancelled', current_step='Cancellation confirmed',
                   result_json='{}', error='', updated_at=?, completed_at=?
                   WHERE id=? AND status NOT IN ('completed','failed','cancelled')""",
                (now, now, job_id),
            )

    def seed_defaults(self) -> None:
        scopes = [
            "agent.run",
            "agent.delegate",
            "agent.verify",
            "memory.read",
            "memory.write",
            "workflow.plan",
        ]
        for spec in self.registry.specs():
            for scope in scopes:
                self.grant(spec["id"], scope, project="*", granted_by="system")
            self.upsert_manifest(
                {
                    "id": spec["id"],
                    "name": spec["name"],
                    "description": spec["description"],
                    "version": "0.1.0",
                    "permissions": scopes,
                    "entrypoint": f"builtin:{spec['id']}",
                    "local_first": True,
                }
            )

    def grant(
        self,
        agent_id: str,
        scope: str,
        *,
        project: str = "default",
        owner: str = "local",
        granted_by: str = "user",
    ) -> dict[str, Any]:
        owner = owner.strip() or "local"
        permission_id = stable_id("permission", project, owner, agent_id, scope)
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO agent_permissions (
                    id, project, owner, agent_id, scope, granted_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    permission_id,
                    project,
                    owner,
                    agent_id,
                    scope,
                    granted_by,
                    created_at,
                ),
            )
        return {
            "id": permission_id,
            "project": project,
            "owner": owner,
            "agent_id": agent_id,
            "scope": scope,
            "granted_by": granted_by,
            "created_at": created_at,
        }

    def has_permission(
        self,
        agent_id: str,
        scope: str,
        *,
        project: str = "default",
        owner: str = "local",
    ) -> bool:
        with self.store.session() as connection:
            row = connection.execute(
                """
                SELECT 1 FROM agent_permissions
                WHERE agent_id = ? AND scope = ? AND project IN (?, '*')
                  AND (owner = ? OR (owner = 'local' AND granted_by = 'system'))
                LIMIT 1
                """,
                (agent_id, scope, project, owner or "local"),
            ).fetchone()
        return row is not None

    def list_permissions(
        self, *, project: str = "default", owner: str = "local"
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                """
                SELECT * FROM agent_permissions
                WHERE project IN (?, '*') AND owner = ?
                ORDER BY agent_id, scope
                """,
                (project, owner or "local"),
            ).fetchall()
        return [dict(row) for row in rows]

    def run_agent(
        self,
        agent_id: str,
        goal: str,
        *,
        project: str = "default",
        require_approval: bool = False,
        approval_id: str | None = None,
        verify: bool = True,
        owner: str | None = None,
        cancelled=None,
    ) -> dict[str, Any]:
        if cancelled is not None and cancelled():
            raise InterruptedError("Agent run cancelled.")
        owner = owner or "local"
        self.require_permission(agent_id, "agent.run", project=project, owner=owner)
        if require_approval and not self.consume_approval(
            approval_id,
            project=project,
            owner=owner,
            agent=agent_id,
            goal=goal,
        ):
            approval = self.request_approval(
                requested_by=f"agent:{agent_id}",
                action="agent.run",
                reason=f"Run agent '{agent_id}' for goal: {goal}",
                project=project,
                owner=owner,
                payload={"agent": agent_id, "goal": goal},
            )
            raise ApprovalRequired(json.dumps(approval, sort_keys=True))
        run = self.registry.run(
            agent_id, goal, project=project, owner=owner, cancelled=cancelled
        )
        verification = (
            self.verify_run(run, project=project, owner=owner) if verify else None
        )
        return {"run": run, "verification": verification}

    def delegate(
        self,
        from_agent: str,
        to_agent: str,
        goal: str,
        *,
        project: str = "default",
        owner: str = "local",
    ) -> dict[str, Any]:
        owner = owner or "local"
        self.require_permission(
            from_agent, "agent.delegate", project=project, owner=owner
        )
        self.require_permission(to_agent, "agent.run", project=project, owner=owner)
        if not self.store.claim_agent_run_project(project, owner):
            raise PermissionDenied("Project not found.")
        result = self.run_agent(
            to_agent, goal, project=project, owner=owner, verify=True
        )
        delegation_id = unique_id("delegation", project, from_agent, to_agent, goal)
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO agent_delegations (
                    id, project, owner, from_agent, to_agent, goal, run_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    delegation_id,
                    project,
                    owner,
                    from_agent,
                    to_agent,
                    goal,
                    json.dumps(result, sort_keys=True),
                    created_at,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor=f"agent:{from_agent}",
                action="agent.delegate",
                resource=f"agent:{to_agent}",
                project=project,
                metadata={"goal": goal, "delegation_id": delegation_id, "owner": owner},
            )
        )
        return {
            "id": delegation_id,
            "project": project,
            "owner": owner,
            "from_agent": from_agent,
            "to_agent": to_agent,
            "goal": goal,
            "result": result,
            "created_at": created_at,
        }

    def run_parallel(
        self,
        tasks: list[dict[str, Any]],
        *,
        project: str = "default",
        owner: str = "local",
    ) -> dict[str, Any]:
        if not tasks:
            raise ValueError("At least one task is required.")
        if len(tasks) > 32 or any(not isinstance(task, dict) for task in tasks):
            raise ValueError("Tasks must be at most 32 objects.")
        if not self.store.claim_agent_run_project(project, owner or "local"):
            raise PermissionDenied("Project not found.")
        created_at = utc_now()
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(len(tasks), 8)) as executor:
            futures = {
                executor.submit(
                    carry_account(self.run_agent),
                    str(task.get("agent", "executive")),
                    str(task.get("goal", "")),
                    project=project,
                    owner=owner or "local",
                    verify=True,
                ): task
                for task in tasks
            }
            for future in as_completed(futures):
                task = futures[future]
                try:
                    results.append(
                        {"task": task, "status": "completed", **future.result()}
                    )
                except Exception as exc:
                    results.append(
                        {
                            "task": task,
                            "status": "failed",
                            "error": stored_error_text(exc, "Agent task failed."),
                        }
                    )
        status = (
            "completed"
            if all(result["status"] == "completed" for result in results)
            else "partial"
        )
        run_id = unique_id(
            "parallel", project, owner or "local", json.dumps(tasks, sort_keys=True)
        )
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO multi_agent_runs (
                    id, project, owner, mode, status, tasks_json, results_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    project,
                    owner or "local",
                    "parallel",
                    status,
                    json.dumps(tasks, sort_keys=True),
                    json.dumps(results, sort_keys=True),
                    created_at,
                ),
            )
        return {
            "id": run_id,
            "project": project,
            "owner": owner or "local",
            "status": status,
            "results": results,
            "created_at": created_at,
        }

    def verify_run(
        self,
        run: dict[str, Any],
        *,
        project: str = "default",
        owner: str = "local",
        verifier: str = "security",
    ) -> dict[str, Any]:
        owner = owner or "local"
        self.require_permission(verifier, "agent.verify", project=project, owner=owner)
        confidence = float(run.get("confidence", 0.0))
        findings = []
        if confidence < 0.45:
            findings.append(
                "Low confidence response; request more context or human review."
            )
        if not str(run.get("response", "")).strip():
            findings.append("Agent response is empty.")
        if not run.get("next_actions"):
            findings.append("Agent did not provide next actions.")
        status = "passed" if not findings else "warning"
        verification = {
            "status": status,
            "findings": findings,
            "reflection": "Use retrieved context, explicit permissions, and audit records for follow-up work.",
        }
        verification_id = unique_id(
            "verification", project, owner, str(run.get("id", ""))
        )
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO agent_verifications (
                    id, project, owner, agent_run_id, verifier, status, findings_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    verification_id,
                    project,
                    owner,
                    str(run.get("id", "")),
                    verifier,
                    status,
                    json.dumps(verification, sort_keys=True),
                    utc_now(),
                ),
            )
        return {
            "id": verification_id,
            "project": project,
            "owner": owner,
            **verification,
        }

    def request_approval(
        self,
        *,
        requested_by: str,
        action: str,
        reason: str,
        project: str = "default",
        owner: str = "local",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        owner = owner or "local"
        approval_id = stable_id(
            "approval",
            project,
            owner,
            requested_by,
            action,
            reason,
            utc_now(),
            uuid4().hex,
        )
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO human_approvals (
                    id, project, owner, requested_by, action, reason, status, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    approval_id,
                    project,
                    owner,
                    requested_by,
                    action,
                    reason,
                    "pending",
                    json.dumps(payload or {}, sort_keys=True),
                    created_at,
                ),
            )
        return {
            "id": approval_id,
            "project": project,
            "owner": owner,
            "requested_by": requested_by,
            "action": action,
            "reason": reason,
            "status": "pending",
            "payload": payload or {},
            "created_at": created_at,
        }

    def resolve_approval(
        self,
        approval_id: str,
        *,
        approved: bool,
        project: str = "default",
        owner: str = "local",
    ) -> dict[str, Any]:
        status = "approved" if approved else "rejected"
        resolved_at = utc_now()
        with self.store.session() as connection:
            # A spent (consumed) approval must never become usable again.
            connection.execute(
                "UPDATE human_approvals SET status = ?, resolved_at = ? WHERE id = ? AND project = ? AND owner = ? AND status != 'consumed'",
                (status, resolved_at, approval_id, project, owner or "local"),
            )
            row = connection.execute(
                "SELECT * FROM human_approvals WHERE id = ? AND project = ? AND owner = ?",
                (approval_id, project, owner or "local"),
            ).fetchone()
        if row is None:
            raise ValueError(f"Unknown approval '{approval_id}'.")
        if row["status"] == "consumed":
            raise ValueError("Approval was already used.")
        return approval_row(row)

    def list_approvals(
        self,
        *,
        project: str = "default",
        owner: str = "local",
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        if status:
            query = "SELECT * FROM human_approvals WHERE project = ? AND owner = ? AND status = ? ORDER BY created_at DESC"
            params: tuple[Any, ...] = (project, owner or "local", status)
        else:
            query = "SELECT * FROM human_approvals WHERE project = ? AND owner = ? ORDER BY created_at DESC"
            params = (project, owner or "local")
        with self.store.session() as connection:
            rows = connection.execute(query, params).fetchall()
        return [approval_row(row) for row in rows]

    @staticmethod
    def _approval_matches(row: Any, agent: str | None, goal: str | None) -> bool:
        if agent is None and goal is None:
            return True
        if row["action"] != "agent.run":
            return False
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except ValueError:
            return False
        if not isinstance(payload, dict):
            return False
        return (agent is None or payload.get("agent") == agent) and (
            goal is None or payload.get("goal") == goal
        )

    def approval_is_approved(
        self,
        approval_id: str | None,
        *,
        project: str = "default",
        owner: str = "local",
        agent: str | None = None,
        goal: str | None = None,
    ) -> bool:
        """Non-consuming check. When agent/goal are given the approval must be bound to them."""
        if not approval_id:
            return False
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT status, action, payload_json FROM human_approvals WHERE id = ? AND project = ? AND owner = ?",
                (approval_id, project, owner or "local"),
            ).fetchone()
        return bool(
            row
            and row["status"] == "approved"
            and self._approval_matches(row, agent, goal)
        )

    def consume_approval(
        self,
        approval_id: str | None,
        *,
        project: str = "default",
        owner: str = "local",
        agent: str,
        goal: str,
    ) -> bool:
        """Atomically spend a single-use approval bound to this agent and goal."""
        return self._spend_approval(
            approval_id,
            project=project,
            owner=owner,
            matches=lambda row: self._approval_matches(row, agent, goal),
        )

    def consume_bound_approval(
        self,
        approval_id: str,
        *,
        tool: str,
        arguments: dict[str, Any],
        project: str = "default",
        owner: str = "local",
        action: str = "tool.execute",
        extra: dict[str, Any] | None = None,
    ) -> bool:
        """Spend a single-use ``action`` approval for exactly this tool, these arguments and any ``extra`` binding."""

        def matches(row: Any) -> bool:
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except ValueError:
                return False
            return row["action"] == action and payload == {
                **(extra or {}),
                "tool": tool,
                "arguments": arguments,
            }

        return self._spend_approval(
            approval_id, project=project, owner=owner, matches=matches
        )

    def _spend_approval(
        self,
        approval_id: str | None,
        *,
        project: str,
        owner: str,
        matches: Callable[[Any], bool],
    ) -> bool:
        if not approval_id:
            return False
        owner = owner or "local"
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT status, action, payload_json FROM human_approvals WHERE id = ? AND project = ? AND owner = ?",
                (approval_id, project, owner),
            ).fetchone()
            if row is None or row["status"] != "approved" or not matches(row):
                return False
            cursor = connection.execute(
                "UPDATE human_approvals SET status = 'consumed', resolved_at = ? "
                "WHERE id = ? AND project = ? AND owner = ? AND status = 'approved'",
                (utc_now(), approval_id, project, owner),
            )
            return cursor.rowcount == 1

    def marketplace(self) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM agent_manifests ORDER BY name"
            ).fetchall()
        return [json.loads(row["manifest_json"]) for row in rows]

    def upsert_manifest(self, manifest: dict[str, Any]) -> None:
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO agent_manifests (
                    id, name, description, version, manifest_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest["id"],
                    manifest["name"],
                    manifest["description"],
                    manifest["version"],
                    json.dumps(manifest, sort_keys=True),
                    created_at,
                ),
            )

    def require_permission(
        self, agent_id: str, scope: str, *, project: str, owner: str = "local"
    ) -> None:
        if not self.has_permission(agent_id, scope, project=project, owner=owner):
            raise PermissionDenied(
                f"Agent '{agent_id}' lacks permission '{scope}' for project '{project}'."
            )


def approval_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "requested_by": row["requested_by"],
        "action": row["action"],
        "reason": row["reason"],
        "status": row["status"],
        "payload": json.loads(row["payload_json"]),
        "created_at": row["created_at"],
        "resolved_at": row["resolved_at"],
    }


def agent_job_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "agent": row["agent"],
        "goal": row["goal"],
        "status": row["status"],
        "progress": int(row["progress"]),
        "current_step": row["current_step"],
        "cancel_requested": bool(row["cancel_requested"]),
        "attempt": int(row["attempt"]),
        "retry_of": row["retry_of"],
        "result": json.loads(row["result_json"] or "{}"),
        "error": row["error"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "completed_at": row["completed_at"],
    }
