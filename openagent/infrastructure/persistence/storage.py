"""SQLite-backed local storage."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import weakref
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Iterator
from uuid import uuid4

from openagent.infrastructure.persistence.migrations import MigrationRunner
from openagent.infrastructure.persistence.owner_space import attributed
from openagent.infrastructure.persistence.models import (
    AgentResponse,
    AuditEvent,
    ChatMessage,
    ContextEvent,
    utc_after,
    utc_now,
)
from openagent.infrastructure.util.limits import (
    SQLITE_IDLE_CONNECTIONS_MAX,
    SQLITE_WAL_TRUNCATE_BYTES,
)
from openagent.infrastructure.util.sql import like_escape


_INITIALIZE_LOCKS_GUARD = threading.Lock()
_INITIALIZE_LOCKS: dict[str, threading.Lock] = {}
logger = logging.getLogger(__name__)


def _initialize_lock(path: Path) -> threading.Lock:
    key = str(path.resolve()).casefold()
    with _INITIALIZE_LOCKS_GUARD:
        return _INITIALIZE_LOCKS.setdefault(key, threading.Lock())


class _ReusableConnection(sqlite3.Connection):
    """A connection that can end every statement its last user left open.

    A half-read SELECT keeps a read snapshot, which the next user would inherit.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.generation = 0
        self._cursors: weakref.WeakSet[sqlite3.Cursor] = weakref.WeakSet()

    def cursor(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        cursor = super().cursor(*args, **kwargs)
        self._cursors.add(cursor)
        return cursor

    # The built-in shortcuts bypass cursor() above.
    def execute(self, *args: Any) -> sqlite3.Cursor:
        return self.cursor().execute(*args)

    def executemany(self, *args: Any) -> sqlite3.Cursor:
        return self.cursor().executemany(*args)

    def executescript(self, *args: Any) -> sqlite3.Cursor:
        return self.cursor().executescript(*args)

    def close_cursors(self) -> None:
        for cursor in list(self._cursors):
            cursor.close()
        self._cursors.clear()


def _enable_wal(connection: sqlite3.Connection, timeout: float = 5.0) -> None:
    """Switch to WAL, waiting for other openers.

    SQLite answers this change with "locked" at once, without the busy handler,
    while another connection is writing a database not yet in WAL mode.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


def audit_event_from_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    """Convert the shared audit-event row shape to its public record."""
    return {
        "id": row["id"],
        "actor": row["actor"],
        "action": row["action"],
        "resource": row["resource"],
        "project": row["project"],
        "status": row["status"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
    }


class OpenAgentStore:
    """Durable local storage for context events and agent runs."""

    def __init__(self, data_dir: str | Path, *, initialize: bool = True):
        """``initialize=False`` leaves the database as found: no migration, no writes."""
        path = Path(data_dir).expanduser()
        if path.suffix in {".db", ".sqlite", ".sqlite3"}:
            self.data_dir = path.parent
            self.db_path = path
        else:
            self.data_dir = path
            self.db_path = path / "openagent.sqlite3"
        if initialize:
            self.data_dir.mkdir(parents=True, exist_ok=True)
        # Connection reuse is off unless a long-running owner enables it and
        # later calls close(); otherwise every session closes its connection.
        self._pool_lock = threading.Lock()
        self._idle: list[_ReusableConnection] = []
        self._max_idle = 0
        self._generation = 0
        self._checkpoint_lock = threading.Lock()
        if initialize:
            self.initialize()

    def enable_connection_reuse(
        self, max_idle: int = SQLITE_IDLE_CONNECTIONS_MAX
    ) -> None:
        with self._pool_lock:
            self._max_idle = max(0, max_idle)

    def close_connections(self) -> None:
        """Close idle connections now, and those in use when their session ends."""
        with self._pool_lock:
            self._generation += 1
            idle, self._idle = self._idle, []
        for connection in idle:
            connection.close()

    def close(self) -> None:
        """Stop reusing connections, leaving no handle on the database files."""
        self.enable_connection_reuse(0)
        self.close_connections()

    def connect(self, **options: Any) -> sqlite3.Connection:
        """A new connection that the caller owns and closes."""
        connection = sqlite3.connect(self.db_path, timeout=5.0, **options)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            _enable_wal(connection)
            connection.execute("PRAGMA busy_timeout = 5000")
            connection.execute("PRAGMA synchronous = NORMAL")
        except BaseException as primary:
            # A locked or unreadable database must not leak the half-set-up handle.
            try:
                connection.close()
            except BaseException as cleanup:
                primary.add_note(f"SQLite setup cleanup failed: {cleanup}")
            raise
        return connection

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        connection = self._checkout()
        try:
            yield connection
            connection.commit()
        except BaseException as primary:
            try:
                connection.rollback()
            except BaseException as cleanup:
                primary.add_note(f"SQLite session rollback failed: {cleanup}")
            try:
                connection.close()
            except BaseException as cleanup:
                primary.add_note(f"SQLite session close failed: {cleanup}")
            raise
        else:
            self._checkin(connection)

    def _checkout(self) -> sqlite3.Connection:
        with self._pool_lock:
            if self._idle:
                return self._idle.pop()
            reuse, generation = self._max_idle > 0, self._generation
        if not reuse:
            return self.connect()
        # One session owns a connection at a time, on whichever thread it runs.
        connection = self.connect(check_same_thread=False, factory=_ReusableConnection)
        connection.generation = generation
        return connection

    def _checkin(self, connection: sqlite3.Connection) -> None:
        """Keep a committed connection for the next session, or close it."""
        if isinstance(connection, _ReusableConnection):
            try:
                connection.close_cursors()
                self._truncate_large_wal(connection)
                with self._pool_lock:
                    if (
                        connection.generation == self._generation
                        and len(self._idle) < self._max_idle
                    ):
                        self._idle.append(connection)
                        return
            except (OSError, sqlite3.Error):
                # The transaction has already committed. Discard this handle
                # without reporting the committed operation as a failure.
                logger.exception("Could not return SQLite connection to the pool")
        try:
            connection.close()
        except sqlite3.Error:
            logger.exception("Could not close committed SQLite connection")

    def _truncate_large_wal(self, connection: sqlite3.Connection) -> None:
        try:
            if (
                self.db_path.with_name(self.db_path.name + "-wal").stat().st_size
                <= SQLITE_WAL_TRUNCATE_BYTES
            ):
                return
        except FileNotFoundError:
            return
        if not self._checkpoint_lock.acquire(blocking=False):
            return
        try:
            # Waits (busy_timeout) for current readers; a busy result is retried by a later session.
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        except sqlite3.OperationalError:
            pass  # the session is already committed, so it must not fail now
        finally:
            self._checkpoint_lock.release()

    def initialize(self) -> None:
        with _initialize_lock(self.db_path):
            connection = self.connect()
            try:
                MigrationRunner(connection).run()
            except BaseException as primary:
                try:
                    connection.close()
                except BaseException as cleanup:
                    primary.add_note(f"Migration connection close failed: {cleanup}")
                raise
            else:
                connection.close()

    def migration_status(self) -> dict[str, Any]:
        with self.session() as connection:
            rows = connection.execute(
                "SELECT version, name, checksum, applied_at FROM schema_migrations ORDER BY version"
            ).fetchall()
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        return {
            "current_version": rows[-1]["version"] if rows else 0,
            "migrations": [dict(row) for row in rows],
            "integrity": integrity,
            "database": str(self.db_path),
        }

    def add_event(self, event: ContextEvent) -> dict[str, Any]:
        event = attributed(event)
        with self.session() as connection:
            connection.execute(
                """
                INSERT INTO events (
                    id, type, source, project, title, content, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    event.type,
                    event.source,
                    event.project,
                    event.title,
                    event.content,
                    json.dumps(event.metadata, sort_keys=True),
                    event.created_at,
                ),
            )
        return event.to_record()

    def list_events(
        self,
        limit: int = 50,
        project: str | None = None,
        visible: Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        if project:
            query = "SELECT * FROM events WHERE project = ? ORDER BY created_at DESC"
            params: tuple[Any, ...] = (project,)
        else:
            query = "SELECT * FROM events ORDER BY created_at DESC"
            params = ()
        return self._select_events(query, params, limit, visible)

    def _select_events(
        self,
        query: str,
        params: tuple[Any, ...],
        limit: int,
        visible: Callable[[dict[str, Any]], bool] | None,
    ) -> list[dict[str, Any]]:
        """The newest *limit* events of *query* that *visible* (all, when None) lets through."""
        if visible is None:
            query, params = f"{query} LIMIT ?", (*params, limit)
        events: list[dict[str, Any]] = []
        with self.session() as connection:
            for row in connection.execute(query, params):
                event = self._event_row_to_dict(row)
                if visible is None or visible(event):
                    events.append(event)
                    if len(events) >= limit:
                        break
        return events

    def search_events(
        self,
        query: str,
        limit: int = 20,
        project: str | None = None,
        visible: Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return self.list_events(limit=limit, project=project, visible=visible)

        limit = max(1, min(limit, 100))
        terms = [term for term in query.lower().split() if len(term) >= 3]
        # User text is matched literally: "%" and "_" are not wildcards.
        patterns = [f"%{like_escape(term, lowercase=True)}%" for term in terms] or [
            f"%{like_escape(query, lowercase=True)}%"
        ]
        conditions = " OR ".join(
            "(lower(title) LIKE ? ESCAPE '!' OR lower(content) LIKE ? ESCAPE '!' OR lower(source) LIKE ? ESCAPE '!')"
            for _ in patterns
        )
        condition_params = tuple(pattern for pattern in patterns for _ in range(3))
        if project:
            sql = f"""
                SELECT * FROM events
                WHERE project = ?
                  AND ({conditions})
                ORDER BY created_at DESC
            """
            params: tuple[Any, ...] = (project, *condition_params)
        else:
            sql = f"""
                SELECT * FROM events
                WHERE {conditions}
                ORDER BY created_at DESC
            """
            params = condition_params

        return self._select_events(sql, params, limit, visible)

    def list_conversation_events(
        self,
        conversation_id: str,
        *,
        project: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List context events bound to one already-authorized conversation."""
        safe_limit = max(1, min(int(limit), 100))
        with self.session() as connection:
            rows = connection.execute(
                """SELECT * FROM events WHERE project = ? AND type = 'conversation'
                   AND json_extract(metadata_json, '$.conversation_id') = ?
                   ORDER BY created_at DESC LIMIT ?""",
                (project, conversation_id, safe_limit),
            ).fetchall()
        return [self._event_row_to_dict(row) for row in rows]

    def claim_agent_run_project(self, project: str, owner: str) -> bool:
        """Bind an agent-history namespace without overriding an existing project owner."""
        project = str(project or "").strip()
        owner = str(owner or "").strip()
        if not project or not owner:
            return False
        with self.session() as connection:
            # The only existing project registry is CodeQ's namespace table.
            # When it knows this namespace, it is authoritative: an Agent run
            # cannot claim another user's CodeQ project by submitting its name.
            table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'codebase_projects'"
            ).fetchone()
            if table:
                project_owners = connection.execute(
                    "SELECT DISTINCT owner FROM codebase_projects WHERE project = ?",
                    (project,),
                ).fetchall()
                if project_owners and (
                    len(project_owners) != 1 or str(project_owners[0]["owner"]) != owner
                ):
                    return False
            connection.execute(
                "INSERT OR IGNORE INTO agent_run_projects(project, owner, created_at) VALUES (?, ?, ?)",
                (project, owner, utc_now()),
            )
            row = connection.execute(
                "SELECT owner FROM agent_run_projects WHERE project = ?",
                (project,),
            ).fetchone()
        return row is not None and str(row["owner"]) == owner

    def agent_run_project_is_owned(self, project: str, owner: str) -> bool:
        with self.session() as connection:
            row = connection.execute(
                "SELECT 1 FROM agent_run_projects WHERE project = ? AND owner = ?",
                (str(project or "").strip(), str(owner or "").strip()),
            ).fetchone()
        return row is not None

    def save_agent_run(
        self,
        response: AgentResponse,
        project: str = "default",
        *,
        owner: str | None = None,
    ) -> dict[str, Any]:
        payload = response.to_record()
        persisted_owner = str(owner or "").strip()
        if owner is not None and not self.claim_agent_run_project(
            project, persisted_owner
        ):
            raise PermissionError("project not found")
        with self.session() as connection:
            cursor = connection.execute(
                """
                INSERT INTO agent_runs (agent, goal, response_json, project, created_at, owner)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    response.agent,
                    response.goal,
                    json.dumps(payload, sort_keys=True),
                    project,
                    response.created_at,
                    persisted_owner,
                ),
            )
            run_id = cursor.lastrowid
        return {"id": run_id, "project": project, **payload}

    def list_agent_runs(
        self,
        limit: int = 20,
        project: str | None = None,
        *,
        owner: str | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 100))
        offset = max(0, int(offset))
        conditions: list[str] = []
        params: list[Any] = []
        if project:
            conditions.append("project = ?")
            params.append(project)
        if owner is not None:
            if str(owner) == "local":
                # Single-user compatibility can still read ownerless legacy
                # local rows, without enumerating authenticated users' rows.
                conditions.append("(owner = ? OR owner = '')")
            else:
                conditions.append("owner = ?")
            params.append(owner)
        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"SELECT * FROM agent_runs{where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
        params.extend((limit, offset))
        with self.session() as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._agent_run_row_to_dict(row) for row in rows]

    def count_agent_runs(self, project: str, *, owner: str | None = None) -> int:
        conditions = ["project = ?"]
        params: list[Any] = [project]
        if owner is not None:
            if str(owner) == "local":
                conditions.append("(owner = ? OR owner = '')")
            else:
                conditions.append("owner = ?")
            params.append(owner)
        with self.session() as connection:
            row = connection.execute(
                f"SELECT count(*) FROM agent_runs WHERE {' AND '.join(conditions)}",
                params,
            ).fetchone()
        return int(row[0]) if row else 0

    def create_conversation(
        self,
        title: str,
        *,
        project: str = "default",
        owner: str = "local",
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        conversation_id = conversation_id or ContextEvent(title=title, content=title).id
        title = title.strip() or "New conversation"
        project = project.strip() or "default"
        owner = owner.strip() or "local"
        with self.session() as connection:
            connection.execute(
                """
                INSERT INTO conversations (id, project, owner, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, project, owner, title, now, now),
            )
        return {
            "id": conversation_id,
            "project": project,
            "owner": owner,
            "title": title,
            "created_at": now,
            "updated_at": now,
        }

    def ensure_conversation(
        self,
        conversation_id: str | None,
        *,
        title: str,
        project: str = "default",
        owner: str = "local",
    ) -> dict[str, Any]:
        project = project.strip() or "default"
        owner = owner.strip() or "local"
        if conversation_id:
            existing = self.get_conversation(
                conversation_id, project=project, owner=owner
            )
            if existing:
                return existing
            # Never reuse a caller-supplied ID already owned by another scope.
            with self.session() as connection:
                occupied = connection.execute(
                    "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
                ).fetchone()
            if occupied:
                raise KeyError("Conversation not found")
        return self.create_conversation(
            title, project=project, owner=owner, conversation_id=conversation_id
        )

    def get_conversation(
        self,
        conversation_id: str,
        *,
        project: str | None = None,
        owner: str = "local",
    ) -> dict[str, Any] | None:
        owner = owner.strip() or "local"
        query = "SELECT * FROM conversations WHERE id = ? AND owner = ?"
        params: tuple[Any, ...] = (conversation_id, owner)
        if project is not None:
            query += " AND project = ?"
            params += (project.strip() or "default",)
        with self.session() as connection:
            row = connection.execute(query, params).fetchone()
        return self._conversation_row_to_dict(row) if row else None

    def list_conversations(
        self,
        *,
        project: str | None = None,
        owner: str = "local",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 200))
        owner = owner.strip() or "local"
        if project:
            query = "SELECT * FROM conversations WHERE project = ? AND owner = ? ORDER BY updated_at DESC LIMIT ?"
            params: tuple[Any, ...] = (project, owner, limit)
        else:
            query = "SELECT * FROM conversations WHERE owner = ? ORDER BY updated_at DESC LIMIT ?"
            params = (owner, limit)
        with self.session() as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._conversation_row_to_dict(row) for row in rows]

    def add_chat_message(
        self,
        message: ChatMessage,
        *,
        project: str | None = None,
        owner: str = "local",
    ) -> dict[str, Any]:
        owner = owner.strip() or "local"
        with self.session() as connection:
            conversation_query = (
                "SELECT project FROM conversations WHERE id = ? AND owner = ?"
            )
            conversation_params: tuple[Any, ...] = (message.conversation_id, owner)
            if project is not None:
                conversation_query += " AND project = ?"
                conversation_params += (project.strip() or "default",)
            conversation = connection.execute(
                conversation_query, conversation_params
            ).fetchone()
            if conversation is None:
                raise KeyError("Conversation not found")
            connection.execute(
                """
                INSERT INTO chat_messages (
                    id, conversation_id, role, content, provider, model, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message.id,
                    message.conversation_id,
                    message.role,
                    message.content,
                    message.provider,
                    message.model,
                    json.dumps(message.metadata, sort_keys=True),
                    message.created_at,
                ),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ? AND owner = ? AND project = ?",
                (
                    message.created_at,
                    message.conversation_id,
                    owner,
                    conversation["project"],
                ),
            )
        return message.to_record()

    def list_chat_messages(
        self,
        conversation_id: str,
        *,
        project: str | None = None,
        owner: str = "local",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 5000))
        owner = owner.strip() or "local"
        scope = "" if project is None else " AND c.project = ?"
        params: tuple[Any, ...] = (conversation_id, owner)
        if project is not None:
            params += (project.strip() or "default",)
        params += (limit,)
        with self.session() as connection:
            rows = connection.execute(
                """
                SELECT * FROM (
                    SELECT m.*, m.rowid AS _rowid FROM chat_messages m
                    JOIN conversations c ON c.id = m.conversation_id
                    WHERE m.conversation_id = ? AND c.owner = ?"""
                + scope
                + """
                    ORDER BY m.created_at DESC, m.rowid DESC
                    LIMIT ?
                ) recent
                ORDER BY created_at ASC, _rowid ASC
                """,
                params,
            ).fetchall()
        return [self._chat_message_row_to_dict(row) for row in rows]

    def iter_chat_messages(
        self,
        conversation_id: str,
        *,
        project: str | None = None,
        owner: str = "local",
    ) -> Iterator[dict[str, Any]]:
        """Read a bounded snapshot in chronological pages without retaining a connection."""
        scope = " AND c.project = ?" if project is not None else ""
        args: tuple[Any, ...] = (conversation_id, owner.strip() or "local")
        if project is not None:
            args += (project.strip() or "default",)
        source = (
            """
            FROM chat_messages m JOIN conversations c ON c.id = m.conversation_id
            WHERE m.conversation_id = ? AND c.owner = ?
        """
            + scope
        )
        with self.session() as connection:
            high_water = connection.execute(
                "SELECT MAX(m.rowid) " + source, args
            ).fetchone()[0]
        if high_water is None:
            return
        cursor: tuple[str, int] | None = None
        while True:
            after = (
                " AND (m.created_at > ? OR (m.created_at = ? AND m.rowid > ?))"
                if cursor
                else ""
            )
            params = args + (high_water,)
            if cursor:
                params += (cursor[0], cursor[0], cursor[1])
            with self.session() as connection:
                rows = connection.execute(
                    "SELECT m.*, m.rowid AS _history_rowid "
                    + source
                    + " AND m.rowid <= ?"
                    + after
                    + " ORDER BY m.created_at, m.rowid LIMIT 500",
                    params,
                ).fetchall()
            if not rows:
                return
            cursor = (rows[-1]["created_at"], rows[-1]["_history_rowid"])
            for row in rows:
                yield self._chat_message_row_to_dict(row)

    def add_audit_event(self, event: AuditEvent) -> dict[str, Any]:
        event = attributed(event)
        with self.session() as connection:
            connection.execute(
                """
                INSERT INTO audit_events (
                    id, actor, action, resource, project, status, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    event.actor,
                    event.action,
                    event.resource,
                    event.project,
                    event.status,
                    json.dumps(event.metadata, sort_keys=True),
                    event.created_at,
                ),
            )
        return event.to_record()

    def list_audit_events(
        self,
        *,
        project: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        if project:
            query = "SELECT * FROM audit_events WHERE project = ? ORDER BY created_at DESC LIMIT ?"
            params: tuple[Any, ...] = (project, limit)
        else:
            query = "SELECT * FROM audit_events ORDER BY created_at DESC LIMIT ?"
            params = (limit,)
        with self.session() as connection:
            rows = connection.execute(query, params).fetchall()
        return [audit_event_from_row(row) for row in rows]

    def create_workflow(
        self,
        name: str,
        steps: list[dict[str, Any]],
        *,
        project: str = "default",
        description: str = "",
        trigger_type: str = "manual",
        workflow_id: str | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        now = utc_now()
        workflow_id = (
            workflow_id or ContextEvent(title=name, content=description or name).id
        )
        with self.session() as connection:
            connection.execute(
                """
                INSERT INTO workflows (
                    id, project, name, description, trigger_type, steps_json,
                    enabled, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workflow_id,
                    project.strip() or "default",
                    name.strip() or "Untitled workflow",
                    description.strip(),
                    trigger_type.strip() or "manual",
                    json.dumps(steps, sort_keys=True),
                    1 if enabled else 0,
                    now,
                    now,
                ),
            )
        return {
            "id": workflow_id,
            "project": project.strip() or "default",
            "name": name.strip() or "Untitled workflow",
            "description": description.strip(),
            "trigger_type": trigger_type.strip() or "manual",
            "steps": steps,
            "enabled": enabled,
            "created_at": now,
            "updated_at": now,
        }

    def get_workflow(self, workflow_id: str) -> dict[str, Any] | None:
        with self.session() as connection:
            row = connection.execute(
                "SELECT * FROM workflows WHERE id = ?", (workflow_id,)
            ).fetchone()
        return self._workflow_row_to_dict(row) if row else None

    def update_workflow(
        self,
        workflow_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        trigger_type: str | None = None,
        steps: list[dict[str, Any]] | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        current = self.get_workflow(workflow_id)
        if current is None:
            raise KeyError(workflow_id)
        # Write only the supplied fields, so a concurrent change to another
        # field is not overwritten with the value read above.
        changes: dict[str, Any] = {"updated_at": utc_now()}
        if name is not None and name.strip():
            changes["name"] = name.strip()
        if description is not None:
            changes["description"] = description.strip()
        if trigger_type is not None:
            changes["trigger_type"] = trigger_type.strip() or "manual"
        if steps is not None:
            changes["steps_json"] = json.dumps(steps, sort_keys=True)
        if enabled is not None:
            changes["enabled"] = 1 if enabled else 0
        assignments = ", ".join(f"{column} = ?" for column in changes)
        with self.session() as connection:
            updated = connection.execute(
                f"UPDATE workflows SET {assignments} WHERE id = ?",
                (*changes.values(), workflow_id),
            )
            if not updated.rowcount:
                raise KeyError(workflow_id)
            row = connection.execute(
                "SELECT * FROM workflows WHERE id = ?", (workflow_id,)
            ).fetchone()
        return self._workflow_row_to_dict(row)

    def delete_workflow(self, workflow_id: str) -> bool:
        with self.session() as connection:
            exists = connection.execute(
                "SELECT 1 FROM workflows WHERE id = ?", (workflow_id,)
            ).fetchone()
            if exists is None:
                return False
            connection.execute(
                "DELETE FROM workflow_runs WHERE workflow_id = ?", (workflow_id,)
            )
            connection.execute(
                "DELETE FROM workflow_triggers WHERE workflow_id = ?", (workflow_id,)
            )
            connection.execute(
                "DELETE FROM workflow_layouts WHERE workflow_id = ?", (workflow_id,)
            )
            connection.execute(
                "DELETE FROM workflow_rollback_records WHERE workflow_id = ?",
                (workflow_id,),
            )
            connection.execute("DELETE FROM workflows WHERE id = ?", (workflow_id,))
        return True

    def list_workflows(
        self,
        *,
        project: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        if project:
            query = "SELECT * FROM workflows WHERE project = ? ORDER BY updated_at DESC LIMIT ?"
            params: tuple[Any, ...] = (project, limit)
        else:
            query = "SELECT * FROM workflows ORDER BY updated_at DESC LIMIT ?"
            params = (limit,)
        with self.session() as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._workflow_row_to_dict(row) for row in rows]

    def save_workflow_run(
        self,
        workflow_id: str,
        *,
        project: str,
        status: str,
        result: dict[str, Any],
        run_id: str | None = None,
        terminal_event: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        run_id = run_id or ContextEvent(title=workflow_id, content=status).id
        with self.session() as connection:
            cursor = connection.execute(
                """
                INSERT INTO workflow_runs (
                    id, workflow_id, project, status, result_json, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    result_json = excluded.result_json,
                    completed_at = excluded.completed_at
                WHERE workflow_runs.project = excluded.project
                  AND workflow_runs.workflow_id = excluded.workflow_id
                """,
                (
                    run_id,
                    workflow_id,
                    project,
                    status,
                    json.dumps(result, sort_keys=True),
                    now,
                    now,
                ),
            )
            if cursor.rowcount == 0:
                # The id belongs to another project's (or workflow's) run: never overwrite it.
                raise KeyError("Workflow run not found.")
            row = connection.execute(
                "SELECT created_at FROM workflow_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if terminal_event is not None:
                self.append_workflow_run_event(
                    run_id,
                    project=project,
                    event_type=str(terminal_event["event_type"]),
                    status=status,
                    data=terminal_event.get("data"),
                    _connection=connection,
                )
        return {
            "id": run_id,
            "workflow_id": workflow_id,
            "project": project,
            "status": status,
            "result": result,
            "created_at": str(row["created_at"]) if row else now,
            "completed_at": now,
        }

    def begin_workflow_run(self, workflow_id: str, *, project: str) -> dict[str, Any]:
        """Persist a running workflow before its first step so events are durable as they happen."""
        run_id = uuid4().hex
        now = utc_now()
        result = {"steps": [], "dry_run": False}
        with self.session() as connection:
            connection.execute(
                """INSERT INTO workflow_runs
                   (id, workflow_id, project, status, result_json, created_at, completed_at)
                   VALUES (?, ?, ?, 'running', ?, ?, '')""",
                (run_id, workflow_id, project, json.dumps(result, sort_keys=True), now),
            )
        return {
            "id": run_id,
            "workflow_id": workflow_id,
            "project": project,
            "status": "running",
            "result": result,
            "created_at": now,
            "completed_at": "",
        }

    def append_workflow_run_event(
        self,
        run_id: str,
        *,
        project: str,
        event_type: str,
        status: str,
        data: dict[str, Any] | None = None,
        _connection: Any = None,
    ) -> dict[str, Any]:
        """Append a durable, ordered transition; return its stable cursor ID."""
        event_id = uuid4().hex
        created_at = utc_now()
        session = self.session() if _connection is None else nullcontext(_connection)
        with session as connection:
            # Serialize sequence allocation between concurrent appenders.
            if _connection is None:
                connection.execute("BEGIN IMMEDIATE")
            run = connection.execute(
                "SELECT project FROM workflow_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if run is None or str(run["project"]) != project:
                raise KeyError("Workflow run not found.")
            sequence = int(
                connection.execute(
                    "SELECT COALESCE(MAX(sequence), 0) + 1 FROM workflow_run_events WHERE run_id = ?",
                    (run_id,),
                ).fetchone()[0]
            )
            payload = data or {}
            connection.execute(
                """INSERT INTO workflow_run_events
                   (id, run_id, sequence, project, event_type, status, data_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event_id,
                    run_id,
                    sequence,
                    project,
                    event_type,
                    status,
                    json.dumps(payload, sort_keys=True),
                    created_at,
                ),
            )
        return {
            "id": event_id,
            "run_id": run_id,
            "sequence": sequence,
            "project": project,
            "event_type": event_type,
            "status": status,
            "data": payload,
            "timestamp": created_at,
        }

    def list_workflow_runs(
        self,
        *,
        project: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        if project:
            query = "SELECT * FROM workflow_runs WHERE project = ? ORDER BY created_at DESC LIMIT ?"
            params: tuple[Any, ...] = (project, limit)
        else:
            query = "SELECT * FROM workflow_runs ORDER BY created_at DESC LIMIT ?"
            params = (limit,)
        with self.session() as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._workflow_run_row_to_dict(row) for row in rows]

    def get_workflow_run_status(
        self, run_id: str, *, project: str | None = None
    ) -> str:
        """Return a workflow run's status; KeyError when it is absent or in another project."""
        with self.session() as connection:
            run = connection.execute(
                "SELECT status, project FROM workflow_runs WHERE id = ?", (run_id,)
            ).fetchone()
        if run is None or (project is not None and run["project"] != project):
            raise KeyError("Workflow run not found.")
        return str(run["status"])

    def get_workflow_run_events(
        self,
        run_id: str,
        *,
        after: str = "",
        limit: int = 100,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Read durable execution events after an event-ID cursor.

        Args:
            run_id: The workflow run ID
            after: Cursor ID to retrieve events after (pagination)
            limit: Maximum number of events to return (1-500)

        Returns:
            Dict with "events", "next", and "cursor" keys
        """
        limit = max(1, min(int(limit), 500))

        with self.session() as connection:
            # Verify run exists and apply the project boundary before reading events.
            run = connection.execute(
                "SELECT * FROM workflow_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if not run or (project is not None and run["project"] != project):
                raise KeyError("Workflow run not found.")

            if after:
                cursor_row = connection.execute(
                    "SELECT sequence FROM workflow_run_events WHERE id = ? AND run_id = ?",
                    (after, run_id),
                ).fetchone()
                # The old snapshot endpoint used the run ID as its only cursor.
                # Keep that cursor valid while new clients use stable event IDs.
                after_sequence = (
                    int(cursor_row["sequence"])
                    if cursor_row
                    else (0 if after == run_id else -1)
                )
            else:
                after_sequence = 0
            if after_sequence < 0:
                return {"events": [], "cursor": after, "next": None, "has_more": False}
            rows = connection.execute(
                """SELECT id, run_id, sequence, project, event_type, status, data_json, created_at
                   FROM workflow_run_events WHERE run_id = ? AND project = ? AND sequence > ?
                   ORDER BY sequence ASC LIMIT ?""",
                (run_id, str(run["project"]), after_sequence, limit + 1),
            ).fetchall()
            has_more = len(rows) > limit
            page = rows[:limit]
            events = [
                {
                    "id": str(row["id"]),
                    "run_id": str(row["run_id"]),
                    "sequence": int(row["sequence"]),
                    "project": str(row["project"]),
                    "event_type": str(row["event_type"]),
                    "status": str(row["status"]),
                    "timestamp": str(row["created_at"]),
                    "data": json.loads(row["data_json"]),
                }
                for row in page
            ]

        next_cursor = events[-1]["id"] if events and has_more else None
        cursor = events[-1]["id"] if events else after
        return {
            "events": events,
            "cursor": cursor,
            "next": next_cursor,
            "has_more": has_more,
        }

    def enqueue_job(
        self,
        job_type: str,
        payload: dict[str, Any] | None = None,
        *,
        project: str = "default",
        priority: int = 0,
        run_after: str | None = None,
        max_attempts: int = 3,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        job_id = (
            job_id
            or ContextEvent(
                title=job_type, content=json.dumps(payload or {}, sort_keys=True)
            ).id
        )
        normalized_type = job_type.strip()
        if not normalized_type:
            raise ValueError("job_type is required.")
        with self.session() as connection:
            connection.execute(
                """
                INSERT INTO job_queue (
                    id, project, job_type, payload_json, state, priority, attempts,
                    max_attempts, run_after, progress, progress_message, result_json,
                    last_error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    project.strip() or "default",
                    normalized_type,
                    json.dumps(payload or {}, sort_keys=True),
                    "queued",
                    int(priority),
                    0,
                    max(1, int(max_attempts)),
                    run_after or now,
                    0,
                    "Queued.",
                    "{}",
                    "",
                    now,
                    now,
                ),
            )
        return self.get_job(job_id) or {}

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.session() as connection:
            row = connection.execute(
                "SELECT * FROM job_queue WHERE id = ?", (job_id,)
            ).fetchone()
            lock = connection.execute(
                "SELECT * FROM job_locks WHERE job_id = ?", (job_id,)
            ).fetchone()
            attempts = connection.execute(
                "SELECT * FROM job_attempts WHERE job_id = ? ORDER BY started_at DESC",
                (job_id,),
            ).fetchall()
        if row is None:
            return None
        return self._job_row_to_dict(row, lock=lock, attempts=attempts)

    def list_jobs(
        self,
        *,
        project: str | None = None,
        state: str = "",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        clauses = []
        params: list[Any] = []
        if project:
            clauses.append("project = ?")
            params.append(project)
        if state:
            clauses.append("state = ?")
            params.append(state)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM job_queue {where} ORDER BY updated_at DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
            locks = {}
            if rows:
                placeholders = ",".join("?" for _ in rows)
                locks = {
                    row["job_id"]: row
                    for row in connection.execute(
                        f"SELECT * FROM job_locks WHERE job_id IN ({placeholders})",
                        tuple(row["id"] for row in rows),
                    ).fetchall()
                }
        return [self._job_row_to_dict(row, lock=locks.get(row["id"])) for row in rows]

    def worker_status(self, *, project: str | None = None) -> dict[str, Any]:
        clauses = []
        params: list[Any] = []
        if project:
            clauses.append("project = ?")
            params.append(project)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.session() as connection:
            counts = {
                row["state"]: row["count"]
                for row in connection.execute(
                    f"SELECT state, count(*) AS count FROM job_queue {where} GROUP BY state",
                    params,
                ).fetchall()
            }
            if project:
                active_leases = connection.execute(
                    """SELECT count(*) FROM job_locks l
                       JOIN job_queue j ON j.id = l.job_id
                       WHERE l.lease_until > ? AND j.project = ?""",
                    (utc_now(), project),
                ).fetchone()[0]
            else:
                active_leases = connection.execute(
                    "SELECT count(*) FROM job_locks WHERE lease_until > ?",
                    (utc_now(),),
                ).fetchone()[0]
            dead_letters = connection.execute(
                f"SELECT count(*) FROM job_dead_letters {where}",
                params,
            ).fetchone()[0]
        return {
            "status": "ok",
            "project": project or "all",
            "queue_depth": sum(
                counts.get(state, 0) for state in ("queued", "retrying")
            ),
            "active_leases": active_leases,
            "dead_letters": dead_letters,
            "states": counts,
            "privacy_boundary": "Worker jobs, leases, attempts, and dead letters are stored in the local OpenAgent SQLite database.",
            "checked_at": utc_now(),
        }

    def lease_job(
        self, worker_id: str, *, lease_seconds: int = 300, job_type: str = ""
    ) -> dict[str, Any] | None:
        now = utc_now()
        lease_until = utc_after(max(5, int(lease_seconds)))
        worker_id = worker_id.strip() or "openagent-worker"
        with self.session() as connection:
            # Take the write lock before reading, so two workers cannot select
            # and lease the same queued job.
            connection.execute("BEGIN IMMEDIATE")
            expired = connection.execute(
                "SELECT job_id FROM job_locks WHERE lease_until <= ? ORDER BY lease_until LIMIT 500",
                (now,),
            ).fetchall()
            expired_ids = [row["job_id"] for row in expired]
            if expired_ids:
                placeholders = ",".join("?" for _ in expired_ids)
                # Close the attempt owned by the expired lease before a
                # replacement worker creates another running attempt. Without
                # this, completing the retry marks the abandoned attempt as
                # completed too.
                connection.execute(
                    f"UPDATE job_attempts SET state = 'failed', finished_at = ?, error = 'lease expired' "
                    f"WHERE job_id IN ({placeholders}) AND state = 'running'",
                    (now, *expired_ids),
                )
                # A lease that expires after the last allowed attempt must not
                # run again: dead-letter it instead of retrying forever.
                exhausted = connection.execute(
                    f"""
                    SELECT * FROM job_queue
                    WHERE id IN ({placeholders}) AND state = 'running' AND attempts >= max_attempts
                    """,
                    tuple(expired_ids),
                ).fetchall()
                for dead in exhausted:
                    connection.execute(
                        """
                        UPDATE job_queue
                        SET state = 'dead_lettered', updated_at = ?, completed_at = ?,
                            progress_message = 'Moved to dead letters after max attempts.',
                            last_error = CASE WHEN last_error = '' THEN 'lease expired' ELSE last_error END
                        WHERE id = ?
                        """,
                        (now, now, dead["id"]),
                    )
                    connection.execute(
                        """
                        INSERT INTO job_dead_letters (
                            id, job_id, project, job_type, payload_json, error, attempts, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ContextEvent(
                                title=f"dead:{dead['id']}", content="lease expired"
                            ).id,
                            dead["id"],
                            dead["project"],
                            dead["job_type"],
                            dead["payload_json"],
                            "lease expired",
                            int(dead["attempts"]),
                            now,
                        ),
                    )
                connection.execute(
                    f"""
                    UPDATE job_queue
                    SET state = 'retrying',
                        updated_at = ?,
                        progress_message = 'Lease expired; job is available for retry.',
                        last_error = CASE WHEN last_error = '' THEN 'lease expired' ELSE last_error END
                    WHERE id IN ({placeholders}) AND state = 'running'
                    """,
                    (now, *expired_ids),
                )
                connection.execute(
                    f"DELETE FROM job_locks WHERE job_id IN ({placeholders})",
                    tuple(expired_ids),
                )
            row = connection.execute(
                """
                SELECT * FROM job_queue
                WHERE state IN ('queued', 'retrying')
                  AND run_after <= ?
                  AND (? = '' OR job_type = ?)
                ORDER BY priority DESC, created_at ASC
                LIMIT 1
                """,
                (now, job_type, job_type),
            ).fetchone()
            if row is None:
                return None
            attempt_id = ContextEvent(
                title=f"attempt:{row['id']}", content=worker_id
            ).id
            connection.execute(
                """
                UPDATE job_queue
                SET state = 'running',
                    attempts = attempts + 1,
                    progress = CASE WHEN progress < 5 THEN 5 ELSE progress END,
                    progress_message = 'Worker lease acquired.',
                    updated_at = ?,
                    last_error = ''
                WHERE id = ?
                """,
                (now, row["id"]),
            )
            connection.execute(
                """
                INSERT INTO job_attempts (id, job_id, worker_id, state, started_at)
                VALUES (?, ?, ?, 'running', ?)
                """,
                (attempt_id, row["id"], worker_id, now),
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO job_locks (
                    job_id, worker_id, lease_until, acquired_at, heartbeat_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (row["id"], worker_id, lease_until, now, now),
            )
            locked = connection.execute(
                "SELECT * FROM job_queue WHERE id = ?", (row["id"],)
            ).fetchone()
            lock = connection.execute(
                "SELECT * FROM job_locks WHERE job_id = ?", (row["id"],)
            ).fetchone()
        job = self._job_row_to_dict(locked, lock=lock)
        job["attempt_id"] = attempt_id
        return job

    def heartbeat_job(
        self, job_id: str, worker_id: str, *, lease_seconds: int = 300
    ) -> dict[str, Any] | None:
        now = utc_now()
        lease_until = utc_after(max(5, int(lease_seconds)))
        with self.session() as connection:
            updated = connection.execute(
                """
                UPDATE job_locks
                SET lease_until = ?, heartbeat_at = ?
                WHERE job_id = ? AND worker_id = ? AND lease_until > ?
                  AND EXISTS (SELECT 1 FROM job_queue
                              WHERE job_queue.id = job_locks.job_id AND state = 'running')
                """,
                (lease_until, now, job_id, worker_id, now),
            ).rowcount
        return self.get_job(job_id) if updated else None

    def update_job_progress(
        self,
        job_id: str,
        *,
        progress: int,
        message: str = "",
        worker_id: str | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now()
        holder_sql = ""
        holder_args: tuple[Any, ...] = ()
        if worker_id is not None:
            holder_sql = (
                " AND state = 'running' AND EXISTS (SELECT 1 FROM job_locks "
                "WHERE job_locks.job_id = job_queue.id AND job_locks.worker_id = ? "
                "AND job_locks.lease_until > ?)"
            )
            holder_args = (worker_id.strip() or "openagent-worker", now)
        with self.session() as connection:
            connection.execute(
                """
                UPDATE job_queue
                SET progress = ?, progress_message = ?, updated_at = ?
                WHERE id = ? AND state IN ('queued', 'retrying', 'running')
                """
                + holder_sql,
                (
                    max(0, min(100, int(progress))),
                    message.strip(),
                    now,
                    job_id,
                    *holder_args,
                ),
            )
        return self.get_job(job_id)

    def complete_job(
        self,
        job_id: str,
        result: dict[str, Any] | None = None,
        *,
        worker_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Complete a running job. With ``worker_id`` only the live lease holder may."""
        now = utc_now()
        result_json = json.dumps(result or {}, sort_keys=True)
        holder_sql = ""
        holder_args: tuple[Any, ...] = ()
        if worker_id is not None:
            holder_sql = (
                " AND EXISTS (SELECT 1 FROM job_locks "
                "WHERE job_locks.job_id = job_queue.id AND job_locks.worker_id = ? "
                "AND job_locks.lease_until > ?)"
            )
            holder_args = (worker_id.strip() or "openagent-worker", now)
        with self.session() as connection:
            updated = connection.execute(
                """
                UPDATE job_queue
                SET state = 'completed',
                    progress = 100,
                    progress_message = 'Completed.',
                    result_json = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ? AND state = 'running'"""
                + holder_sql,
                (result_json, now, now, job_id, *holder_args),
            )
            if not updated.rowcount:
                current = self.get_job(job_id)
                return (
                    {**current, "_worker_settled": False}
                    if current is not None and worker_id is not None
                    else current
                )
            connection.execute(
                """
                UPDATE job_attempts
                SET state = 'completed', finished_at = ?, result_json = ?
                WHERE job_id = ? AND state = 'running'
                """,
                (now, result_json, job_id),
            )
            connection.execute("DELETE FROM job_locks WHERE job_id = ?", (job_id,))
        current = self.get_job(job_id)
        return (
            {**current, "_worker_settled": True}
            if current is not None and worker_id is not None
            else current
        )

    def fail_job(
        self,
        job_id: str,
        error: str,
        *,
        retry_delay_seconds: int = 30,
        worker_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Fail a running job. With ``worker_id`` only the live lease holder may."""
        now = utc_now()
        with self.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM job_queue WHERE id = ?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            if worker_id is not None:
                holder = connection.execute(
                    "SELECT 1 FROM job_locks WHERE job_id = ? AND worker_id = ? AND lease_until > ?",
                    (job_id, worker_id.strip() or "openagent-worker", now),
                ).fetchone()
                if holder is None:
                    # Lease lost (expired and re-leased, or settled): not ours to fail.
                    current = self.get_job(job_id)
                    return (
                        {**current, "_worker_settled": False}
                        if current is not None
                        else None
                    )
            if row["state"] != "running":
                # A job cancelled or already settled while its handler ran must
                # not be put back into the queue by that handler's failure.
                current = self.get_job(job_id)
                return (
                    {**current, "_worker_settled": False}
                    if current is not None and worker_id is not None
                    else current
                )
            attempts = int(row["attempts"])
            max_attempts = int(row["max_attempts"])
            if attempts >= max_attempts:
                state = "dead_lettered"
                run_after = row["run_after"]
                completed_at = now
                progress_message = "Moved to dead letters after max attempts."
            else:
                state = "retrying"
                run_after = utc_after(max(1, int(retry_delay_seconds)))
                completed_at = ""
                progress_message = f"Retry scheduled after failure: {error}"
            connection.execute(
                """
                UPDATE job_queue
                SET state = ?,
                    run_after = ?,
                    progress_message = ?,
                    last_error = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (state, run_after, progress_message, error, now, completed_at, job_id),
            )
            connection.execute(
                """
                UPDATE job_attempts
                SET state = 'failed', finished_at = ?, error = ?
                WHERE job_id = ? AND state = 'running'
                """,
                (now, error, job_id),
            )
            connection.execute("DELETE FROM job_locks WHERE job_id = ?", (job_id,))
            if state == "dead_lettered":
                dead_letter_id = ContextEvent(title=f"dead:{job_id}", content=error).id
                connection.execute(
                    """
                    INSERT INTO job_dead_letters (
                        id, job_id, project, job_type, payload_json, error, attempts, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dead_letter_id,
                        job_id,
                        row["project"],
                        row["job_type"],
                        row["payload_json"],
                        error,
                        attempts,
                        now,
                    ),
                )
        current = self.get_job(job_id)
        return (
            {**current, "_worker_settled": True}
            if current is not None and worker_id is not None
            else current
        )

    def cancel_job(
        self, job_id: str, *, reason: str = "cancelled"
    ) -> dict[str, Any] | None:
        now = utc_now()
        with self.session() as connection:
            updated = connection.execute(
                """
                UPDATE job_queue
                SET state = 'cancelled',
                    progress = 100,
                    progress_message = ?,
                    updated_at = ?,
                    cancelled_at = ?
                WHERE id = ? AND state NOT IN ('completed', 'dead_lettered')
                """,
                (reason, now, now, job_id),
            )
            if updated.rowcount:
                connection.execute(
                    """
                    UPDATE job_attempts
                    SET state = 'cancelled', finished_at = ?, error = ?
                    WHERE job_id = ? AND state = 'running'
                    """,
                    (now, reason, job_id),
                )
                connection.execute("DELETE FROM job_locks WHERE job_id = ?", (job_id,))
        return self.get_job(job_id)

    def retry_job(self, job_id: str) -> dict[str, Any] | None:
        now = utc_now()
        with self.session() as connection:
            updated = connection.execute(
                """
                UPDATE job_queue
                SET state = 'queued',
                    run_after = ?,
                    progress = 0,
                    progress_message = 'Retry requested.',
                    last_error = '',
                    updated_at = ?,
                    completed_at = '',
                    cancelled_at = ''
                WHERE id = ? AND state IN ('failed', 'dead_lettered', 'cancelled', 'retrying')
                """,
                (now, now, job_id),
            )
            if updated.rowcount:
                connection.execute("DELETE FROM job_locks WHERE job_id = ?", (job_id,))
        return self.get_job(job_id)

    def list_dead_letter_jobs(
        self,
        *,
        project: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 500))
        if project:
            query = "SELECT * FROM job_dead_letters WHERE project = ? ORDER BY created_at DESC LIMIT ?"
            params: tuple[Any, ...] = (project, limit)
        else:
            query = "SELECT * FROM job_dead_letters ORDER BY created_at DESC LIMIT ?"
            params = (limit,)
        with self.session() as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._dead_letter_row_to_dict(row) for row in rows]

    def health(self) -> dict[str, Any]:
        with self.session() as connection:
            event_count = connection.execute("SELECT count(*) FROM events").fetchone()[
                0
            ]
            run_count = connection.execute(
                "SELECT count(*) FROM agent_runs"
            ).fetchone()[0]
            conversation_count = connection.execute(
                "SELECT count(*) FROM conversations"
            ).fetchone()[0]
            workflow_count = connection.execute(
                "SELECT count(*) FROM workflows"
            ).fetchone()[0]
            audit_count = connection.execute(
                "SELECT count(*) FROM audit_events"
            ).fetchone()[0]
        return {
            "status": "ok",
            "database": str(self.db_path),
            "event_count": event_count,
            "agent_run_count": run_count,
            "conversation_count": conversation_count,
            "workflow_count": workflow_count,
            "audit_event_count": audit_count,
            "checked_at": utc_now(),
        }

    @staticmethod
    def _event_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "type": row["type"],
            "source": row["source"],
            "project": row["project"],
            "title": row["title"],
            "content": row["content"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }

    @staticmethod
    def _agent_run_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        payload = json.loads(row["response_json"])
        return {
            "id": row["id"],
            "project": row["project"],
            **payload,
        }

    @staticmethod
    def _conversation_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "project": row["project"],
            "owner": row["owner"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _chat_message_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "role": row["role"],
            "content": row["content"],
            "provider": row["provider"],
            "model": row["model"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }

    @staticmethod
    def _workflow_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "project": row["project"],
            "name": row["name"],
            "description": row["description"],
            "trigger_type": row["trigger_type"],
            "steps": json.loads(row["steps_json"]),
            "enabled": bool(row["enabled"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _workflow_run_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "workflow_id": row["workflow_id"],
            "project": row["project"],
            "status": row["status"],
            "result": json.loads(row["result_json"]),
            "created_at": row["created_at"],
            "completed_at": row["completed_at"],
        }

    @staticmethod
    def _job_row_to_dict(
        row: sqlite3.Row,
        *,
        lock: sqlite3.Row | None = None,
        attempts: list[sqlite3.Row] | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "id": row["id"],
            "project": row["project"],
            "job_type": row["job_type"],
            "payload": json.loads(row["payload_json"] or "{}"),
            "state": row["state"],
            "priority": row["priority"],
            "attempts": row["attempts"],
            "max_attempts": row["max_attempts"],
            "run_after": row["run_after"],
            "progress": row["progress"],
            "progress_message": row["progress_message"],
            "result": json.loads(row["result_json"] or "{}"),
            "last_error": row["last_error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "completed_at": row["completed_at"],
            "cancelled_at": row["cancelled_at"],
        }
        if lock is not None:
            record["lease"] = {
                "worker_id": lock["worker_id"],
                "lease_until": lock["lease_until"],
                "acquired_at": lock["acquired_at"],
                "heartbeat_at": lock["heartbeat_at"],
            }
        else:
            record["lease"] = None
        if attempts is not None:
            record["attempt_records"] = [
                OpenAgentStore._attempt_row_to_dict(attempt) for attempt in attempts
            ]
        return record

    @staticmethod
    def _attempt_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "job_id": row["job_id"],
            "worker_id": row["worker_id"],
            "state": row["state"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "error": row["error"],
            "result": json.loads(row["result_json"] or "{}"),
        }

    @staticmethod
    def _dead_letter_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "job_id": row["job_id"],
            "project": row["project"],
            "job_type": row["job_type"],
            "payload": json.loads(row["payload_json"] or "{}"),
            "error": row["error"],
            "attempts": row["attempts"],
            "created_at": row["created_at"],
        }
