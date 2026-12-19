"""One managed preview process per CodeQ project, with a durable lifecycle.

A preview is a local dev server started from the project's workspace on the
owner's explicit request. This module owns the rules around it:

* one preview per project and owner: starting another stops the first;
* it stops when the owner stops it, when it has been idle too long, when the
  application closes, or when the application finds it left over after a crash;
* its state survives a page reload and an application restart, so the UI shows
  what is actually running instead of what the browser remembers.

The process itself is run by :class:`SandboxManager`; this class only records and
enforces the lifecycle.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit
from uuid import uuid4

from ...infrastructure.persistence.models import utc_now
from .preview_relay import MAX_PORTS

LOG = logging.getLogger(__name__)
IDLE_LIMIT_SECONDS = 30 * 60
SWEEP_SECONDS = 60.0

STOP_REASONS = {
    "user": "Stopped by you.",
    "project_closed": "Stopped when you left the project.",
    "replaced": "Stopped because a new preview was started for this project.",
    "idle": "Stopped after 30 minutes without use.",
    "app_closed": "Stopped when the application closed.",
    "interrupted": "The application closed before this preview was stopped; it was cleaned up at the next start.",
    "exited": "The preview process exited.",
}
_URL = re.compile(
    r"(https?://)(localhost|127\.0\.0\.1|\[::1\]|0\.0\.0\.0|\[::\]):(\d{1,5})(?!\d)((?:/[^\s)\"'<>]*)?)",
    re.IGNORECASE,
)
# A server listening on every address often prints only that; this computer's own opens it.
_EVERY_ADDRESS = {"0.0.0.0": "127.0.0.1", "[::]": "[::1]"}
_COLOUR = re.compile(r"\x1b\[[0-9;]*m")


def plain_text(output: str) -> str:
    """``output`` without terminal colour codes, which development servers put inside addresses."""
    return _COLOUR.sub("", output)


def reported_urls(*streams: str) -> list[str]:
    """One loopback address for each port the output reports, at most the relay's port limit.

    Addresses naming this computer come first; one printed only as "every address"
    (0.0.0.0, [::]) is rewritten to loopback. A port number still being written (at
    the very end of the output) is not read.
    """
    named: dict[int, str] = {}
    every: dict[int, str] = {}
    for stream in streams:
        text = plain_text(str(stream or ""))
        for match in _URL.finditer(text):
            scheme, host, number, path = match.groups()
            port = int(number)
            if not 0 < port < 65536 or (match.end() == len(text) and not path):
                continue
            loopback = _EVERY_ADDRESS.get(host)
            url = f"{scheme}{loopback or host}:{port}{path.rstrip('.,;')}"
            (every if loopback else named).setdefault(port, url)
    for port, url in every.items():
        named.setdefault(port, url)
    return list(named.values())[:MAX_PORTS]


class PreviewSessions:
    def __init__(self, store: Any, sandboxes: Any) -> None:
        self.store = store
        self.sandboxes = sandboxes
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._sweeper: threading.Thread | None = None
        with self.store.session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS codebase_preview_sessions (
                    id TEXT PRIMARY KEY,
                    codebase_project_id TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    process_id TEXT NOT NULL,
                    command_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    last_used REAL NOT NULL,
                    stopped_at TEXT NOT NULL DEFAULT '',
                    stop_reason TEXT NOT NULL DEFAULT '',
                    exit_code INTEGER,
                    network TEXT NOT NULL DEFAULT 'guarded',
                    UNIQUE (codebase_project_id, owner)
                );
                """
            )
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(codebase_preview_sessions)"
                )
            }
            if "network" not in columns:
                connection.execute(
                    "ALTER TABLE codebase_preview_sessions ADD COLUMN network TEXT NOT NULL DEFAULT 'guarded'"
                )

    # ── reading ───────────────────────────────────────────────────────────────
    def state(
        self, project_id: str, owner: str, *, touch: bool = True
    ) -> dict[str, Any] | None:
        """The project's current preview, refreshed from the real process; None if never started."""
        with self._lock:
            row = self._row(project_id, owner)
            if row is None:
                return None
            if row["status"] == "running":
                live = self._live(row)
                if live is None or live.get("status") != "running":
                    self._finish_exited(row)
                    row = self._row(project_id, owner)
                elif touch:
                    self._touch(row["id"])
            return self._public(row)

    def logs(
        self, project_id: str, owner: str, *, limit: int = 20_000
    ) -> dict[str, Any]:
        with self._lock:
            row = self._row(project_id, owner)
            if row is None:
                raise KeyError("preview not found")
            if row["status"] == "running":
                self._touch(row["id"])
            try:
                logs = self.sandboxes.process_logs(
                    row["workspace_id"], row["process_id"], limit=limit
                )
            except KeyError:
                logs = {"stdout": "", "stderr": ""}
            return {
                "stdout": str(logs.get("stdout", "")),
                "stderr": str(logs.get("stderr", "")),
            }

    # ── lifecycle ─────────────────────────────────────────────────────────────
    def start(
        self,
        project_id: str,
        owner: str,
        workspace_id: str,
        command: list[str],
        launch: Callable[[], dict[str, Any]],
        *,
        network: str = "guarded",
    ) -> dict[str, Any]:
        """Stop this project's earlier preview, run ``launch`` and record the new session.

        ``launch`` starts the managed process and returns its status (with ``id``); it is
        called only after the earlier preview is stopped, so two never run together.
        """
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("Preview sessions are closed.")
            earlier = self._row(project_id, owner)
            if earlier is not None and earlier["status"] == "running":
                self._stop_row(earlier, "replaced")
            process = launch()
            process_id = str(process.get("id", ""))
            if not process_id:
                raise ValueError(
                    "The backend did not return a managed process for the preview."
                )
            now = utc_now()
            try:
                with self.store.session() as connection:
                    connection.execute(
                        "DELETE FROM codebase_preview_sessions WHERE codebase_project_id = ? AND owner = ?",
                        (project_id, owner),
                    )
                    connection.execute(
                        """INSERT INTO codebase_preview_sessions
                           (id, codebase_project_id, owner, workspace_id, process_id, command_json, status, started_at, last_used, network)
                           VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)""",
                        (
                            uuid4().hex,
                            project_id,
                            owner,
                            workspace_id,
                            process_id,
                            json.dumps(command),
                            now,
                            time.time(),
                            network,
                        ),
                    )
            except BaseException:
                # A process must not become orphaned if its durable session cannot be recorded.
                try:
                    self.sandboxes.stop_process(workspace_id, process_id)
                except Exception:
                    LOG.exception(
                        "Could not stop preview process %s after recording failed",
                        process_id,
                    )
                raise
            self._ensure_sweeper()
            return self._public(self._row(project_id, owner))

    def stop(
        self, project_id: str, owner: str, reason: str = "user"
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._row(project_id, owner)
            if row is None:
                return None
            if row["status"] == "running":
                self._stop_row(row, reason)
            return self._public(self._row(project_id, owner))

    def stop_all(self, reason: str) -> int:
        """Stop every running preview (application close); returns how many were stopped."""
        with self._lock:
            return sum(self._try_stop(row, reason) for row in self._running_rows())

    def sweep(self, now: float | None = None) -> int:
        """Stop previews nobody has used for the idle limit; returns how many."""
        moment = time.time() if now is None else now
        with self._lock:
            # A command that exited on its own may have left its server running.
            for row in self._running_rows():
                try:
                    live = self._live(row)
                    if live is None or live.get("status") != "running":
                        self._finish_exited(row)
                except Exception:  # noqa: BLE001 - one unreadable preview must not stop the others being swept
                    LOG.exception("CodeQ preview %s could not be checked", row["id"])
            idle = [
                row
                for row in self._running_rows()
                if moment - float(row["last_used"]) >= IDLE_LIMIT_SECONDS
            ]
            return sum(self._try_stop(row, "idle") for row in idle)

    def reconcile_startup(self) -> int:
        """Clean up previews the previous application instance left running."""
        with self._lock:
            return sum(
                self._try_stop(row, "interrupted") for row in self._running_rows()
            )

    def close(self) -> None:
        with self._lock:
            self._closed.set()
            self.stop_all("app_closed")

    # ── internals ─────────────────────────────────────────────────────────────
    def _ensure_sweeper(self) -> None:
        if self._closed.is_set() or (
            self._sweeper is not None and self._sweeper.is_alive()
        ):
            return

        def loop() -> None:
            while not self._closed.wait(SWEEP_SECONDS):
                try:
                    self.sweep()
                    with self._lock:
                        if not self._running_rows():
                            # Cleared under the lock, so a start() just after this sees no sweeper and makes one.
                            self._sweeper = None
                            return
                except Exception:  # noqa: BLE001 - idle previews must still be stopped later
                    LOG.exception("CodeQ preview sweep failed; it will be tried again")

        self._sweeper = threading.Thread(
            target=loop, name="codeq-preview-sweeper", daemon=True
        )
        self._sweeper.start()

    def _row(self, project_id: str, owner: str) -> Any:
        with self.store.session() as connection:
            return connection.execute(
                "SELECT * FROM codebase_preview_sessions WHERE codebase_project_id = ? AND owner = ?",
                (project_id, owner),
            ).fetchone()

    def _running_rows(self) -> list[Any]:
        with self.store.session() as connection:
            return list(
                connection.execute(
                    "SELECT * FROM codebase_preview_sessions WHERE status = 'running'"
                ).fetchall()
            )

    def _touch(self, session_id: str) -> None:
        with self.store.session() as connection:
            connection.execute(
                "UPDATE codebase_preview_sessions SET last_used = ? WHERE id = ?",
                (time.time(), session_id),
            )

    def _live(self, row: Any) -> dict[str, Any] | None:
        try:
            return self.sandboxes.process_status(row["workspace_id"], row["process_id"])
        except KeyError:
            return None

    def _finish_exited(self, row: Any) -> None:
        """Record a command that ended by itself, ending anything it left running; output is kept."""
        try:
            exit_code = self.sandboxes.release_process(
                row["workspace_id"], row["process_id"]
            ).get("exit_code")
        except KeyError:
            exit_code = None
        self._mark_stopped(row, "exited", exit_code=exit_code)

    def _try_stop(self, row: Any, reason: str) -> bool:
        """Stop one preview in a bulk pass; one that cannot be stopped stays recorded as running."""
        try:
            self._stop_row(row, reason)
        except Exception:  # noqa: BLE001 - e.g. an unverifiable process identity
            LOG.exception("CodeQ preview %s could not be stopped", row["id"])
            return False
        return True

    def _stop_row(self, row: Any, reason: str) -> None:
        exit_code = None
        try:
            exit_code = self.sandboxes.stop_process(
                row["workspace_id"], row["process_id"]
            ).get("exit_code")
        except KeyError:
            pass  # the process is already gone
        self._mark_stopped(row, reason, exit_code=exit_code)

    def _mark_stopped(self, row: Any, reason: str, *, exit_code: Any = None) -> None:
        with self.store.session() as connection:
            connection.execute(
                "UPDATE codebase_preview_sessions SET status = ?, stopped_at = ?, stop_reason = ?, exit_code = ? WHERE id = ?",
                (
                    "failed"
                    if reason == "exited" and exit_code not in (None, 0)
                    else "stopped",
                    utc_now(),
                    reason,
                    exit_code,
                    row["id"],
                ),
            )

    def _public(self, row: Any) -> dict[str, Any]:
        running = row["status"] == "running"
        urls: list[dict[str, Any]] = []
        if running:
            try:
                logs = self.sandboxes.process_logs(
                    row["workspace_id"], row["process_id"], limit=100_000
                )
                for reported in reported_urls(
                    logs.get("stdout", ""), logs.get("stderr", "")
                ):
                    opened = self.sandboxes.process_url(
                        row["workspace_id"], row["process_id"], reported
                    )
                    if opened:
                        wanted, got = urlsplit(reported).port, urlsplit(opened).port
                        urls.append(
                            {
                                "url": opened,
                                "reported_port": wanted,
                                "port": got,
                                "same_port": wanted == got,
                            }
                        )
            except KeyError:
                pass
        return {
            "id": row["id"],
            "project_id": row["codebase_project_id"],
            "process_id": row["process_id"],
            "command": json.loads(row["command_json"]),
            "status": row["status"],
            "url": urls[0]["url"] if urls else "",
            # Every port the preview reported; "same_port" says whether this computer
            # serves it under the number the preview itself uses.
            "urls": urls,
            "started_at": row["started_at"],
            "stopped_at": row["stopped_at"],
            "stop_reason": row["stop_reason"],
            "stop_message": STOP_REASONS.get(row["stop_reason"], ""),
            "exit_code": row["exit_code"],
            # "blocked" (restricted account) or "guarded" (Node/Python guard).
            "network": row["network"],
            "idle_limit_seconds": IDLE_LIMIT_SECONDS,
        }
