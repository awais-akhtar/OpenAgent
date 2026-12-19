"""Owner-scoped persistent terminal sessions and their process lifecycle."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any
from uuid import uuid4

from openagent.infrastructure.util.files import is_within


# Persistent interactive shell sessions (pseudo-terminal) --------------------------------
SHELL_MAX_BUFFER_CHARS = 200_000
SHELL_MAX_INPUT_CHARS = 4_000
SHELL_MAX_SESSIONS = 4
SHELL_IDLE_TIMEOUT_SECONDS = 900.0


class ShellSessionError(RuntimeError):
    pass


def _default_shell() -> list[str]:
    if os.name == "nt":
        return [shutil.which("cmd.exe") or "cmd.exe"]
    return [os.environ.get("SHELL") or "/bin/sh"]


class ShellSession:
    def __init__(
        self,
        session_id: str,
        owner: str,
        cwd: Path,
        process: Any,
        cols: int,
        rows: int,
        clock=time.time,
    ) -> None:
        self._clock = clock
        self.id = session_id
        self.owner = owner
        self.cwd = cwd
        self.cols = cols
        self.rows = rows
        self._process = process
        self._lock = threading.Lock()
        self._buffer = ""
        self._base = 0  # absolute offset of the first character still in the buffer
        self._closed = False
        self.created_at = self._clock()
        self.last_activity = self.created_at
        self._reader = threading.Thread(
            target=self._pump, name=f"shell-{session_id[:8]}", daemon=True
        )
        self._reader.start()

    def _pump(self) -> None:
        while True:
            try:
                chunk = self._process.read(4096)
            except EOFError:
                break
            except Exception:
                break
            if not chunk:
                if not self._process.isalive():
                    break
                time.sleep(0.02)
                continue
            with self._lock:
                self._buffer += chunk
                overflow = len(self._buffer) - SHELL_MAX_BUFFER_CHARS
                if overflow > 0:
                    self._buffer = self._buffer[overflow:]
                    self._base += overflow
                self.last_activity = self._clock()

    def write(self, text: str) -> None:
        if self._closed:
            raise ShellSessionError("session is closed")
        if not isinstance(text, str) or len(text) > SHELL_MAX_INPUT_CHARS:
            raise ShellSessionError(
                f"input must be text of at most {SHELL_MAX_INPUT_CHARS} characters"
            )
        try:
            self._process.write(text)
        except OSError as exc:
            raise ShellSessionError("the shell has exited") from exc
        self.last_activity = self._clock()

    def read_since(self, offset: int = 0) -> dict[str, Any]:
        """Output produced after an absolute offset. Clients pass back ``next_offset``."""
        with self._lock:
            start = max(int(offset), self._base)
            text = self._buffer[start - self._base :]
            dropped = max(0, self._base - int(offset))
            return {
                "output": text,
                "next_offset": self._base + len(self._buffer),
                "dropped_chars": dropped,
                "running": self.is_running(),
            }

    def resize(self, cols: int, rows: int) -> None:
        if self._closed:
            raise ShellSessionError("session is closed")
        cols = max(10, min(int(cols), 400))
        rows = max(4, min(int(rows), 200))
        try:
            self._process.setwinsize(rows, cols)
        except OSError as exc:
            raise ShellSessionError("the shell has exited") from exc
        self.cols, self.rows = cols, rows

    def is_running(self) -> bool:
        return not self._closed and bool(self._process.isalive())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # ConPTY close(force=True) ends the shell only; its grandchildren
        # (anything the user started) would survive, so kill the tree first.
        pid = getattr(self._process, "pid", None)
        if os.name == "nt" and isinstance(pid, int) and pid > 0:
            from openagent.domain.security.process_policy import _windows_taskkill_tree

            try:
                _windows_taskkill_tree(pid)
            except Exception:
                pass
        # pywinpty 3.x sets ``PtyProcess.closed`` from isalive() whenever it
        # sees the child has exited, and its close() skips the still-open relay
        # sockets while that flag is true. The reader thread polls isalive(), so
        # clear the flag immediately before close() rather than earlier (the slow
        # taskkill above gave the reader time to set it again).
        if type(self._process).__module__.startswith("winpty") and getattr(
            self._process, "closed", False
        ):
            try:
                self._process.closed = False
            except Exception:
                pass
        try:
            # pywinpty's close(force=True) terminates a child that is still
            # running and closes the ConPTY connection in the same lifecycle
            # operation.
            self._process.close(force=True)
        except Exception:
            pass
        # Whatever the flag did, never leave the relay endpoints open.
        for name in ("fileobj", "_server"):
            endpoint = getattr(self._process, name, None)
            try:
                if endpoint is not None:
                    endpoint.close()
            except Exception:
                pass
        # pywinpty 3.x drains ConPTY through its own socket-relay thread, but
        # close() does not join that thread. Wait for its finally-path to close
        # the relay sockets before releasing the process object.
        relay_thread = getattr(self._process, "_thread", None)
        if isinstance(relay_thread, threading.Thread):
            relay_thread.join(timeout=5)
        self._reader.join(timeout=5)

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "owner": self.owner,
            "cwd": str(self.cwd),
            "cols": self.cols,
            "rows": self.rows,
            "running": self.is_running(),
            "created_at": self.created_at,
            "last_activity": self.last_activity,
        }


class ShellSessionManager:
    """Owns every live session. Lookups are scoped to the owner; nothing is shared across owners."""

    def __init__(self, *, clock=time.time, spawn=None) -> None:
        self._clock = clock
        self._spawn = spawn
        self._sessions: dict[str, ShellSession] = {}
        self._pending: dict[str, int] = {}  # sessions being spawned, per owner
        self._lock = threading.Lock()
        self._closed = False
        self._generation = 0

    def _spawn_process(self, argv: list[str], cwd: Path, cols: int, rows: int):
        if self._spawn is not None:
            return self._spawn(argv, cwd, cols, rows)
        try:
            import winpty  # pywinpty: ConPTY on Windows
        except ImportError as exc:
            raise ShellSessionError(
                "the terminal needs the pywinpty package, which is not installed in this OpenAgent environment"
            ) from exc
        return winpty.PtyProcess.spawn(argv, cwd=str(cwd), dimensions=(rows, cols))

    def create(
        self,
        *,
        owner: str,
        project_root: Path,
        cwd: str = "",
        approved: bool,
        cols: int = 120,
        rows: int = 30,
        process_factory=None,
    ) -> dict[str, Any]:
        if approved is not True:
            raise PermissionError(
                "starting a persistent shell requires explicit approval for this session"
            )
        if not str(owner).strip():
            raise ShellSessionError("an owner is required")
        root = Path(project_root).resolve()
        target = (root / cwd).resolve() if cwd else root
        if not is_within(target, root):
            raise PermissionError(
                "shell working directory must stay inside the project"
            )
        if not target.is_dir():
            raise ShellSessionError("shell working directory does not exist")
        self.reap_idle()
        with self._lock:
            if self._closed:
                raise ShellSessionError("terminal sessions are closed")
            generation = self._generation
            live = [
                s
                for s in self._sessions.values()
                if s.owner == owner and s.is_running()
            ]
            if len(live) + self._pending.get(owner, 0) >= SHELL_MAX_SESSIONS:
                raise ShellSessionError(
                    f"at most {SHELL_MAX_SESSIONS} live shell sessions per owner"
                )
            # Reserve the slot before spawning so concurrent creates cannot all pass the check.
            self._pending[owner] = self._pending.get(owner, 0) + 1
        try:
            cols = max(10, min(int(cols), 400))
            rows = max(4, min(int(rows), 200))
            process = (
                process_factory(_default_shell(), target, cols, rows)
                if process_factory
                else self._spawn_process(_default_shell(), target, cols, rows)
            )
            try:
                session = ShellSession(
                    uuid4().hex, owner, target, process, cols, rows, clock=self._clock
                )
            except BaseException:
                try:
                    process.close(force=True)
                except Exception:
                    pass
                raise
            with self._lock:
                accepted = not self._closed and generation == self._generation
                if accepted:
                    self._sessions[session.id] = session
            if not accepted:
                session.close()
                raise ShellSessionError("terminal session creation was cancelled")
        finally:
            with self._lock:
                remaining = self._pending.get(owner, 1) - 1
                if remaining > 0:
                    self._pending[owner] = remaining
                else:
                    self._pending.pop(owner, None)
        return session.describe()

    def _get(self, owner: str, session_id: str) -> ShellSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None or session.owner != owner:
            # Same answer for "missing" and "someone else's": no existence oracle.
            raise KeyError("shell session not found")
        return session

    def write(self, owner: str, session_id: str, text: str) -> None:
        self._get(owner, session_id).write(text)

    def read(self, owner: str, session_id: str, offset: int = 0) -> dict[str, Any]:
        return self._get(owner, session_id).read_since(offset)

    def resize(
        self, owner: str, session_id: str, cols: int, rows: int
    ) -> dict[str, Any]:
        session = self._get(owner, session_id)
        session.resize(cols, rows)
        return session.describe()

    def describe(self, owner: str, session_id: str) -> dict[str, Any]:
        return self._get(owner, session_id).describe()

    def close(self, owner: str, session_id: str) -> dict[str, Any]:
        session = self._get(owner, session_id)
        session.close()
        with self._lock:
            self._sessions.pop(session_id, None)
        return {"id": session_id, "running": False}

    def reap_idle(self) -> int:
        """Close sessions that exited or sat idle too long. Returns how many were closed."""
        now = self._clock()
        with self._lock:
            stale = [
                s
                for s in self._sessions.values()
                if not s.is_running()
                or now - s.last_activity > SHELL_IDLE_TIMEOUT_SECONDS
            ]
            for session in stale:
                self._sessions.pop(session.id, None)
        for session in stale:
            session.close()
        return len(stale)

    def close_under(self, root: Path) -> int:
        """Close every owner's shell working in ``root``; returns how many."""
        root = Path(root).resolve()
        with self._lock:
            # A spawn may be outside the lock while workspace trust is revoked.
            # Reject in-flight creations so they cannot escape this cleanup.
            self._generation += 1
            inside = [
                s
                for s in self._sessions.values()
                if s.cwd == root or root in s.cwd.parents
            ]
            for session in inside:
                self._sessions.pop(session.id, None)
        for session in inside:
            session.close()
        return len(inside)

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            self._generation += 1
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.close()
