"""G20: Model serve/stop lifecycle with PID tracking and verification."""

from __future__ import annotations

import json
import logging
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from openagent.domain.models.ultra_model_engine import locate_llama_server, resolve_llama_server
from openagent.infrastructure.util.network import is_loopback_host
from openagent.infrastructure.util.files import atomic_write_json
from openagent.infrastructure.util.files import is_link
from openagent.infrastructure.util.text import stored_error_text
from .session_access import session_not_found, serialized_session_operation

logger = logging.getLogger(__name__)


def _require_loopback_host(host: Any) -> str:
    """Model servers bind loopback only; refuse anything else."""
    text = str(host or "").strip()
    if text.lower() == "localhost":
        return "127.0.0.1"
    if not is_loopback_host(text):
        raise ValueError("Model servers bind to a loopback address only.")
    return text.strip("[]")


def _port_is_free(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def _allocate_port(host: str) -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


class ModelServeSession:
    """Represents a running model serve session with process tracking."""

    def __init__(self, session_id: str, model_id: str, model_path: str, project: str = "default", owner: str = "default"):
        self.session_id = session_id
        self.model_id = model_id
        self.model_path = model_path
        self.pid: int | None = None
        self.created_at = time.time()
        self.started_at: float | None = None
        self.stopped_at: float | None = None
        self.status = "planned"  # planned, starting, running, stopped, failed
        self.logs: list[str] = []
        self.process_identity: dict[str, Any] = {}
        self.project = project
        self.owner = owner
        self.host = "127.0.0.1"
        self.port = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return {
            "session_id": self.session_id,
            "model_id": self.model_id,
            "model_path": self.model_path,
            "pid": self.pid,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "stopped_at": self.stopped_at,
            "status": self.status,
            "logs": self.logs[-20:],  # Last 20 log lines
            "process_identity": self.process_identity,
            "project": self.project,
            "owner": self.owner,
            "host": self.host,
            "port": self.port,
        }


class ModelServeManager:
    """Manage model serve sessions with real process lifecycle."""

    def __init__(self, models_dir: str | None = None):
        self._lock = threading.RLock()
        self.models_dir = Path(models_dir or "models")
        self.sessions: dict[str, ModelServeSession] = {}
        self.session_metadata: dict[str, dict[str, Any]] = {}
        # Keep the Popen handle for sessions launched by this process. A PID
        # loaded from disk is not sufficient proof that the process still
        # belongs to this service; the OS may have reused it.
        self._processes: dict[str, subprocess.Popen] = {}
        # Keep state beside the models it describes; a bare relative name would
        # drop this file into whatever directory the server was started from.
        self.state_file = self.models_dir / "model_sessions_state.json"
        self._load_state()

    def _load_state(self) -> None:
        """Load persisted session state."""
        if self.state_file.exists():
            try:
                with open(self.state_file) as f:
                    state = json.load(f)
                    for session_dict in state.get("sessions", []):
                        session = ModelServeSession(
                            session_dict["session_id"],
                            session_dict["model_id"],
                            session_dict["model_path"],
                            str(session_dict.get("project", "default")),
                            str(session_dict.get("owner", "default")),
                        )
                        session.host = str(session_dict.get("host") or "127.0.0.1")
                        session.port = int(session_dict.get("port") or 0)
                        session.pid = session_dict.get("pid")
                        session.status = session_dict.get("status", "stopped")
                        session.created_at = session_dict.get("created_at", time.time())
                        session.started_at = session_dict.get("started_at")
                        session.stopped_at = session_dict.get("stopped_at")
                        session.logs = list(session_dict.get("logs", []))[-20:]
                        identity = session_dict.get("process_identity", {})
                        session.process_identity = identity if isinstance(identity, dict) else {}
                        self.sessions[session.session_id] = session
                        self.session_metadata[session.session_id] = {
                            "project": session.project,
                            "owner": session.owner,
                        }
            except Exception as e:
                logger.error(f"Failed to load session state: {e}")

    def _save_state(self) -> None:
        """Save session state to disk."""
        state = {"sessions": [s.to_dict() for s in self.sessions.values()]}
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        # Write beside the state file and swap it in, so an interrupted write
        # cannot truncate the record of every session.
        atomic_write_json(self.state_file, state, indent=2)

    @serialized_session_operation
    def create_serve_plan(
        self, model_id: str, model_path: str, host: str = "127.0.0.1", port: int = 8000,
        project: str = "default", owner: str = "default"
    ) -> dict[str, Any]:
        """Create a plan for serving a model (no actual process started)."""
        admitted_path = self._require_nvme_model(model_path)
        bind_host = _require_loopback_host(host)
        session_id = str(uuid4())
        session = ModelServeSession(session_id, model_id, str(admitted_path), project, owner)
        session.status = "planned"
        session.host = bind_host
        session.port = self._choose_port(bind_host, port, exclude=session_id)

        self.sessions[session_id] = session
        self.session_metadata[session_id] = {"project": project, "owner": owner}
        try:
            self._save_state()
        except OSError:
            self.sessions.pop(session_id, None)
            self.session_metadata.pop(session_id, None)
            raise

        return {
            "session_id": session_id,
            "model_id": model_id,
            "status": "planned",
            "command": f'llama-server -m "{admitted_path}" -ngl 0 --mmap --host {session.host} --port {session.port}',
            "host": session.host,
            "port": session.port,
            "created_at": session.created_at,
            "project": project,
            "owner": owner,
        }

    def _choose_port(self, host: str, requested: Any, *, exclude: str = "") -> int:
        """Honour the requested port unless another session holds it or it is busy."""
        taken = {
            other.port
            for other_id, other in self.sessions.items()
            if other_id != exclude and other.port and other.status in {"planned", "starting", "running"}
        }
        try:
            wanted = int(requested)
        except (TypeError, ValueError):
            wanted = 0
        if 1024 <= wanted <= 65535 and wanted not in taken and _port_is_free(host, wanted):
            return wanted
        for _ in range(16):
            candidate = _allocate_port(host)
            if candidate not in taken:
                return candidate
        raise RuntimeError("No free loopback port is available for this model server.")

    def _refresh_status(self, session: ModelServeSession) -> None:
        """A session whose process has exited must not keep reporting running."""
        handle = self._processes.get(session.session_id)
        if handle is None or session.status not in {"starting", "running"}:
            return
        code = handle.poll()
        if code is None:
            return
        self._processes.pop(session.session_id, None)
        session.status = "failed" if code else "stopped"
        session.stopped_at = time.time()
        session.pid = None
        session.logs.append(f"Process exited with code {code}")
        self._save_state()

    @serialized_session_operation
    def start_serve(self, session_id: str, project: str = "default", owner: str = "default") -> dict[str, Any]:
        """Start actual model serving process (with permission)."""
        missing = session_not_found(self.sessions, self.session_metadata, session_id, project, owner)
        if missing is not None:
            return missing

        session = self.sessions[session_id]
        self._refresh_status(session)
        if (session.status in {"starting", "running"} or session.pid) and session_id not in self._processes:
            return {"error": "Process handle is unavailable after restart; refusing to start a duplicate or unverified session"}
        running_handle = self._processes.get(session_id)
        if running_handle is not None and running_handle.poll() is None:
            # Starting again would replace the handle and orphan the live server.
            return session.to_dict()

        try:
            session.host = _require_loopback_host(session.host)
            if not session.port or not _port_is_free(session.host, session.port):
                session.port = self._choose_port(session.host, session.port, exclude=session_id)
        except (ValueError, RuntimeError, OSError) as exc:
            session.status = "failed"
            reason = stored_error_text(
                exc, "the port could not be checked.", keep=(ValueError, RuntimeError))
            session.logs.append(f"No usable loopback endpoint: {reason}")
            self._save_state()
            return {"error": f"No usable loopback endpoint: {reason}"}

        try:
            admitted_path = self._require_nvme_model(session.model_path)
        except (OSError, RuntimeError, ValueError) as exc:
            session.status = "failed"
            reason = stored_error_text(
                exc, "the model file could not be opened.", keep=(ValueError, RuntimeError))
            session.logs.append(f"Model is not admitted from NVMe: {reason}")
            self._save_state()
            return {"error": f"Model is not admitted from NVMe: {reason}"}
        session.model_path = str(admitted_path)

        try:
            session.status = "starting"
            session.logs.append("Starting model serve process...")

            # Build command - using llama-server which can be mocked for testing
            executable = resolve_llama_server() if locate_llama_server() else "llama-server"
            cmd = [
                executable,
                "-m",
                session.model_path,
                "-ngl",
                "0",  # CPU-only execution; weights remain demand-paged from the admitted file.
                "--mmap",
                "--host",
                session.host,
                "--port",
                str(session.port),
            ]

            # Try to start process
            try:
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                self._processes[session_id] = process
                session.pid = process.pid
                session.started_at = time.time()
                # Recorded from what was actually launched. An earlier version
                # also shelled out to tasklist/ps here and then threw the output
                # away, and its Windows arguments were malformed besides.
                session.process_identity = {
                    "pid": process.pid,
                    "executable": cmd[0],
                    "started_at": session.started_at,
                }
                session.status = "running"
                session.logs.append(f"Process started with PID {process.pid}")

            except FileNotFoundError:
                # No runtime, so nothing is serving. This used to report the
                # session as "ready" with a pid of 0 and call it mock mode, so
                # the screen showed a model as ready to answer when no process
                # existed. Say it is unavailable instead.
                session.status = "unavailable"
                session.pid = None
                session.process_identity = {}
                session.logs.append(f"{cmd[0]} is not installed, so no model is being served")
                session.logs.append(f"Install {cmd[0]} to serve a downloaded model")

        except Exception as e:
            session.status = "failed"
            session.logs.append(f"Failed to start: {stored_error_text(e, 'see the server log.')}")
            logger.error(f"Failed to start serve for {session_id}: {e}")

        try:
            self._save_state()
        except OSError:
            process = self._processes.get(session_id)
            if process is not None:
                try:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    logger.exception("Could not stop model process after state write failed")
                else:
                    self._processes.pop(session_id, None)
                    session.pid = None
            session.status = "failed"
            raise
        return session.to_dict()

    @staticmethod
    def _require_nvme_model(model_path: str) -> Path:
        candidate = Path(model_path).expanduser()
        if is_link(candidate):
            raise ValueError("model serving does not admit symbolic-link model paths")
        resolved = candidate.resolve(strict=True)
        if not resolved.is_file() or resolved.suffix.lower() != ".gguf":
            raise ValueError("model serving requires a regular local GGUF file")
        from openagent.adaptive_engine.residency.nvme_storage import require_nvme_path
        require_nvme_path(resolved)
        return resolved

    @serialized_session_operation
    def stop_serve(self, session_id: str, project: str = "default", owner: str = "default") -> dict[str, Any]:
        """Stop only the process handle launched by this manager instance."""
        missing = session_not_found(self.sessions, self.session_metadata, session_id, project, owner)
        if missing is not None:
            return missing

        session = self.sessions[session_id]

        if session.status == "stopped":
            return {"already_stopped": True, **session.to_dict()}

        try:
            if session.pid and session.pid > 0:
                process = self._processes.get(session_id)
                if process is None:
                    return {"error": "Process handle is unavailable after restart; refusing to signal an unverified PID"}
                session.logs.append(f"Stopping process with PID {session.pid}")
                try:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=5)
                    session.logs.append(f"Process {session.pid} terminated")
                except Exception as e:
                    session.logs.append(f"Error terminating process: {stored_error_text(e, 'see the server log.')}")
                    logger.warning(f"Failed to terminate managed process {session.pid}: {e}")
                    return {"error": "Managed model process could not be stopped safely"}
                self._processes.pop(session_id, None)

            session.status = "stopped"
            session.stopped_at = time.time()
            session.pid = None

        except Exception as e:
            session.logs.append(f"Stop failed: {stored_error_text(e, 'see the server log.')}")
            logger.error(f"Failed to stop serve {session_id}: {e}")

        self._save_state()
        return session.to_dict()

    @serialized_session_operation
    def get_session(self, session_id: str, project: str = "default", owner: str = "default") -> dict[str, Any] | None:
        """Get session status."""
        if session_id not in self.sessions:
            return None
        meta = self.session_metadata.get(session_id, {})
        if meta.get("project") != project or meta.get("owner") != owner:
            return None
        self._refresh_status(self.sessions[session_id])
        return self.sessions[session_id].to_dict()

    @serialized_session_operation
    def list_sessions(self, project: str = "default", owner: str = "default") -> list[dict[str, Any]]:
        """List all sessions."""
        for session in list(self.sessions.values()):
            self._refresh_status(session)
        return [s.to_dict() for session_id, s in self.sessions.items()
                if self.session_metadata.get(session_id, {}).get("project") == project
                and self.session_metadata.get(session_id, {}).get("owner") == owner]

    @serialized_session_operation
    def cleanup_stopped_sessions(self, older_than_seconds: int = 3600) -> int:
        """Clean up stopped sessions older than threshold."""
        now = time.time()
        to_delete = []

        for session_id, session in self.sessions.items():
            if session.status == "stopped" and session.stopped_at:
                age = now - session.stopped_at
                if age > older_than_seconds:
                    to_delete.append(session_id)

        for session_id in to_delete:
            del self.sessions[session_id]
            self.session_metadata.pop(session_id, None)
            self._processes.pop(session_id, None)

        if to_delete:
            self._save_state()

        return len(to_delete)
