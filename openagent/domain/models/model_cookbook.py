"""Model cookbook, cached-file discovery, and safe serve-session records."""

from __future__ import annotations

import hashlib
import logging
import os
import hmac
import json
from contextlib import ExitStack
from pathlib import Path
import re
import shutil
import socket
import subprocess
import threading
import time
from typing import Any
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen
from uuid import uuid4

from openagent.infrastructure.util.files import is_link, read_or_create_secret
from openagent.infrastructure.util.network import is_loopback_host
from openagent.domain.models.local_ai import LocalAIInfrastructure
from openagent.domain.models.cookbook_rows import (
    host_row,
    session_row,
    log_row,
    certification_row,
)
from openagent.domain.models.serve_commands import validate_serve_command
from openagent.domain.security.egress import EgressClient, EgressError

logger = logging.getLogger(__name__)
from openagent.model_gateway import ModelGateway
from openagent.infrastructure import process_control
from openagent.infrastructure.persistence.models import AuditEvent, stable_id, utc_now
from openagent.infrastructure.persistence.data_paths import (
    migrate_column,
    storable_path,
)
from openagent.infrastructure.persistence.storage import OpenAgentStore


OLLAMA_READY_SECONDS = 30.0
MAX_CACHE_SCAN_FILES = 5000


class ModelCookbook:
    """Local model operations without shell interpolation."""

    def __init__(
        self,
        store: OpenAgentStore,
        gateway: ModelGateway | None = None,
        *,
        local_ai: LocalAIInfrastructure | None = None,
    ) -> None:
        self.store = store
        self.gateway = gateway or ModelGateway()
        self.local_ai = (
            local_ai
            if local_ai is not None
            else LocalAIInfrastructure(store, self.gateway)
        )
        self._processes: dict[str, subprocess.Popen] = {}
        self._process_lock = threading.RLock()
        self.egress = EgressClient()
        self.initialize()

    def initialize(self) -> None:
        with self.store.session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS model_hosts (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL DEFAULT 'default',
                    label TEXT NOT NULL,
                    host_type TEXT NOT NULL DEFAULT 'local',
                    address TEXT NOT NULL DEFAULT '127.0.0.1',
                    config_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_serve_sessions (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL DEFAULT 'default',
                    host_id TEXT NOT NULL DEFAULT '',
                    model_ref TEXT NOT NULL DEFAULT '',
                    runner TEXT NOT NULL DEFAULT '',
                    command_json TEXT NOT NULL DEFAULT '[]',
                    pid INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'planned',
                    mode TEXT NOT NULL DEFAULT 'plan',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    stopped_at TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS model_serve_logs (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    level TEXT NOT NULL DEFAULT 'info',
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_cached_files (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL DEFAULT 'default',
                    path TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    sha_hint TEXT NOT NULL DEFAULT '',
                    discovered_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_fit_profiles (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL DEFAULT 'default',
                    model_ref TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_endpoint_certifications (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL DEFAULT 'default',
                    endpoint TEXT NOT NULL,
                    model_ref TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    report_json TEXT NOT NULL DEFAULT '{}',
                    report_signature TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_model_endpoint_certifications
                    ON model_endpoint_certifications(project, updated_at DESC);
                """
            )

            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(model_serve_sessions)")
            }
            if "process_created_at" not in columns:
                connection.execute(
                    "ALTER TABLE model_serve_sessions ADD COLUMN process_created_at REAL NOT NULL DEFAULT 0"
                )
            if "endpoint" not in columns:
                connection.execute(
                    "ALTER TABLE model_serve_sessions ADD COLUMN endpoint TEXT NOT NULL DEFAULT ''"
                )
            # Files found in this data folder's models directory are recorded
            # relative to it; files elsewhere (for example ~/.ollama) stay absolute.
            migrate_column(
                connection,
                table="model_cached_files",
                key="id",
                column="path",
                data_dir=self.store.data_dir,
                managed_dirs=("models",),
            )

    def hosts(self, *, project: str = "default") -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM model_hosts WHERE project = ? ORDER BY updated_at DESC",
                (project,),
            ).fetchall()
        return [host_row(row) for row in rows]

    def add_host(
        self,
        *,
        label: str,
        project: str = "default",
        host_type: str = "local",
        address: str = "127.0.0.1",
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        address = validate_host_address(address)
        now = utc_now()
        host_id = stable_id("model-host", project, label, host_type, address)
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO model_hosts (
                    id, project, label, host_type, address, config_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM model_hosts WHERE id = ?), ?), ?)
                ON CONFLICT(id) DO UPDATE SET config_json = excluded.config_json, updated_at = excluded.updated_at
                """,
                (
                    host_id,
                    project,
                    label,
                    host_type,
                    address,
                    json.dumps(config or {}, sort_keys=True),
                    host_id,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM model_hosts WHERE id = ? AND project = ?",
                (host_id, project),
            ).fetchone()
        return host_row(row)

    def _model_roots(self) -> list[Path]:
        return [self.store.data_dir / "models", Path.home() / ".ollama" / "models"]

    def _admit_cache_root(self, root: str) -> Path:
        """A caller-supplied scan root must sit inside a model root and on NVMe."""
        try:
            candidate = Path(root).expanduser().resolve(strict=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError("Cache root does not exist.") from exc
        for allowed in self._model_roots():
            try:
                base = allowed.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if candidate == base or base in candidate.parents:
                from openagent.adaptive_engine.residency.nvme_storage import (
                    require_nvme_path,
                )

                require_nvme_path(candidate)
                return candidate
        raise ValueError("Cache root must be inside the model directory.")

    def cached_files(
        self,
        *,
        project: str = "default",
        root: str = "",
        persist: bool = True,
        max_files: int = MAX_CACHE_SCAN_FILES,
    ) -> list[dict[str, Any]]:
        """Discover admitted local model files, optionally recording the current results."""
        roots = [self._admit_cache_root(root)] if root else self._model_roots()
        limit = max(1, min(int(max_files), MAX_CACHE_SCAN_FILES))
        now = utc_now()
        live: list[dict[str, Any]] = []
        seen: set[Path] = set()
        admitted_devices: set[int] = set()
        visited = 0
        for candidate in roots:
            if not candidate.is_dir():
                continue
            base = candidate.resolve()
            from openagent.adaptive_engine.residency.nvme_storage import (
                require_nvme_path,
            )

            try:
                require_nvme_path(base)
                admitted_devices.add(base.stat().st_dev)
            except (OSError, RuntimeError, ValueError):
                continue
            for directory, dirs, names in os.walk(base, followlinks=False):
                folder = Path(directory)
                dirs[:] = [name for name in dirs if not is_link(folder / name)]
                visited += len(dirs) + len(names)
                if visited > 100_000:
                    break
                for name in names:
                    path = folder / name
                    if is_link(path) or path.suffix.lower() not in {
                        ".gguf",
                        ".bin",
                        ".safetensors",
                        ".onnx",
                    }:
                        continue
                    try:
                        resolved = path.resolve(strict=True)
                        if (
                            base not in resolved.parents
                            or resolved in seen
                            or not resolved.is_file()
                        ):
                            continue
                        info = resolved.stat()
                        if info.st_dev not in admitted_devices:
                            require_nvme_path(resolved)
                            admitted_devices.add(info.st_dev)
                        size = info.st_size
                        recorded = storable_path(self.store.data_dir, resolved)
                    except (OSError, RuntimeError, ValueError):
                        continue
                    seen.add(resolved)
                    live.append(
                        {
                            "id": stable_id("cached-model", project, recorded),
                            "project": project,
                            "path": str(resolved),
                            "filename": resolved.name,
                            "size_bytes": size,
                            "sha_hint": "",
                            "discovered_at": now,
                        }
                    )
                    if len(live) >= limit:
                        break
                if len(live) >= limit:
                    break
            if len(live) >= limit or visited > 100_000:
                break
        if persist:
            with self.store.session() as connection:
                for item in live:
                    recorded = storable_path(self.store.data_dir, item["path"])
                    connection.execute(
                        "DELETE FROM model_cached_files WHERE project = ? AND path = ? AND id != ?",
                        (project, recorded, item["id"]),
                    )
                    connection.execute(
                        """INSERT INTO model_cached_files (id, project, path, filename, size_bytes, sha_hint, discovered_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?)
                           ON CONFLICT(id) DO UPDATE SET size_bytes = excluded.size_bytes,
                           filename = excluded.filename, discovered_at = excluded.discovered_at""",
                        (
                            item["id"],
                            project,
                            recorded,
                            item["filename"],
                            item["size_bytes"],
                            "",
                            now,
                        ),
                    )
        return live

    def serve(
        self,
        *,
        project: str = "default",
        host_id: str = "",
        model_ref: str,
        runner: str,
        args: list[str] | None = None,
        allow_process: bool = False,
    ) -> dict[str, Any]:
        """Record a serve plan, or with ``allow_process`` launch and verify a real local process.

        Ollama is launched as ``ollama serve`` on a private loopback port, so an
        Ollama the owner already runs is never touched, and the session becomes
        ``running`` only once the server answers on that port.
        """
        self._require_project_host(host_id, project)
        command = validate_serve_command(runner, args or [])
        if command[0] == "ollama" and command[1:] in ([], ["serve"]):
            command = ["ollama", "serve"]
        now = utc_now()
        session_id = uuid4().hex
        status = "planned"
        pid = 0
        mode = "plan"
        process_created_at = 0.0
        endpoint = ""
        problem = ""
        with ExitStack() as rollback:
            if allow_process:
                executable = resolve_runner_executable(command[0])
                if executable is None:
                    raise ValueError(
                        f"{command[0]} is not installed on this host; no process started."
                    )
                environment = dict(os.environ)
                if command[0] == "ollama":
                    endpoint = f"http://127.0.0.1:{free_loopback_port()}"
                    environment["OLLAMA_HOST"] = endpoint.removeprefix("http://")
                process = subprocess.Popen(  # noqa: S603 - command is allow-listed and shell=False
                    [executable, *command[1:]],
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    shell=False,
                    **process_control.launch_options(),
                )
                rollback.callback(_stop_launched_process, process)
                # A model server this application started ends with it, even if it is force-killed.
                process_control.bind_to_this_process(process)
                pid = int(process.pid)
                mode = "local-process"
                started_at = process_control.process_start_time(pid)
                if started_at is None:
                    process.wait(timeout=5)
                    status = "completed" if process.returncode == 0 else "failed"
                else:
                    process_created_at = started_at
                    status = "running"
                    if endpoint:
                        problem = wait_for_ollama(endpoint, process)
                        if problem:
                            _stop_launched_process(process)
                            if process.poll() is None:
                                raise ValueError(
                                    "The failed model server could not be stopped."
                                )
                            status = "failed"
            with self.store.session() as connection:
                connection.execute(
                    """
                    INSERT INTO model_serve_sessions (
                        id, project, host_id, model_ref, runner, command_json, pid, status, mode, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        project,
                        host_id,
                        model_ref,
                        runner,
                        json.dumps(command),
                        pid,
                        status,
                        mode,
                        now,
                        now,
                    ),
                )
                connection.execute(
                    "UPDATE model_serve_sessions SET process_created_at=?, endpoint=? WHERE id=?",
                    (
                        process_created_at,
                        endpoint if status == "running" else "",
                        session_id,
                    ),
                )
                self._log(
                    connection,
                    session_id,
                    "info",
                    f"Serve session {status}: {' '.join(command)}",
                )
                if status == "running" and endpoint:
                    self._log(
                        connection,
                        session_id,
                        "info",
                        f"Ollama answered at {endpoint}.",
                    )
                if problem:
                    self._log(connection, session_id, "error", problem)
            rollback.pop_all()
            if allow_process and status == "running":
                with self._process_lock:
                    self._processes[session_id] = process
        self.store.add_audit_event(
            AuditEvent(
                actor="model-cookbook",
                action="model.serve",
                resource=f"serve:{session_id}",
                project=project,
                metadata={
                    "runner": runner,
                    "mode": mode,
                    "allow_process": allow_process,
                },
            )
        )
        return self.session(session_id)

    def adopt(
        self,
        *,
        project: str = "default",
        host_id: str = "",
        model_ref: str = "",
        runner: str = "",
        pid: int = 0,
        command: list[str] | None = None,
    ) -> dict[str, Any]:
        self._require_project_host(host_id, project)
        now = utc_now()
        session_id = uuid4().hex
        command = command or ([runner, model_ref] if runner else [])
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO model_serve_sessions (
                    id, project, host_id, model_ref, runner, command_json, pid, status, mode, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'adopted', 'adopted', ?, ?)
                """,
                (
                    session_id,
                    project,
                    host_id,
                    model_ref,
                    runner,
                    json.dumps(command),
                    int(pid),
                    now,
                    now,
                ),
            )
            self._log(
                connection,
                session_id,
                "info",
                "Adopted externally-started model process.",
            )
        return self.session(session_id)

    def _require_project_host(self, host_id: str, project: str) -> None:
        if not host_id:
            return
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT 1 FROM model_hosts WHERE id = ? AND project = ?",
                (host_id, project),
            ).fetchone()
        if row is None:
            raise KeyError("model host not found")

    def stop(self, session_id: str, *, project: str | None = None) -> dict[str, Any]:
        """Stop a serve session and terminate its process if owned.

        For sessions with active PIDs (mode='local-process'):
        1. Attempt to terminate the process gracefully
        2. Verify process termination
        3. Record audit event and log

        For planned or adopted sessions, only updates status.

        Note: This stops processes that were started by this service.
        Adopted externally-started processes are not terminated.
        """
        now = utc_now()
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM model_serve_sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if row is None or (project is not None and row["project"] != project):
                raise KeyError("serve session not found")

            pid = int(row["pid"]) if row["pid"] else 0
            mode = str(row["mode"] or "").lower()

            # Persisted PIDs alone are unsafe: the OS may have reused the PID.
            if (
                pid > 0
                and mode == "local-process"
                and row["status"] not in {"stopped", "completed", "failed"}
            ):
                with self._process_lock:
                    process = self._processes.get(session_id)
                    if process is not None:
                        _stop_launched_process(process)
                        if process.poll() is None:
                            raise ValueError(
                                "Could not confirm process termination; session remains unchanged."
                            )
                        self._processes.pop(session_id, None)
                if process is not None:
                    self._log(
                        connection,
                        session_id,
                        "info",
                        f"Owned process {pid} terminated.",
                    )
                else:
                    identity = process_control.same_process(
                        pid, float(row["process_created_at"] or 0)
                    )
                    if identity is None:
                        self._log(
                            connection,
                            session_id,
                            "info",
                            f"Process {pid} already exited.",
                        )
                    elif not identity:
                        raise ValueError(
                            "Process identity cannot be verified; no process terminated."
                        )
                    elif process_control.terminate_tree(pid):
                        self._log(
                            connection,
                            session_id,
                            "info",
                            f"Verified process {pid} and its children terminated.",
                        )
                    else:
                        raise ValueError(
                            "Could not confirm process termination; session remains unchanged."
                        )

            connection.execute(
                "UPDATE model_serve_sessions SET status = 'stopped', stopped_at = ?, updated_at = ? WHERE id = ?",
                (now, now, session_id),
            )
            self._log(connection, session_id, "info", "Stop requested and recorded.")

        self.store.add_audit_event(
            AuditEvent(
                actor="model-cookbook",
                action="model.stop",
                resource=f"serve:{session_id}",
                metadata={"pid": pid, "mode": mode},
            )
        )
        return self.session(session_id)

    def stop_owned_sessions(self) -> list[str]:
        """Stop every serve process this application started, in any project.

        Run when the application closes, so a model server it launched does not
        outlive it. Each stop still verifies the process identity first; a session
        that cannot be stopped is left recorded as running and is not reported.
        """
        with self._process_lock:
            ids = list(self._processes)
        stopped: list[str] = []
        for session_id in ids:
            try:
                self.stop(session_id)
            except Exception:
                continue
            stopped.append(session_id)
        return stopped

    def session(self, session_id: str, *, project: str | None = None) -> dict[str, Any]:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM model_serve_sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if row is None or (project is not None and row["project"] != project):
            raise KeyError("serve session not found")
        return self._refresh_owned_session(session_row(row))

    def _refresh_owned_session(self, session: dict[str, Any]) -> dict[str, Any]:
        session_id = session["id"]
        with self._process_lock:
            process = self._processes.get(session_id)
            if process is None:
                return session
            code = process.poll()
            if code is None:
                return session
            now = utc_now()
            status = "completed" if code == 0 else "failed"
            with self.store.session() as connection:
                connection.execute(
                    "UPDATE model_serve_sessions SET status = ?, endpoint = '', stopped_at = ?, updated_at = ? "
                    "WHERE id = ? AND status = 'running'",
                    (status, now, now, session_id),
                )
                self._log(
                    connection,
                    session_id,
                    "info",
                    f"Model process exited with code {code}.",
                )
            self._processes.pop(session_id, None)
            return {
                **session,
                "status": status,
                "endpoint": "",
                "stopped_at": now,
                "updated_at": now,
            }

    def sessions(
        self, *, project: str = "default", limit: int = 100
    ) -> list[dict[str, Any]]:
        """List persisted serve sessions for the active project."""
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM model_serve_sessions WHERE project = ? ORDER BY updated_at DESC LIMIT ?",
                (project, max(1, min(int(limit), 500))),
            ).fetchall()
        return [self._refresh_owned_session(session_row(row)) for row in rows]

    def logs(
        self, session_id: str, *, limit: int = 100, project: str | None = None
    ) -> list[dict[str, Any]]:
        self.session(
            session_id, project=project
        )  # an unknown session is a 404, not an empty log
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM model_serve_logs WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, max(1, min(limit, 500))),
            ).fetchall()
        return [log_row(row) for row in rows]

    def hardware_fit(
        self,
        *,
        project: str = "default",
        model_ref: str = "",
        parameter_count_b: float = 3.0,
    ) -> dict[str, Any]:
        model_ref = model_ref or "local-model"
        hardware = self.local_ai.detect_hardware()
        ram_gb = float(hardware.get("ram_gb", 8.0))
        recommended_bits = 4 if ram_gb >= 8 else 3
        if ram_gb < 4:
            recommended_bits = 2
        profile = {
            "model_ref": model_ref,
            "parameter_count_b": parameter_count_b,
            "ram_gb": ram_gb,
            "recommended_bits": recommended_bits,
            "expected_memory_gb": round(
                parameter_count_b * recommended_bits / 8 * 1.25, 2
            ),
            "runner_priority": ["ollama", "llama.cpp", "vllm"],
            "privacy_boundary": "Hardware fit uses local system telemetry only.",
        }
        profile_id = uuid4().hex
        with self.store.session() as connection:
            connection.execute(
                "INSERT INTO model_fit_profiles (id, project, model_ref, profile_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    profile_id,
                    project,
                    model_ref,
                    json.dumps(profile, sort_keys=True),
                    utc_now(),
                ),
            )
        return profile

    def certify_endpoint(
        self,
        *,
        endpoint: str,
        project: str = "default",
        model_ref: str = "",
        allow_external: bool = False,
        api_key: str = "",
        completion_probe: bool = True,
    ) -> dict[str, Any]:
        endpoint = endpoint.strip().rstrip("/")
        parsed = urlparse(endpoint)
        loopback = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Model endpoint must be an HTTP(S) URL.")
        if not loopback and (parsed.scheme != "https" or not allow_external):
            raise ValueError(
                "Remote model certification requires HTTPS and allow_external=true."
            )
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        checks = []
        started = time.perf_counter()
        models_payload = self._endpoint_json(
            f"{endpoint}/v1/models",
            headers=headers,
            timeout=10,
            approved=allow_external or loopback,
            allow_loopback=loopback,
        )
        models = models_payload.get("data") if isinstance(models_payload, dict) else []
        model_ids = (
            [
                str(item.get("id", ""))
                for item in models
                if isinstance(item, dict) and item.get("id")
            ]
            if isinstance(models, list)
            else []
        )
        checks.append(
            {
                "id": "models",
                "passed": isinstance(models, list) and bool(model_ids),
                "models": model_ids[:100],
            }
        )
        selected_model = model_ref or (model_ids[0] if model_ids else "")
        checks.append(
            {
                "id": "selected_model",
                "passed": bool(selected_model) and selected_model in model_ids,
            }
        )
        if completion_probe and selected_model:
            body = json.dumps(
                {
                    "model": selected_model,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    "max_tokens": 4,
                    "temperature": 0,
                    "stream": False,
                }
            ).encode("utf-8")
            completion = self._endpoint_json(
                f"{endpoint}/v1/chat/completions",
                headers=headers,
                timeout=30,
                approved=allow_external or loopback,
                allow_loopback=loopback,
                method="POST",
                body=body,
            )
            choices = (
                completion.get("choices") if isinstance(completion, dict) else None
            )
            valid_choice = isinstance(choices, list) and any(
                isinstance(choice, dict)
                and isinstance(choice.get("message"), dict)
                and isinstance(choice["message"].get("content"), str)
                and bool(choice["message"]["content"].strip())
                for choice in choices
            )
            checks.append({"id": "chat_completions", "passed": valid_choice})
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        passed = all(bool(check["passed"]) for check in checks)
        report = {
            "endpoint": endpoint,
            "loopback": loopback,
            "tls_required": not loopback,
            "tls_active": parsed.scheme == "https",
            "openai_compatible": passed,
            "model_ref": selected_model,
            "checks": checks,
            "latency_ms": latency_ms,
            "operator_controls": [
                "explicit-egress-approval",
                "bounded-timeouts",
                "revocable-certification",
                "signed-report",
            ],
            "privacy_boundary": "Only the explicitly approved model endpoint receives the fixed certification prompt; no project context is sent.",
        }
        certification_id = uuid4().hex
        now = utc_now()
        signature = hmac.new(
            self._certification_secret().encode("utf-8"),
            json.dumps(report, sort_keys=True).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        with self.store.session() as connection:
            connection.execute(
                "INSERT INTO model_endpoint_certifications (id, project, endpoint, model_ref, status, report_json, report_signature, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    certification_id,
                    project,
                    endpoint,
                    selected_model,
                    "certified" if passed else "failed",
                    json.dumps(report, sort_keys=True),
                    signature,
                    now,
                    now,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="model-cookbook",
                action="model.endpoint.certify",
                resource=f"certification:{certification_id}",
                project=project,
                status="ok" if passed else "failed",
                metadata={
                    "endpoint": endpoint,
                    "loopback": loopback,
                    "checks": len(checks),
                },
            )
        )
        return self.certification(certification_id)

    def certifications(self, *, project: str = "default") -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM model_endpoint_certifications WHERE project = ? ORDER BY updated_at DESC",
                (project,),
            ).fetchall()
        return [certification_row(row) for row in rows]

    def certification(
        self, certification_id: str, *, project: str | None = None
    ) -> dict[str, Any]:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM model_endpoint_certifications WHERE id = ?",
                (certification_id,),
            ).fetchone()
        if row is None or (project is not None and row["project"] != project):
            raise KeyError("model endpoint certification not found")
        return certification_row(row)

    def revoke_certification(
        self, certification_id: str, *, project: str | None = None
    ) -> dict[str, Any]:
        certification = self.certification(certification_id, project=project)
        with self.store.session() as connection:
            connection.execute(
                "UPDATE model_endpoint_certifications SET status = 'revoked', updated_at = ? WHERE id = ?",
                (utc_now(), certification_id),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="model-cookbook",
                action="model.endpoint.certification.revoke",
                resource=f"certification:{certification_id}",
                project=certification["project"],
                metadata={"endpoint": certification["endpoint"]},
            )
        )
        return self.certification(certification_id)

    def _endpoint_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        timeout: int,
        approved: bool,
        allow_loopback: bool,
        method: str = "GET",
        body: bytes | None = None,
    ) -> dict[str, Any]:
        try:
            response = self.egress.fetch(
                url,
                approved=approved,
                allow_loopback=allow_loopback,
                purpose="model endpoint certification",
                method=method,
                body=body,
                headers=headers,
                timeout_seconds=timeout,
                max_response_bytes=2_000_000,
                allowed_content_types={"application/json"},
            )
        except (EgressError, OSError, PermissionError) as exc:
            raise ValueError(
                "The model endpoint could not be reached within the allowed network boundary."
            ) from exc
        if not 200 <= response.status < 300:
            raise ValueError(f"Model endpoint returned HTTP {response.status}.")
        payload = json.loads(response.body.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Model endpoint returned a non-object JSON response.")
        return payload

    def _certification_secret(self) -> str:
        return read_or_create_secret(self.store.data_dir / ".model-certification-key")

    def _log(self, connection: Any, session_id: str, level: str, message: str) -> None:
        connection.execute(
            "INSERT INTO model_serve_logs (id, session_id, level, message, created_at) VALUES (?, ?, ?, ?, ?)",
            (uuid4().hex, session_id, level, message, utc_now()),
        )

    def create_serve_plan(
        self,
        *,
        project: str = "default",
        model_name: str,
        model_source: str = "local",
        serve_type: str = "llama-server",
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a serve plan for Ultra Model infrastructure."""
        plan_id = stable_id("serve-plan", project, model_name, utc_now(), uuid4().hex)
        now = utc_now()
        config = dict(config or {})
        if "host" in config:
            host = validate_host_address(config["host"])
            if not _is_loopback_address(host):
                raise ValueError("Serve plans bind to a loopback address only.")
            config["host"] = host

        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO model_hosts (id, project, label, host_type, address, config_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan_id,
                    project,
                    f"{model_name} serve plan",
                    "local",
                    config.get("host", "127.0.0.1"),
                    json.dumps(config),
                    now,
                    now,
                ),
            )

        return {
            "id": plan_id,
            "project": project,
            "model_name": model_name,
            "model_source": model_source,
            "serve_type": serve_type,
            "config": config,
            "created_at": now,
        }

    def create_session(
        self,
        *,
        project: str = "default",
        serve_plan_id: str,
    ) -> dict[str, Any]:
        """Create a session for serving a model."""
        session_id = uuid4().hex
        now = utc_now()

        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute(
                "SELECT 1 FROM model_hosts WHERE id = ? AND project = ?",
                (serve_plan_id, project),
            ).fetchone():
                raise KeyError("serve plan not found")
            connection.execute(
                """
                INSERT INTO model_serve_sessions (id, project, host_id, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, project, serve_plan_id, "planned", now, now),
            )

        # A session records the intent to serve a plan. It used to be stored as
        # "ready" with a pid of 0, which read as a running model with a process.
        return {
            "id": session_id,
            "project": project,
            "serve_plan_id": serve_plan_id,
            "status": "planned",
            "created_at": now,
        }

    def stop_session(
        self, session_id: str, *, project: str = "default"
    ) -> dict[str, Any]:
        """Stop a serve session."""
        now = utc_now()

        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM model_serve_sessions WHERE id = ? AND project = ?",
                (session_id, project),
            ).fetchone()

            if row is None:
                return {"status": "not_running", "session_id": session_id}
            owned_process = (
                row["mode"] == "local-process"
                and int(row["pid"] or 0) > 0
                and row["status"] not in {"stopped", "completed", "failed"}
            )
        if owned_process:
            # Only recording "stopped" would leave the model server running unsupervised.
            return self.stop(session_id, project=project)
        with self.store.session() as connection:
            connection.execute(
                "UPDATE model_serve_sessions SET status = ?, updated_at = ? WHERE id = ?",
                ("stopped", now, session_id),
            )

        return {"status": "stopped", "session_id": session_id}

    def get_readiness_status(self, *, project: str = "default") -> dict[str, Any]:
        """Report which installed runtimes can actually serve a model on this host.

        Only an installed executable counts; the bundled mock llama-server is
        reported separately so it can never stand in for a real runtime.
        """
        runtimes = {
            name: resolve_runner_executable(name) for name in ("ollama", "llama-server")
        }
        mock_available = (
            Path(__file__).resolve().parents[2]
            / "application"
            / "testing"
            / "mock_llama_server.py"
        ).is_file()
        installed = [name for name, path in runtimes.items() if path]
        return {
            "project": project,
            "runtimes": {
                name: {"available": bool(path), "path": path}
                for name, path in runtimes.items()
            },
            "llama_server_available": bool(runtimes["llama-server"]),
            "llama_server_path": runtimes["llama-server"],
            "mock_server_available": mock_available,
            "status": "ready" if installed else "blocked",
            "message": (
                "Can serve with "
                + " and ".join(f"{name} ({runtimes[name]})" for name in installed)
                if installed
                else "Ollama and llama-server are not installed, so no model can be served on this host"
            ),
        }


def _stop_launched_process(process: subprocess.Popen) -> None:
    """Clean up a process when recording its launch fails."""
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            process_control.terminate_tree(process.pid)
        else:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process_control.terminate_group(process.pid)
        process.wait(timeout=5)
        if os.name != "nt":
            process_control.terminate_group(process.pid)
    except (OSError, subprocess.TimeoutExpired):
        logger.exception("Could not clean up model process %s", process.pid)


def resolve_runner_executable(name: str) -> str | None:
    """Find an allow-listed runner on PATH, or Ollama in its standard per-user install."""
    found = shutil.which(name)
    if found:
        return found
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if name == "ollama" and os.name == "nt" and local_app_data:
        candidate = Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def _is_loopback_address(address: str) -> bool:
    host = address
    if address.startswith("["):
        host = address[1 : address.find("]")]
    elif address.count(":") == 1:
        host = address.split(":")[0]
    return is_loopback_host(host)


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def wait_for_ollama(
    endpoint: str, process: subprocess.Popen, timeout: float = OLLAMA_READY_SECONDS
) -> str:
    """Return "" once Ollama answers on its loopback endpoint, otherwise why it did not."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return f"Ollama exited with code {process.returncode} before it was ready."
        try:
            with urlopen(f"{endpoint}/api/version", timeout=2) as response:  # noqa: S310 - fixed loopback URL
                if response.status == 200:
                    return ""
        except (URLError, OSError):
            pass
        time.sleep(0.25)
    return f"Ollama did not answer at {endpoint} within {int(timeout)} seconds."


_HOST_LABEL = re.compile(r"(?!-)[A-Za-z0-9-]{1,63}(?<!-)")


def validate_host_address(address: Any) -> str:
    """A host name, IPv4 or IPv6 address, optionally with a port; anything else is refused."""
    import ipaddress

    text = str(address or "").strip()
    if not text or len(text) > 260 or any(char.isspace() for char in text):
        raise ValueError(
            "Host address must be a host name or IP address, for example 127.0.0.1 or gpu-box.local:11434."
        )
    host, port = text, ""
    if text.startswith("["):
        end = text.find("]")
        if end < 0:
            raise ValueError("Host address has an unclosed IPv6 bracket.")
        host, rest = text[1:end], text[end + 1 :]
        if rest and not rest.startswith(":"):
            raise ValueError("Host address has text after the IPv6 address.")
        port = rest[1:]
    elif text.count(":") == 1:
        host, port = text.split(":")
    if port and not (port.isdigit() and 1 <= int(port) <= 65535):
        raise ValueError("Host port must be a number from 1 to 65535.")
    try:
        ipaddress.ip_address(host)
        return text
    except ValueError:
        pass
    labels = host.rstrip(".").split(".")
    if (
        not host
        or len(host) > 253
        or not all(_HOST_LABEL.fullmatch(label) for label in labels)
        or labels[-1].isdigit()
    ):
        raise ValueError(
            "Host address must be a host name or IP address, for example 127.0.0.1 or gpu-box.local:11434."
        )
    return text
