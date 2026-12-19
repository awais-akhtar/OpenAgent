"""Stage 6 local AI infrastructure management."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import platform
import re
import shutil
import threading
import time
from contextlib import ExitStack, contextmanager
from typing import Any, Callable
from urllib.parse import urlparse
from urllib.request import url2pathname
from uuid import uuid4

from openagent.domain.models.model_rows import adapter_row, marketplace_row, model_job_row, model_row, quant_row
from openagent.domain.models.ollama_helpers import ollama_progress, ollama_pull_name
from openagent.infrastructure.persistence.owner_space import carry_account
from openagent.domain.models.ultra_model_engine import locate_llama_server
from openagent.infrastructure.runtime.core_runtime import CPU_MODEL_STACK, adaptive_quantization_plan, detect_total_memory_gb, model_profiles, smooth_runtime_profile
from openagent.domain.security.egress import EgressClient
from openagent.infrastructure.util.files import sha256_file, is_link, is_within
from openagent.model_gateway import ModelGateway, _strict_local_model_storage, local_http_available
from openagent.infrastructure.persistence.models import AuditEvent, stable_id, utc_now
from openagent.infrastructure.persistence.data_paths import StoredPathOutsideDataDir, migrate_column, resolve_stored_path, storable_path
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.limits import MIB
from openagent.infrastructure.util.text import stored_error_text

logger = logging.getLogger(__name__)


class ModelDownloadError(RuntimeError):
    """Raised when a model download crosses a boundary without approval."""


# Explicit model-ops lifecycle. This is additive to the simple
# registered/available status already written by register_model/
# download_model (untouched) — richer state tracking is opt-in via
# LocalAIInfrastructure.transition_model_lifecycle.
MODEL_LIFECYCLE_STATES: tuple[str, ...] = ("discovered", "downloading", "ready", "serving", "degraded", "failed")

MODEL_FAILURE_REASONS: tuple[str, ...] = (
    "download_failed",
    "checksum_mismatch",
    "insufficient_memory",
    "port_in_use",
    "dependency_missing",
    "timeout",
    "unknown",
)

_MODEL_LIFECYCLE_TRANSITIONS: dict[str, set[str]] = {
    "discovered": {"downloading", "ready", "failed"},
    "downloading": {"ready", "failed", "degraded"},
    "ready": {"serving", "degraded", "failed", "downloading"},
    "serving": {"degraded", "failed", "ready"},
    "degraded": {"ready", "serving", "failed"},
    "failed": {"discovered", "downloading"},
}


class LocalAIInfrastructure:
    def __init__(self, store: OpenAgentStore, gateway: ModelGateway | None = None):
        self.store = store
        self.gateway = gateway or ModelGateway()
        self.egress = EgressClient()
        self.model_root = (self.store.data_dir / "models").resolve()
        if not is_within(self.model_root, self.store.data_dir, allow_equal=False):
            raise ValueError("Model directory is outside the local data directory.")
        self.model_root.mkdir(parents=True, exist_ok=True)
        self.initialize()
        self._recover_model_deletions()
        self.seed_marketplace()
        self.seed_acceleration_adapters()

    @staticmethod
    def _require_nvme(path: Path) -> None:
        from openagent.adaptive_engine.residency.nvme_storage import require_nvme_path
        require_nvme_path(path)

    def _recover_model_deletions(self) -> None:
        """Recover files staged before an interrupted model deletion."""
        for staged in self.model_root.glob(".pending-delete-*"):
            model_id = staged.name.removeprefix(".pending-delete-")
            if not re.fullmatch(r"[0-9a-f]{32}", model_id):
                continue
            try:
                with self.store.session() as connection:
                    connection.execute("BEGIN IMMEDIATE")
                    if is_link(staged) or not staged.is_file():
                        continue
                    row = connection.execute("SELECT local_path FROM local_models WHERE id = ?", (model_id,)).fetchone()
                    if row is None:
                        staged.unlink(missing_ok=True)
                        continue
                    if not row["local_path"]:
                        continue
                    target = Path(resolve_stored_path(self.store.data_dir, row["local_path"]))
                    if not is_within(target, self.model_root, allow_equal=False):
                        continue
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(staged, target)
                    elif target.is_file() and sha256_file(target) == sha256_file(staged):
                        staged.unlink(missing_ok=True)
                    else:
                        logger.warning("Conflicting model files retained for %s", model_id)
            except (OSError, ValueError, RuntimeError):
                logger.exception("Could not recover staged model file %s", staged.name)

    @contextmanager
    def _stage_model_deletion(self, path: Path, model_id: str):
        if not re.fullmatch(r"[0-9a-f]{32}", model_id):
            raise ValueError("Invalid model identifier for file deletion.")
        staged = self.model_root / f".pending-delete-{model_id}"
        if is_link(staged) or staged.exists():
            raise ValueError("A previous model deletion is pending recovery.")
        os.replace(path, staged)
        try:
            yield
        except BaseException:
            if not path.exists():
                os.replace(staged, path)
            raise
        else:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove staged model file %s", staged.name)

    def initialize(self) -> None:
        with self.store.session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS local_models (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    source_url TEXT NOT NULL DEFAULT '',
                    local_path TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    sha256 TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_quantizations (
                    id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    method TEXT NOT NULL,
                    bits INTEGER NOT NULL,
                    format TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(model_id) REFERENCES local_models(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS model_benchmarks (
                    id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    duration_ms REAL NOT NULL,
                    tokens_per_second REAL NOT NULL,
                    hardware_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(model_id) REFERENCES local_models(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS hardware_profiles (
                    id TEXT PRIMARY KEY,
                    profile_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS acceleration_adapters (
                    id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    hardware TEXT NOT NULL,
                    available INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS inference_clusters (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_marketplace (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    recommended_engine TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS model_setup_jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    project TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model_name TEXT NOT NULL DEFAULT '',
                    model_id TEXT NOT NULL DEFAULT '',
                    progress INTEGER NOT NULL DEFAULT 0,
                    current_step TEXT NOT NULL DEFAULT '',
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_model_setup_jobs_project_updated
                    ON model_setup_jobs(project, updated_at DESC);

                CREATE TABLE IF NOT EXISTS model_diagnostics (
                    id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT '',
                    reason TEXT NOT NULL DEFAULT '',
                    detail_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_model_diagnostics_model_created
                    ON model_diagnostics(model_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS model_dependencies (
                    model_id TEXT NOT NULL,
                    dependent_kind TEXT NOT NULL,
                    dependent_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(model_id, dependent_kind, dependent_id)
                );

                CREATE TABLE IF NOT EXISTS model_tool_assignments (
                    model_id TEXT NOT NULL,
                    tool_id TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    config_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(model_id, tool_id)
                );
                """
            )
        # Downloaded models live in this data folder; rows record them
        # relative to it so a copied or moved data folder uses its own copy.
        with self.store.session() as connection:
            migrate_column(connection, table="local_models", key="id", column="local_path",
                           data_dir=self.store.data_dir, managed_dirs=("models",))

    def _model(self, row: Any) -> dict[str, Any]:
        model = model_row(row)
        try:
            model["local_path"] = resolve_stored_path(self.store.data_dir, row["local_path"])
        except StoredPathOutsideDataDir:
            model["local_path"] = ""
        return model

    def seed_marketplace(self) -> None:
        models = [
            ("smollm2-135m-q1-58", "SmolLM2 135M Q1.58", "llamacpp", "llama.cpp", {"size": "135M", "format": "gguf", "quantization": "Q1.58", "ram_gb": 3, "tier": "survival-cpu"}),
            ("gemma3-2b-q4", "Gemma 3 2B Q4", "ollama", "ollama", {"size": "2B", "quantization": "Q4_K_M", "ram_gb": 6, "tier": "speed-cpu", "roles": ["chat", "speed"], "model": "gemma3:2b", "tokens_per_second_hint": "fast"}),
            ("phi4-mini-3.8b-q4", "Phi-4 Mini 3.8B Q4", "ollama", "ollama", {"size": "3.8B", "quantization": "Q4_K_M", "ram_gb": 8, "tier": "default-cpu", "roles": ["chat", "agent", "research", "reasoning"], "model": "phi4-mini", "context_hint": "long"}),
            ("qwen2.5vl-3b-q4", "Qwen2.5-VL 3B Q4", "ollama", "ollama", {"size": "3.75B", "quantization": "Q4_K_M", "download_gb": 3.2, "ram_gb": 8, "tier": "vision-default", "roles": ["vision", "image", "document"], "model": "qwen2.5vl:3b", "context_hint": "125k"}),
            ("qwen2.5-coder-3b-q4", "Qwen2.5 Coder 3B Q4", "ollama", "ollama", {"size": "3B", "quantization": "Q4_K_M", "ram_gb": 8, "tier": "code-default", "roles": ["code", "debugging", "sql", "python"], "model": "qwen2.5-coder:3b"}),
            ("deepseek-coder-1.3b-q4", "DeepSeek Coder 1.3B Q4", "ollama", "ollama", {"size": "1.3B", "quantization": "Q4_K_M", "ram_gb": 4, "tier": "code-survival", "roles": ["code", "low-resource"], "model": "deepseek-coder:1.3b"}),
            ("llama3.2-3b-q4", "Llama 3.2 3B Q4", "ollama", "ollama", {"size": "3B", "quantization": "Q4_K_M", "ram_gb": 8, "tier": "rag-extraction", "roles": ["rag", "summarization", "extraction"], "model": "llama3.2:3b"}),
            ("qwen2.5-7b-q4", "Qwen2.5 7B Q4", "ollama", "ollama", {"size": "7B", "license": "community", "quantization": "Q4_K_M", "ram_gb": 16, "tier": "research-high-context", "roles": ["research", "agents", "json", "tool-calling"], "model": "qwen2.5:7b"}),
            ("qwen2.5-0.5b-q4", "Qwen2.5 0.5B Q4", "ollama", "ollama", {"size": "0.5B", "quantization": "Q4_K_M", "ram_gb": 4, "tier": "legacy-ultra-light"}),
            ("qwen2.5-0.5b-q2", "Qwen2.5 0.5B Q2", "ollama", "ollama", {"size": "0.5B", "quantization": "Q2_K", "ram_gb": 5, "tier": "legacy-micro-cpu"}),
            ("qwen2.5-coder-1.5b-q4", "Qwen2.5 Coder 1.5B Q4", "ollama", "ollama", {"size": "1.5B", "quantization": "Q4_K_M", "ram_gb": 6, "tier": "legacy-code-light"}),
            ("smollm2-1.7b-q4", "SmolLM2 1.7B Q4", "llamacpp", "llama.cpp", {"size": "1.7B", "format": "gguf", "quantization": "Q4_K_M", "ram_gb": 6, "tier": "legacy-research-light"}),
            ("llama3.1-8b", "Llama 3.1 8B", "ollama", "ollama", {"size": "8B", "license": "community", "ram_gb": 16, "tier": "large"}),
            ("qwen2.5-7b", "Qwen2.5 7B", "ollama", "ollama", {"size": "7B", "license": "community", "ram_gb": 16, "tier": "large"}),
            ("mistral-7b", "Mistral 7B", "llamacpp", "llama.cpp", {"size": "7B", "format": "gguf", "ram_gb": 16, "tier": "large"}),
            ("openagent-local", "OpenAgent Local Deterministic", "local", "local", {"offline": True}),
        ]
        with self.store.session() as connection:
            for model_id, name, provider, engine, metadata in models:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO model_marketplace (
                        id, name, provider, recommended_engine, metadata_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (model_id, name, provider, engine, json.dumps(metadata, sort_keys=True)),
                )

    def seed_acceleration_adapters(self) -> None:
        machine = platform.machine().lower()
        adapters = [
            ("cpu", "CPU", "cpu", True, {}),
            ("cuda", "NVIDIA CUDA", "nvidia", False, {}),
            ("rocm", "AMD ROCm", "amd", False, {}),
            ("metal", "Apple Metal", "apple", "arm" in machine and platform.system() == "Darwin", {}),
            ("onnxruntime", "ONNX Runtime", "cross-platform", True, {}),
            ("tensorrt", "TensorRT", "nvidia", False, {}),
        ]
        with self.store.session() as connection:
            for adapter_id, label, hardware, available, metadata in adapters:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO acceleration_adapters (
                        id, label, hardware, available, metadata_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (adapter_id, label, hardware, 1 if available else 0, json.dumps(metadata)),
                )

    def register_model(
        self,
        *,
        name: str,
        provider: str,
        source_url: str = "",
        local_path: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        model_id = stable_id("model", name, provider, source_url or local_path)
        now = utc_now()
        local_file = Path(local_path) if local_path else None
        # A path is a locator, not proof of an installed model. Missing files
        # must not appear runnable in Live Models after registration.
        file_available = bool(local_file and local_file.is_file())
        status = "available" if file_available else "registered"
        size = local_file.stat().st_size if file_available and local_file else 0
        digest = sha256_file(local_file) if file_available and local_file else ""
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO local_models (
                    id, name, provider, source_url, local_path, status, size_bytes,
                    sha256, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM local_models WHERE id = ?), ?), ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name, provider = excluded.provider,
                    source_url = excluded.source_url, local_path = excluded.local_path,
                    status = excluded.status, size_bytes = excluded.size_bytes,
                    sha256 = excluded.sha256, metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    model_id,
                    name,
                    provider,
                    source_url,
                    storable_path(self.store.data_dir, local_path) if local_path else "",
                    status,
                    size,
                    digest,
                    json.dumps(metadata or {}, sort_keys=True),
                    model_id,
                    now,
                    now,
                ),
            )
        return self.get_model(model_id) or {}

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute("SELECT * FROM local_models WHERE id = ?", (model_id,)).fetchone()
        return self._model(row) if row else None

    def models(self) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute("SELECT * FROM local_models ORDER BY updated_at DESC").fetchall()
        return [self._model(row) for row in rows]

    def download_model(self, model_id: str, *, allow_network: bool = False) -> dict[str, Any]:
        model = self.get_model(model_id)
        if model is None:
            raise ValueError(f"Unknown model '{model_id}'.")
        source = model["source_url"]
        if not source:
            raise ModelDownloadError("Model has no source_url.")
        parsed = urlparse(source)
        target = self.model_root / f"{model_id}.bin"
        if not is_within(target, self.model_root, allow_equal=False) or target.parent != self.model_root:
            raise ModelDownloadError("Model destination is outside the local model directory.")
        if _strict_local_model_storage():
            try:
                self._require_nvme(self.model_root)
            except Exception as exc:
                raise ModelDownloadError(f"Model download blocked: OpenAgent model storage is not proven NVMe-backed: {exc}") from exc
        partial = target.with_suffix(target.suffix + ".part")
        if is_link(partial):
            raise ModelDownloadError("Model partial file must not be a link.")
        expected_sha256 = str(model.get("metadata", {}).get("sha256", "")).strip().lower()
        is_windows_drive = len(parsed.scheme) == 1 and len(source) > 2 and source[1] == ":"
        if parsed.scheme in {"", "file"} or is_windows_drive:
            if parsed.scheme == "file":
                if parsed.netloc not in ("", "localhost"):
                    raise ModelDownloadError("Remote file URLs are not supported.")
                source_path = Path(url2pathname(parsed.path)).resolve()
            else:
                source_path = Path(source).resolve()
            shutil.copyfile(source_path, partial)
        elif parsed.scheme in {"http", "https"}:
            if not allow_network:
                raise ModelDownloadError("Network model downloads require allow_network=true.")
            try:
                self.egress.download(
                    source, partial, approved=allow_network, purpose=f"model download: {model_id}",
                    timeout_seconds=120, resume=True,
                )
            except Exception as exc:
                self._set_model_download_state(model_id, "downloading", partial.stat().st_size if partial.exists() else 0,
                    stored_error_text(exc, "The download was interrupted."))
                raise ModelDownloadError(f"Model download paused after {partial.stat().st_size if partial.exists() else 0} bytes: {exc}") from exc
        else:
            raise ModelDownloadError(f"Unsupported model source scheme '{parsed.scheme}'.")
        digest = sha256_file(partial)
        if expected_sha256 and digest.lower() != expected_sha256:
            size = partial.stat().st_size
            # A complete file with the wrong hash is corrupt; resuming onto it can never succeed.
            partial.unlink(missing_ok=True)
            self._set_model_download_state(model_id, "failed", size, "checksum_mismatch")
            raise ModelDownloadError("Downloaded model checksum does not match the registered SHA-256 value.")
        partial.replace(target)
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                UPDATE local_models
                SET local_path = ?, status = ?, size_bytes = ?, sha256 = ?, updated_at = ?
                WHERE id = ?
                """,
                (storable_path(self.store.data_dir, target), "available", target.stat().st_size, digest, now, model_id),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="local_ai",
                action="model.download",
                resource=f"model:{model_id}",
                project="default",
                metadata={"allow_network": allow_network, "source": source},
            )
        )
        return self.get_model(model_id) or {}

    def probe_model(self, model_id: str) -> dict[str, Any]:
        model = self.get_model(model_id)
        if model is None:
            raise ValueError(f"Unknown model '{model_id}'.")
        local_path = str(model.get("local_path", ""))
        path = Path(local_path).expanduser() if local_path and "://" not in local_path else None
        exists = bool(path and path.exists())
        digest = sha256_file(path) if path and path.is_file() else ""
        expected = str(model.get("sha256", ""))
        storage_admission: dict[str, Any] = {"admitted": False, "reason": "unverified"}
        if path and exists:
            try:
                if _strict_local_model_storage():
                    self._require_nvme(path)
                storage_admission = {"admitted": True, "tier": "nvme"}
            except Exception as exc:
                storage_admission = {"admitted": False, "reason": str(exc)[:400]}
        elif local_path.startswith("ollama://"):
            try:
                storage_admission = self.gateway._providers["ollama"].storage_admission_status(local_path.removeprefix("ollama://"))
            except Exception as exc:
                storage_admission = {"admitted": False, "reason": str(exc)[:400]}
        elif local_path.startswith("llamacpp://"):
            storage_admission = {"admitted": False, "reason": "llama.cpp model path must be a local NVMe GGUF file"}
        ready = bool(exists and storage_admission.get("admitted")) or bool(
            local_path.startswith("ollama://") and storage_admission.get("admitted")
        )
        return {
            "model_id": model_id,
            "status": "ready" if ready else "unavailable",
            "storage_admission": storage_admission,
            "local_path": local_path,
            "exists": exists,
            "size_bytes": path.stat().st_size if path and path.is_file() else model.get("size_bytes", 0),
            "sha256": digest,
            # None means nothing was compared: no recorded checksum, or no file to hash.
            "checksum_valid": expected.lower() == digest if expected and digest else None,
            "dependents": self.model_dependents(model_id),
            "tools": self.model_tools(model_id),
        }

    def add_model_dependency(self, model_id: str, dependent_kind: str, dependent_id: str) -> dict[str, Any]:
        kind = dependent_kind.strip()
        identifier = dependent_id.strip()
        if not kind or not identifier:
            raise ValueError("dependent_kind and dependent_id are required.")
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute("SELECT 1 FROM local_models WHERE id = ?", (model_id,)).fetchone():
                raise ValueError(f"Unknown model '{model_id}'.")
            connection.execute(
                "INSERT OR REPLACE INTO model_dependencies (model_id, dependent_kind, dependent_id, created_at) VALUES (?, ?, ?, ?)",
                (model_id, kind, identifier, utc_now()),
            )
        return {"model_id": model_id, "dependent_kind": kind, "dependent_id": identifier}

    def model_dependents(self, model_id: str) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM model_dependencies WHERE model_id = ? ORDER BY dependent_kind, dependent_id", (model_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def assign_tool(self, model_id: str, tool_id: str, *, enabled: bool = True, config: dict[str, Any] | None = None) -> dict[str, Any]:
        tool_id = tool_id.strip()
        if not tool_id:
            raise ValueError("tool_id is required.")
        now = utc_now()
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute("SELECT 1 FROM local_models WHERE id = ?", (model_id,)).fetchone():
                raise ValueError(f"Unknown model '{model_id}'.")
            connection.execute(
                """
                INSERT INTO model_tool_assignments (model_id, tool_id, enabled, config_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id, tool_id) DO UPDATE SET enabled = excluded.enabled,
                    config_json = excluded.config_json, updated_at = excluded.updated_at
                """,
                (model_id, tool_id, 1 if enabled else 0, json.dumps(config or {}, sort_keys=True), now, now),
            )
        return {"model_id": model_id, "tool_id": tool_id, "enabled": enabled, "config": config or {}}

    def model_tools(self, model_id: str) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute("SELECT * FROM model_tool_assignments WHERE model_id = ? ORDER BY tool_id", (model_id,)).fetchall()
        return [
            {"model_id": row["model_id"], "tool_id": row["tool_id"], "enabled": bool(row["enabled"]), "config": json.loads(row["config_json"] or "{}")}
            for row in rows
        ]

    def _set_model_download_state(self, model_id: str, status: str, bytes_downloaded: int, error: str) -> None:
        model = self.get_model(model_id)
        metadata = dict(model.get("metadata", {})) if model else {}
        metadata["download"] = {"bytes_downloaded": bytes_downloaded, "error": error, "resumable": True}
        with self.store.session() as connection:
            connection.execute(
                "UPDATE local_models SET status = ?, size_bytes = ?, metadata_json = ?, updated_at = ? WHERE id = ?",
                (status, bytes_downloaded, json.dumps(metadata, sort_keys=True), utc_now(), model_id),
            )

    def pull_ollama_model(
        self,
        model_name: str,
        *,
        allow_network: bool = False,
        project: str = "default",
        timeout_seconds: int = 3600,
        progress_callback: Callable[[int, str], None] | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        role: str = "chat",
    ) -> dict[str, Any]:
        pull_name = ollama_pull_name(model_name)
        if not pull_name:
            raise ModelDownloadError("model_name is required.")
        if not allow_network:
            raise ModelDownloadError("Ollama model pulls require allow_network=true because they may download model files.")
        if cancel_requested is not None and cancel_requested():
            raise ModelDownloadError("Model download cancelled.")
        # Storage admission is always strict. A direct Ollama CLI may target a
        # different daemon via OLLAMA_HOST, so pulls always use the provider's
        # admitted loopback endpoint.
        ollama_provider = self.gateway.providers.get("ollama")
        if ollama_provider is None:
            raise ModelDownloadError("Strict storage admission requires the configured OpenAgent Ollama provider.")
        try:
            admitted_installed = ollama_provider.installed_models()
            if not admitted_installed:
                raise ModelDownloadError("No installed Ollama model proves the daemon's backing store is NVMe; configure its model store on NVMe before pulling.")
            ollama_provider.admit_model_storage(admitted_installed[0])
        except Exception as exc:
            raise ModelDownloadError(f"Ollama pull blocked by storage admission: {exc}") from exc
        stdout = ""
        stderr = ""
        returncode = 0
        base_url = ollama_provider.base_url.rstrip("/")
        if not local_http_available(f"{base_url}/api/tags"):
            raise ModelDownloadError(
                "Ollama was not found on PATH and the local Ollama server is not reachable at "
                f"{base_url}. Install/start Ollama, then use Setup Chat Model again."
            )
        stream = progress_callback is not None or cancel_requested is not None
        body = json.dumps({"name": pull_name, "stream": stream}).encode("utf-8")
        try:
            def report_progress(line: str) -> None:
                if cancel_requested and cancel_requested():
                    raise ModelDownloadError("Model download cancelled.")
                if progress_callback is not None and line.strip():
                    progress, message = ollama_progress(line)
                    progress_callback(progress, message)

            response = self.egress.fetch(
                f"{base_url}/api/pull", approved=True, allow_loopback=True,
                purpose=f"Ollama model pull: {pull_name}", body=body,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
                timeout_seconds=timeout_seconds, max_response_bytes=20 * MIB,
                allowed_content_types={"application/json", "application/x-ndjson"},
                on_line=report_progress if stream else None,
                cancelled=cancel_requested,
            )
            stdout = response.body.decode("utf-8", errors="replace")
            if cancel_requested and cancel_requested():
                raise ModelDownloadError("Model download cancelled.")
            records = [json.loads(line) for line in stdout.splitlines() if line.strip()]
            for record in records:
                if not isinstance(record, dict):
                    raise ModelDownloadError("Ollama returned an invalid pull response.")
                if record.get("error"):
                    raise ModelDownloadError(str(record["error"])[:600])
            if not records or records[-1].get("status") != "success":
                raise ModelDownloadError("Ollama pull ended without reporting success.")
            try:
                ollama_provider.admit_model_storage(pull_name)
            except Exception as exc:
                raise ModelDownloadError(f"Ollama downloaded model failed NVMe path admission: {exc}") from exc
        except Exception as exc:
            if isinstance(exc, ModelDownloadError):
                raise
            if isinstance(exc, InterruptedError) and cancel_requested and cancel_requested():
                raise ModelDownloadError("Model download cancelled.") from exc
            raise ModelDownloadError(f"Ollama HTTP pull failed: {exc}") from exc
        model = self.register_model(
            name=pull_name,
            provider="ollama",
            source_url=f"ollama://{pull_name}",
            local_path=f"ollama://{pull_name}",
            metadata={
                "pulled_by": "ollama",
                "downloaded_for": f"openagent-{role}",
                "roles": [role],
                "runtime": "local-model-server",
            },
        )
        # An Ollama URI is not a local file. The successful pull above, rather
        # than the URI alone, is the evidence that this model is available.
        with self.store.session() as connection:
            connection.execute(
                "UPDATE local_models SET status = ? WHERE id = ?",
                ("available", model["id"]),
            )
        model = self.get_model(model["id"]) or model
        self.store.add_audit_event(
            AuditEvent(
                actor="local_ai",
                action="model.ollama_pull",
                resource=f"model:{pull_name}",
                project=project,
                metadata={"allow_network": allow_network, "returncode": returncode, "used_cli": False, "storage_admitted": True},
            )
        )
        return {
            "model": model,
            "ollama_model": pull_name,
            "command": f"POST {base_url}/api/pull",
            "stdout": stdout[-1200:],
            "stderr": stderr[-1200:],
            "privacy_boundary": "The user explicitly requested an Ollama pull. Model files are downloaded by the local Ollama runtime into its local model store.",
        }

    def model_tool_status(self) -> dict[str, Any]:
        """Report local model runner availability without starting downloads."""
        ollama = shutil.which("ollama")
        llama_server = locate_llama_server() or None
        llama_cli = shutil.which("llama-cli") or shutil.which("llama")
        providers = {provider["id"]: provider for provider in self.gateway.specs()}
        ollama_url = os.environ.get("OPENAGENT_OLLAMA_URL", "http://127.0.0.1:11434")
        llamacpp_url = os.environ.get("OPENAGENT_LLAMACPP_URL", "http://127.0.0.1:8080")
        ollama_server_available = local_http_available(f"{ollama_url.rstrip('/')}/api/tags")
        llamacpp_server_available = local_http_available(f"{llamacpp_url.rstrip('/')}/v1/models")
        ollama_spec = providers.get("ollama", {})
        installed_ollama_models = list(ollama_spec.get("installed_models", [])) if isinstance(ollama_spec.get("installed_models"), list) else []
        return {
            "ollama": {
                "available": bool(ollama_spec.get("available")),
                "path": ollama or "",
                "server_available": ollama_server_available,
                "model_ready": bool(providers.get("ollama", {}).get("available")),
                "default_model_ready": bool(ollama_spec.get("default_model_ready")),
                "model": os.environ.get("OPENAGENT_OLLAMA_MODEL", CPU_MODEL_STACK["chat"]),
                "selected_model": str(ollama_spec.get("selected_model", "")),
                "installed_models": installed_ollama_models,
                "installed_model_count": len(installed_ollama_models),
                "storage_admission": ollama_spec.get("storage_admission", {"admitted": False, "reason": "no admitted Ollama model"}),
                "url": ollama_url,
            },
            "llamacpp": {
                "available": bool(providers.get("llamacpp", {}).get("available")),
                "server_path": llama_server or "",
                "cli_path": llama_cli or "",
                "server_available": llamacpp_server_available,
                "model_ready": bool(providers.get("llamacpp", {}).get("available")),
                "storage_admission": providers.get("llamacpp", {}).get("storage_admission", {"admitted": False, "reason": "model path not proven on NVMe"}),
                "model": os.environ.get("OPENAGENT_LLAMACPP_MODEL", CPU_MODEL_STACK["chat"]),
                "url": llamacpp_url,
            },
            "recommended": {
                "chat": CPU_MODEL_STACK["chat"],
                "code": CPU_MODEL_STACK["code"],
                "research": CPU_MODEL_STACK["research"],
                "speed": CPU_MODEL_STACK["speed"],
                "vision": CPU_MODEL_STACK["vision"],
                "low_resource_code": CPU_MODEL_STACK["low_code"],
            },
            "model_root": str(self.model_root),
            "privacy_boundary": "Tool detection checks local executables and local loopback model servers only.",
        }

    def setup_chat_model(
        self,
        *,
        model_name: str = "",
        allow_network: bool = False,
        project: str = "default",
    ) -> dict[str, Any]:
        return self.setup_task_model(
            task="chat",
            model_name=model_name,
            allow_network=allow_network,
            project=project,
        )

    def setup_task_model(
        self,
        *,
        task: str = "chat",
        model_name: str = "",
        allow_network: bool = False,
        project: str = "default",
        progress_callback: Callable[[int, str], None] | None = None,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Prepare the default chat model using the best available local runner."""
        task = (task or "chat").strip().lower()
        default_model = {
            "chat": CPU_MODEL_STACK["chat"],
            "reasoning": CPU_MODEL_STACK["research"],
            "research": CPU_MODEL_STACK["research"],
            "code": CPU_MODEL_STACK["code"],
            "speed": CPU_MODEL_STACK["speed"],
            "vision": CPU_MODEL_STACK["vision"],
        }.get(task, CPU_MODEL_STACK["chat"])
        requested = ollama_pull_name(model_name or default_model)
        tools = self.model_tool_status()
        if tools["ollama"]["available"]:
            pulled = self.pull_ollama_model(
                requested,
                allow_network=allow_network,
                project=project,
                progress_callback=progress_callback,
                cancel_requested=cancel_requested,
                role=task,
            )
            return {
                "runner": "ollama",
                "model": pulled["model"],
                "ollama_model": pulled["ollama_model"],
                "command": pulled["command"],
                "tool_status": self.model_tool_status(),
                "next_step": f"Keep provider routing on Auto. OpenAgent can use {requested} for {task} turns through the local Ollama server.",
                "privacy_boundary": pulled["privacy_boundary"],
            }
        if tools["llamacpp"]["available"]:
            raise ModelDownloadError(
                "llama.cpp is installed, but one-click model pulls need Ollama. "
                "Put a local .gguf path in Existing local path and click Register GGUF Model, "
                "then run llama-server with the command OpenAgent returns."
            )
        raise ModelDownloadError(
            "No supported local model runner was found on PATH. Install Ollama for one-click downloads, "
            "or install llama.cpp and register a local .gguf model path."
        )

    def create_setup_chat_job(
        self,
        *,
        model_name: str = "",
        allow_network: bool = False,
        project: str = "default",
        task: str = "chat",
        run_inline: bool = False,
    ) -> dict[str, Any]:
        task = (task or "chat").strip().lower()
        requested = ollama_pull_name(model_name or {
            "code": CPU_MODEL_STACK["code"],
            "reasoning": CPU_MODEL_STACK["research"],
            "research": CPU_MODEL_STACK["research"],
            "speed": CPU_MODEL_STACK["speed"],
            "vision": CPU_MODEL_STACK["vision"],
        }.get(task, CPU_MODEL_STACK["chat"]))
        job_kind = f"setup-{task}"
        job_id = stable_id("model-job", job_kind, requested, project, utc_now(), uuid4().hex)
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO model_setup_jobs (
                    id, kind, project, status, model_name, progress, current_step,
                    result_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    job_kind,
                    project,
                    "queued",
                    requested,
                    1,
                    f"Queued local {task} model setup.",
                    json.dumps(
                        {
                            "allow_network": allow_network,
                            "task": task,
                            "privacy_boundary": (
                                "This job may download model files only when allow_network is true. "
                                "All job state is stored in the local OpenAgent data directory."
                            ),
                        },
                        sort_keys=True,
                    ),
                    now,
                    now,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="local_ai",
                action=f"model.setup_{task}.queued",
                resource=f"model_job:{job_id}",
                project=project,
                metadata={"model": requested, "allow_network": allow_network},
            )
        )
        if run_inline:
            self.run_setup_chat_job(job_id, model_name=requested, allow_network=allow_network, project=project, task=task)
        else:
            thread = threading.Thread(
                target=carry_account(self.run_setup_chat_job),
                kwargs={"job_id": job_id, "model_name": requested, "allow_network": allow_network, "project": project, "task": task},
                daemon=True,
            )
            thread.start()
        return self.model_job(job_id, project=project) or {}

    def run_setup_chat_job(
        self,
        job_id: str,
        *,
        model_name: str,
        allow_network: bool,
        project: str = "default",
        task: str = "chat",
    ) -> None:
        task = (task or "chat").strip().lower()
        try:
            if self._job_cancel_requested(job_id, project=project):
                self._update_model_job(job_id, project=project, status="cancelled", progress=100, current_step="Cancelled before start.", completed=True)
                return
            self._update_model_job(job_id, project=project, status="running", progress=8, current_step="Checking local model runners.")
            tools = self.model_tool_status()
            self._update_model_job(job_id, project=project, progress=18, current_step="Runner check complete.", result_patch={"tool_status": tools})
            if self._job_cancel_requested(job_id, project=project):
                self._update_model_job(job_id, project=project, status="cancelled", progress=100, current_step="Cancelled before model setup.", completed=True)
                return
            self._update_model_job(job_id, project=project, progress=35, current_step=f"Preparing {model_name} for local {task}.")
            result = self.setup_task_model(
                task=task,
                model_name=model_name,
                allow_network=allow_network,
                project=project,
                progress_callback=lambda progress, message: self._update_model_job(
                    job_id,
                    project=project,
                    progress=35 + round(max(0, min(100, progress)) * 0.4),
                    current_step=message,
                ),
                cancel_requested=lambda: self._job_cancel_requested(job_id, project=project),
            )
            model = result.get("model") if isinstance(result.get("model"), dict) else {}
            model_id = str(model.get("id", ""))
            self._update_model_job(
                job_id,
                project=project,
                progress=78,
                current_step="Model setup finished; running a local benchmark.",
                model_id=model_id,
                result_patch={"setup": result},
            )
            benchmark: dict[str, Any] | None = None
            if model_id and not self._job_cancel_requested(job_id, project=project):
                try:
                    benchmark = self.benchmark(model_id, prompt="Hello OpenAgent")
                except Exception as exc:  # benchmark should not make a successful pull look failed
                    benchmark = {"warning": stored_error_text(exc, "The benchmark could not run.")}
            status = "cancelled" if self._job_cancel_requested(job_id, project=project) else "completed"
            step = "Cancelled after setup." if status == "cancelled" else f"{task.title()} model is ready for Auto routing."
            self._update_model_job(
                job_id,
                project=project,
                status=status,
                progress=100,
                current_step=step,
                model_id=model_id,
                result_patch={"setup": result, "benchmark": benchmark, "tool_status": self.model_tool_status()},
                completed=True,
            )
            status = (self.model_job(job_id, project=project) or {}).get("status", status)
            self.store.add_audit_event(
                AuditEvent(
                    actor="local_ai",
                    action=f"model.setup_{task}.{status}",
                    resource=f"model_job:{job_id}",
                    project=project,
                    metadata={"model": model_name, "model_id": model_id},
                )
            )
        except Exception as exc:
            if self._job_cancel_requested(job_id, project=project):
                self._update_model_job(
                    job_id,
                    project=project,
                    status="cancelled",
                    progress=100,
                    current_step="Model setup cancelled.",
                    error="",
                    completed=True,
                )
                return
            reason = stored_error_text(
                exc, "Model setup failed; see the server log.", keep=(ValueError, LookupError, ModelDownloadError))
            self._update_model_job(
                job_id,
                project=project,
                status="failed",
                progress=100,
                current_step="Model setup failed.",
                error=reason,
                result_patch={"tool_status": self.model_tool_status()},
                completed=True,
            )
            self.store.add_audit_event(
                AuditEvent(
                    actor="local_ai",
                    action=f"model.setup_{task}.{(self.model_job(job_id, project=project) or {}).get('status', 'failed')}",
                    resource=f"model_job:{job_id}",
                    project=project,
                    status="failed",
                    metadata={"model": model_name, "error": reason},
                )
            )

    def model_job(self, job_id: str, *, project: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM model_setup_jobs WHERE id = ? AND project = ?",
                (job_id, project),
            ).fetchone()
        return model_job_row(row) if row else None

    def model_jobs(
        self,
        *,
        project: str = "default",
        status: str = "",
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 100))
        with self.store.session() as connection:
            if status:
                rows = connection.execute(
                    """
                    SELECT * FROM model_setup_jobs
                    WHERE project = ? AND status = ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (project, status, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM model_setup_jobs
                    WHERE project = ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (project, limit),
                ).fetchall()
        return [model_job_row(row) for row in rows]

    def cancel_model_job(self, job_id: str, *, project: str) -> dict[str, Any]:
        job = self.model_job(job_id, project=project)
        if job is None:
            raise ValueError(f"Unknown model job '{job_id}'.")
        with self.store.session() as connection:
            changed = connection.execute(
                """UPDATE model_setup_jobs SET cancel_requested = 1, updated_at = ?, current_step = ?
                   WHERE id = ? AND project = ? AND cancel_requested = 0
                   AND status NOT IN ('completed', 'failed', 'cancelled')""",
                (
                    utc_now(),
                    "Cancellation requested; the current local engine call may finish first.",
                    job_id,
                    project,
                ),
            ).rowcount
        if not changed:
            return self.model_job(job_id, project=project) or job
        self.store.add_audit_event(
            AuditEvent(
                actor="local_ai",
                action="model.job.cancel_requested",
                resource=f"model_job:{job_id}",
                project=str(job.get("project", "default")),
                metadata={"kind": job.get("kind", "")},
            )
        )
        return self.model_job(job_id, project=project) or job

    def _job_cancel_requested(self, job_id: str, *, project: str) -> bool:
        job = self.model_job(job_id, project=project)
        return bool(job and job.get("cancel_requested"))

    def _update_model_job(
        self,
        job_id: str,
        *,
        project: str,
        status: str | None = None,
        progress: int | None = None,
        current_step: str | None = None,
        model_id: str | None = None,
        result_patch: dict[str, Any] | None = None,
        error: str | None = None,
        completed: bool = False,
    ) -> None:
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM model_setup_jobs WHERE id = ? AND project = ?", (job_id, project)
            ).fetchone()
            if row is None or row["status"] in ("completed", "failed", "cancelled"):
                return
            job = model_job_row(row)
            result = dict(job.get("result", {}))
            if result_patch:
                result.update(result_patch)
            now = utc_now()
            next_progress = int(progress if progress is not None else job["progress"])
            values = {
                "status": status if status is not None else job["status"],
                "progress": max(0, min(100, next_progress)),
                "current_step": current_step if current_step is not None else job["current_step"],
                "model_id": model_id if model_id is not None else job["model_id"],
                "result_json": json.dumps(result, sort_keys=True),
                "error": error if error is not None else job["error"],
                "updated_at": now,
                "completed_at": now if completed else job["completed_at"],
            }
            connection.execute(
                """
                UPDATE model_setup_jobs
                SET status = CASE WHEN ? AND cancel_requested = 1 THEN 'cancelled' ELSE ? END,
                    progress = ?,
                    current_step = CASE WHEN ? AND cancel_requested = 1 THEN 'Model setup cancelled.' ELSE ? END,
                    model_id = ?, result_json = ?,
                    error = CASE WHEN ? AND cancel_requested = 1 THEN '' ELSE ? END,
                    updated_at = ?,
                    completed_at = ?
                WHERE id = ? AND project = ?
                """,
                (
                    completed,
                    values["status"],
                    values["progress"],
                    completed,
                    values["current_step"],
                    values["model_id"],
                    values["result_json"],
                    completed,
                    values["error"],
                    values["updated_at"],
                    values["completed_at"],
                    job_id,
                    project,
                ),
            )

    def register_llamacpp_model(
        self,
        *,
        local_path: str,
        name: str = "",
        project: str = "default",
    ) -> dict[str, Any]:
        raw_path = str(local_path or "").strip()
        if not raw_path:
            raise ValueError("local_path is required for llama.cpp GGUF registration.")
        path = Path(raw_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise ValueError(f"GGUF model file was not found: {path}")
        if path.suffix.lower() != ".gguf":
            raise ValueError("llama.cpp registration expects a .gguf model file.")
        if _strict_local_model_storage():
            try:
                self._require_nvme(path)
            except Exception as exc:
                raise ValueError(f"llama.cpp GGUF registration requires an NVMe-backed file: {exc}") from exc
        model_name = name.strip() or path.stem
        server_url = os.environ.get("OPENAGENT_LLAMACPP_URL", "http://127.0.0.1:8080")
        start_command = f'llama-server -m "{path}" -ngl 0 --host 127.0.0.1 --port 8080'
        model = self.register_model(
            name=model_name,
            provider="llamacpp",
            source_url=str(path),
            local_path=str(path),
            metadata={
                "runner": "llama.cpp",
                "format": "gguf",
                "server_url": server_url,
                "start_command": start_command,
                "registered_for": "openagent-chat",
            },
        )
        os.environ["OPENAGENT_LLAMACPP_MODEL"] = model_name
        self.store.add_audit_event(
            AuditEvent(
                actor="local_ai",
                action="model.llamacpp_register",
                resource=f"model:{model['id']}",
                project=project,
                metadata={"local_path": str(path), "server_url": server_url},
            )
        )
        return {
            "model": model,
            "runner": "llamacpp",
            "server_url": server_url,
            "start_command": start_command,
            "next_step": "Start that command in a terminal, then keep Chat provider on Auto or llama.cpp.",
            "privacy_boundary": "The GGUF model stays at the provided local path. OpenAgent stores only a local model record and never uploads the file.",
        }

    def add_quantization(
        self,
        model_id: str,
        *,
        method: str,
        bits: int,
        format: str = "gguf",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        quant_id = stable_id("quant", model_id, method, str(bits), format)
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute("SELECT 1 FROM local_models WHERE id = ?", (model_id,)).fetchone():
                raise ValueError(f"Unknown model '{model_id}'.")
            connection.execute(
                """
                INSERT OR REPLACE INTO model_quantizations (
                    id, model_id, method, bits, format, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (quant_id, model_id, method, bits, format, json.dumps(metadata or {}, sort_keys=True), created_at),
            )
        return {
            "id": quant_id,
            "model_id": model_id,
            "method": method,
            "bits": bits,
            "format": format,
            "metadata": metadata or {},
            "created_at": created_at,
        }

    def quantizations(self, model_id: str) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM model_quantizations WHERE model_id = ? ORDER BY bits",
                (model_id,),
            ).fetchall()
        return [quant_row(row) for row in rows]

    def auto_quantize(
        self,
        model_id: str,
        *,
        task: str = "chat",
        target_ram_gb: float | None = None,
        quantization_mode: str = "auto",
        parameter_count_b: float | None = None,
    ) -> dict[str, Any]:
        model = self.get_model(model_id)
        if model is None:
            raise ValueError(f"Unknown model '{model_id}'.")
        hardware = self.detect_hardware()
        if target_ram_gb is not None:
            hardware = {**hardware, "ram_gb": target_ram_gb}
        if quantization_mode:
            hardware = {**hardware, "quantization_mode": quantization_mode}
        profile = smooth_runtime_profile(task=task, hardware=hardware)
        adaptive_plan = adaptive_quantization_plan(
            task=task,
            target_ram_gb=float(hardware.get("ram_gb", profile.ram_gb)),
            quantization_mode=quantization_mode,
            parameter_count_b=parameter_count_b,
        )
        quantization = self.add_quantization(
            model_id,
            method=profile.quantization_method,
            bits=profile.quantization_bits,
            format="gguf",
            metadata={
                "task": task,
                "status": "planned",
                "smooth_profile": profile.to_dict(),
                "adaptive_plan": adaptive_plan,
                "effective_bits": profile.effective_bits,
                "source_model_size_bytes": model.get("size_bytes", 0),
                "note": (
                    "OpenAgent recorded a safe quantization plan. Actual model conversion should be performed "
                    "by the configured local engine or converter before marking a quantized artifact available."
                ),
            },
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="local_ai",
                action="model.quantization.auto_plan",
                resource=f"model:{model_id}",
                project="default",
                metadata={
                    "task": task,
                    "bits": profile.quantization_bits,
                    "effective_bits": profile.effective_bits,
                    "tier": profile.tier,
                    "mode": quantization_mode,
                },
            )
        )
        return {
            "quantization": quantization,
            "profile": profile.to_dict(),
            "adaptive_plan": adaptive_plan,
            "recommended_model": recommended_model_for_task(profile, task),
            "privacy_boundary": "Auto-quantization planning uses local hardware data only and does not download or upload models.",
        }

    def delete_model(self, model_id: str, *, delete_file: bool = False) -> dict[str, Any]:
        deleted_file = ""
        deleted_runtime_artifact = False
        preserved_external_file = False
        preserved_shared_file = False
        with ExitStack() as cleanup, self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM local_models WHERE id = ?", (model_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown model '{model_id}'.")
            model = self._model(row)
            count = connection.execute(
                "SELECT COUNT(*) FROM model_dependencies WHERE model_id = ?", (model_id,)
            ).fetchone()[0]
            if count:
                raise ValueError(f"Model is still required by {count} dependent resource(s).")
            if delete_file and model.get("local_path"):
                local_path = str(model["local_path"])
                if model.get("provider") == "ollama" or local_path.startswith("ollama://"):
                    self._delete_ollama_artifact(local_path.removeprefix("ollama://") or str(model.get("name", "")))
                    deleted_runtime_artifact = True
                else:
                    candidate = Path(local_path).resolve()
                    if not is_within(candidate, self.model_root, allow_equal=False):
                        preserved_external_file = candidate.exists()
                    elif candidate.is_file():
                        others = connection.execute(
                            "SELECT local_path FROM local_models WHERE id != ?", (model_id,)
                        ).fetchall()
                        for other in others:
                            try:
                                other_path = resolve_stored_path(self.store.data_dir, other["local_path"])
                                if other_path and Path(other_path).resolve() == candidate:
                                    preserved_shared_file = True
                                    break
                            except (StoredPathOutsideDataDir, OSError, RuntimeError, ValueError):
                                continue
                        if not preserved_shared_file:
                            cleanup.enter_context(self._stage_model_deletion(candidate, model_id))
                            deleted_file = str(candidate)
            connection.execute("DELETE FROM model_quantizations WHERE model_id = ?", (model_id,))
            connection.execute("DELETE FROM model_benchmarks WHERE model_id = ?", (model_id,))
            connection.execute("DELETE FROM model_tool_assignments WHERE model_id = ?", (model_id,))
            connection.execute("DELETE FROM local_models WHERE id = ?", (model_id,))
        self.store.add_audit_event(
            AuditEvent(
                actor="local_ai",
                action="model.delete",
                resource=f"model:{model_id}",
                project="default",
                metadata={"deleted_file": bool(deleted_file), "name": model.get("name", "")},
            )
        )
        return {
            "deleted": True,
            "model": model,
            "deleted_file": deleted_file,
            "deleted_runtime_artifact": deleted_runtime_artifact,
            "preserved_external_file": preserved_external_file,
            "preserved_shared_file": preserved_shared_file,
        }

    def _delete_ollama_artifact(self, model_name: str) -> None:
        name = ollama_pull_name(model_name)
        if not name:
            raise ValueError("The Ollama model name is missing.")
        provider = self.gateway.providers.get("ollama")
        if provider is None:
            raise ValueError("The configured local Ollama provider is unavailable.")
        base_url = provider.base_url.rstrip("/")
        if not local_http_available(f"{base_url}/api/tags"):
            raise ValueError("Ollama is not reachable, so its model files were not removed.")
        try:
            response = self.egress.fetch(
                f"{base_url}/api/delete", approved=True, allow_loopback=True,
                purpose=f"Ollama model delete: {name}", method="DELETE",
                body=json.dumps({"name": name}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, timeout_seconds=120,
                max_response_bytes=1024 * 1024, allowed_content_types={"application/json"},
            )
            if not 200 <= int(response.status) < 300:
                raise ValueError(f"Ollama returned HTTP {response.status}.")
            if response.body:
                payload = json.loads(response.body)
                if isinstance(payload, dict) and payload.get("error"):
                    raise ValueError(str(payload["error"])[:600])
        except Exception as exc:
            raise ValueError(f"Ollama could not remove the model: {exc}") from exc

    def detect_hardware(self) -> dict[str, Any]:
        profile = {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count() or 1,
            "ram_gb": detect_total_memory_gb(),
            "gpu": detect_gpu_hint(),
        }
        profile_id = stable_id("hardware", json.dumps(profile, sort_keys=True))
        with self.store.session() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO hardware_profiles (id, profile_json, created_at) VALUES (?, ?, ?)",
                (profile_id, json.dumps(profile, sort_keys=True), utc_now()),
            )
        return {"id": profile_id, **profile}

    def adapters(self) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute("SELECT * FROM acceleration_adapters ORDER BY id").fetchall()
        return [adapter_row(row) for row in rows]

    def benchmark(self, model_id: str, *, prompt: str = "Hello OpenAgent") -> dict[str, Any]:
        model = self.get_model(model_id)
        if model is None:
            raise ValueError(f"Unknown model '{model_id}'.")
        start = time.perf_counter()
        provider_id = str(model.get("provider") or "local")
        request_model = str(model.get("name") or "") or None
        result = self.gateway.complete(
            [{"role": "user", "content": prompt}],
            provider_id=provider_id if provider_id in self.gateway.providers else "local",
            model=request_model,
        )
        duration_ms = max((time.perf_counter() - start) * 1000, 0.001)
        prompt_tokens = len(prompt.split())
        output_tokens = len(result.content.split())
        tps = output_tokens / (duration_ms / 1000)
        hardware = self.detect_hardware()
        benchmark_id = stable_id("benchmark", model_id, utc_now(), uuid4().hex)
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO model_benchmarks (
                    id, model_id, prompt_tokens, output_tokens, duration_ms,
                    tokens_per_second, hardware_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    benchmark_id,
                    model_id,
                    prompt_tokens,
                    output_tokens,
                    duration_ms,
                    tps,
                    json.dumps(hardware, sort_keys=True),
                    created_at,
                ),
            )
        return {
            "id": benchmark_id,
            "model_id": model_id,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "duration_ms": round(duration_ms, 3),
            "tokens_per_second": round(tps, 3),
            "provider": result.provider,
            "model": result.model,
            "metadata": result.metadata,
            "hardware": hardware,
            "created_at": created_at,
        }

    def benchmark_history(self, *, model_id: str = "", limit: int = 50) -> list[dict[str, Any]]:
        """Return recorded local benchmark measurements without prompt or output text."""
        bounded_limit = max(1, min(int(limit), 200))
        clauses: list[str] = []
        parameters: list[Any] = []
        if model_id.strip():
            clauses.append("b.model_id = ?")
            parameters.append(model_id.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        parameters.append(bounded_limit)
        with self.store.session() as connection:
            rows = connection.execute(
                f"""
                SELECT b.id, b.model_id, m.name AS model_name, m.provider,
                       b.prompt_tokens, b.output_tokens, b.duration_ms,
                       b.tokens_per_second, b.hardware_json, b.created_at
                FROM model_benchmarks AS b
                LEFT JOIN local_models AS m ON m.id = b.model_id
                {where}
                ORDER BY b.created_at DESC, b.id DESC
                LIMIT ?
                """,
                parameters,
            ).fetchall()
        return [
            {
                "id": row["id"],
                "model_id": row["model_id"],
                "model": row["model_name"] or row["model_id"],
                "provider": row["provider"] or "Not reported",
                "prompt_tokens": int(row["prompt_tokens"]),
                "output_tokens": int(row["output_tokens"]),
                "duration_ms": float(row["duration_ms"]),
                "tokens_per_second": float(row["tokens_per_second"]),
                "hardware": json.loads(row["hardware_json"] or "{}"),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def plan_cluster(self, *, name: str, model_id: str, nodes: int = 1) -> dict[str, Any]:
        model = self.get_model(model_id)
        if model is None:
            raise ValueError(f"Unknown model '{model_id}'.")
        hardware = self.detect_hardware()
        plan = {
            "model_id": model_id,
            "nodes": max(1, nodes),
            "recommended_shards": max(1, min(nodes, hardware["cpu_count"])),
            "transport": "self-hosted-private-network",
            "notes": "Keep model files and prompts inside trusted infrastructure.",
        }
        cluster_id = stable_id("cluster", name, model_id, str(nodes))
        with self.store.session() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO inference_clusters (id, name, plan_json, created_at) VALUES (?, ?, ?, ?)",
                (cluster_id, name, json.dumps(plan, sort_keys=True), utc_now()),
            )
        return {"id": cluster_id, "name": name, "plan": plan}

    def marketplace(self) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute("SELECT * FROM model_marketplace ORDER BY name").fetchall()
        return [marketplace_row(row) for row in rows]

    def smooth_runtime_plan(
        self,
        *,
        task: str = "chat",
        target_ram_gb: float | None = None,
        quantization_mode: str = "auto",
    ) -> dict[str, Any]:
        hardware = self.detect_hardware()
        if target_ram_gb is not None:
            hardware = {**hardware, "ram_gb": target_ram_gb}
        if quantization_mode:
            hardware = {**hardware, "quantization_mode": quantization_mode}
        profile = smooth_runtime_profile(task=task, hardware=hardware)
        return {
            "task": task,
            "profile": profile.to_dict(),
            "hardware": hardware,
            "model_profiles": model_profiles(),
            "recommended_model": recommended_model_for_task(profile, task),
            "adaptive_quantization": adaptive_quantization_plan(
                task=task,
                target_ram_gb=float(hardware.get("ram_gb", profile.ram_gb)),
                quantization_mode=str(hardware.get("quantization_mode", "auto")),
            ),
            "engine_policy": {
                "chat": "Auto routes to Ollama, then llama.cpp, then deterministic local fallback; local servers receive bounded context/output limits.",
                "research": "Research uses compact iterations and staged evidence windows.",
                "voice": "Voice STT uses only the configured NVMe-admitted CPU whisper.cpp model; Vosk is limited to partial streams and released after the final stream closes.",
            },
        }

    def transition_model_lifecycle(
        self,
        model_id: str,
        new_state: str,
        *,
        reason: str = "",
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Move a model through the explicit lifecycle with a failure-reason taxonomy.

        Callers that want the discovered/downloading/ready/serving/degraded/failed
        vocabulary (and a diagnostics trail) opt in by calling this explicitly; the
        existing register_model/download_model status values are untouched.
        """
        if new_state not in MODEL_LIFECYCLE_STATES:
            raise ValueError(f"unknown lifecycle state '{new_state}'; expected one of {MODEL_LIFECYCLE_STATES}")
        with self.store.session() as connection:
            row = connection.execute("SELECT * FROM local_models WHERE id = ?", (model_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown model '{model_id}'.")
            current_state = row["status"]
            allowed = _MODEL_LIFECYCLE_TRANSITIONS.get(current_state)
            if allowed is not None and new_state not in allowed and new_state != current_state:
                raise ValueError(f"illegal transition from '{current_state}' to '{new_state}'")
            normalized_reason = reason.strip()
            if new_state == "failed" and normalized_reason not in MODEL_FAILURE_REASONS:
                normalized_reason = "unknown"
            now = utc_now()
            connection.execute(
                "UPDATE local_models SET status = ?, updated_at = ? WHERE id = ?",
                (new_state, now, model_id),
            )
            connection.execute(
                """
                INSERT INTO model_diagnostics (id, model_id, event_type, state, reason, detail_json, created_at)
                VALUES (?, ?, 'lifecycle_transition', ?, ?, ?, ?)
                """,
                (uuid4().hex, model_id, new_state, normalized_reason, json.dumps(detail or {}, sort_keys=True), now),
            )
        return {"model_id": model_id, "state": new_state, "reason": normalized_reason}

    def get_model_diagnostics(self, model_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            model = connection.execute("SELECT id FROM local_models WHERE id = ?", (model_id,)).fetchone()
            if model is None:
                raise KeyError(f"Unknown model '{model_id}'.")
            rows = connection.execute(
                "SELECT * FROM model_diagnostics WHERE model_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (model_id, max(1, min(limit, 200))),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "event_type": r["event_type"],
                "state": r["state"],
                "reason": r["reason"],
                "detail": json.loads(r["detail_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def hardware_fit_for_model(self, model_id: str) -> dict[str, Any]:
        """Combine detected hardware with a marketplace/registered model's RAM requirement."""
        hardware = self.detect_hardware()
        detected_gb = float(hardware.get("ram_gb", 0) or 0)
        with self.store.session() as connection:
            market_row = connection.execute(
                "SELECT metadata_json FROM model_marketplace WHERE id = ?", (model_id,)
            ).fetchone()
            local_row = connection.execute(
                "SELECT metadata_json FROM local_models WHERE id = ?", (model_id,)
            ).fetchone()
        if market_row is not None:
            metadata = json.loads(market_row["metadata_json"] or "{}")
        elif local_row is not None:
            metadata = json.loads(local_row["metadata_json"] or "{}")
        else:
            raise KeyError(f"Unknown model '{model_id}'.")
        required_gb = float(metadata.get("ram_gb", 0) or 0)
        if required_gb <= 0:
            fit = "unknown"
        elif detected_gb >= required_gb * 1.5:
            fit = "comfortable"
        elif detected_gb >= required_gb:
            fit = "marginal"
        else:
            fit = "insufficient"
        return {
            "model_id": model_id,
            "required_ram_gb": required_gb,
            "detected_ram_gb": detected_gb,
            "fit": fit,
        }

    def status(self) -> dict[str, Any]:
        return {
            "models": len(self.models()),
            "marketplace": len(self.marketplace()),
            "hardware": self.detect_hardware(),
            "adapters": self.adapters(),
            "smooth_runtime": self.smooth_runtime_plan(),
            "model_root": str(self.model_root),
        }


def detect_gpu_hint() -> dict[str, Any]:
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin" and "arm" in machine:
        return {"vendor": "apple", "available": True, "adapter": "metal"}
    return {"vendor": "unknown", "available": False, "adapter": "cpu"}


def recommended_model_for_task(profile: Any, task: str) -> str:
    if task == "agent":
        return profile.recommended_agent_model
    if task == "code":
        return profile.recommended_code_model
    if task == "research":
        return profile.recommended_research_model
    if task == "speed":
        return profile.recommended_speed_model
    if task == "extraction":
        return profile.recommended_extraction_model
    if task in {"high-research", "high_context_research"}:
        return profile.recommended_high_context_research_model
    if task == "voice":
        return profile.recommended_voice_engine
    return profile.recommended_chat_model
