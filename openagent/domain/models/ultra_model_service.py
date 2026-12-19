"""G22: Ultra Model service with real model downloads and session management."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from openagent.infrastructure.util.files import atomic_write_json, is_link
from openagent.domain.models.downloader import ModelDownloader
from openagent.domain.models.model_serve_manager import ModelServeManager
from openagent.domain.models.ultra_model_engine import locate_llama_server
from .session_access import session_not_found, serialized_session_operation

logger = logging.getLogger(__name__)


class UltraModelService:
    """Manage ultra model sessions with downloads, serving, and recovery."""

    def __init__(self, models_dir: str | None = None, *, serve_manager: ModelServeManager | None = None):
        self._lock = threading.RLock()
        self.downloader = ModelDownloader(models_dir or "models")
        self.serve_manager = serve_manager if serve_manager is not None else ModelServeManager(models_dir)
        self.sessions: dict[str, dict[str, Any]] = {}
        self.session_metadata: dict[str, dict[str, Any]] = {}
        # Keep the manifest beside the models; a bare relative name would
        # drop this file into whatever directory the server was started from.
        self.manifest_file = Path(models_dir or "models") / "ultra_model_manifest.json"
        self._manifest_error: str | None = None
        self._load_manifest()

    def _load_manifest(self) -> None:
        """Load persisted sessions."""
        try:
            if is_link(self.manifest_file):
                raise ValueError("manifest cannot be a link")
            if self.manifest_file.exists():
                with open(self.manifest_file, encoding="utf-8") as f:
                    data = json.load(f)
                    if not isinstance(data, dict):
                        raise ValueError("manifest must be an object")
                    sessions = data.get("sessions", {})
                    if not isinstance(sessions, dict) or not all(isinstance(v, dict) for v in sessions.values()):
                        raise ValueError("manifest sessions must be objects")
                    self.sessions = {
                        str(session_id): session
                        for session_id, session in sessions.items()
                        if isinstance(session, dict)
                    }
                    self.session_metadata = {
                        session_id: {
                            "project": str(session.get("project", "default")),
                            "owner": str(session.get("owner", "default")),
                        }
                        for session_id, session in self.sessions.items()
                    }
        except (OSError, ValueError, TypeError) as exc:
            self._manifest_error = f"Cannot load the session manifest: {exc}"
            logger.error("%s", self._manifest_error)

    def _save_manifest(self) -> None:
        """Save sessions to manifest."""
        if self._manifest_error:
            raise ValueError(self._manifest_error)
        if is_link(self.manifest_file):
            raise ValueError("manifest cannot be a link")
        self.manifest_file.parent.mkdir(parents=True, exist_ok=True)
        # Written beside the target and swapped in, so a crash never leaves a
        # truncated manifest that _load_manifest would silently discard.
        atomic_write_json(self.manifest_file, {"sessions": self.sessions}, indent=2)

    def get_available_models(self, project: str = "default", owner: str = "default") -> dict[str, Any]:
        """Get all available models and their cache status."""
        # Note: downloader is global, models are project-aware in storage
        return self.downloader.get_cached_models()

    def download_model(self, model_id: str, project: str = "default", owner: str = "default") -> dict[str, Any]:
        """Download a model (may take time for 2GB+ downloads)."""
        logger.info(f"Starting download of {model_id} (project={project}, owner={owner})")

        try:
            model_info = self.downloader.get_model_info(model_id)
            if not model_info:
                return {"error": f"Unknown model: {model_id}"}

            # Check if already cached
            if model_info["cached"]:
                return {
                    "status": "cached",
                    "model_id": model_id,
                    "path": model_info["path"],
                    "size_mb": model_info["size_mb"],
                }

            # Start download
            path = self.downloader.download_model(model_id)

            if path:
                return {
                    "status": "downloaded",
                    "model_id": model_id,
                    "path": str(path),
                    "size_mb": model_info["size_mb"],
                }
            else:
                return {"error": f"Failed to download {model_id}"}

        except Exception as e:
            logger.error(f"Download error: {e}")
            return {"error": str(e)}

    @serialized_session_operation
    def create_session(
        self, model_id: str, session_name: str | None = None,
        project: str = "default", owner: str = "default"
    ) -> dict[str, Any]:
        """Create a new ultra model session."""
        if self._manifest_error:
            return {"error": self._manifest_error}
        try:
            # Check model is available
            model_info = self.downloader.get_model_info(model_id)
            if not model_info:
                return {"error": f"Unknown model: {model_id}"}

            # Creating a session must not fetch anything. This used to call
            # download_model, so a single "create session" click started a
            # multi-gigabyte download with no size shown and no way to decline.
            # Downloading stays available, but only through the explicit
            # /api/ultra-models/models/{id}/download control.
            if not model_info["cached"]:
                return {
                    "error": f"Model {model_id} is not downloaded. Download it first.",
                    "model_id": model_id,
                    "requires_download": True,
                }

            # Get model path
            model_path = self.downloader.get_model_path(model_id)
            if not model_path:
                return {"error": f"Could not find model path for {model_id}"}

            # Create serve plan
            serve_plan = self.serve_manager.create_serve_plan(
                model_id=model_id, model_path=str(model_path),
                project=project, owner=owner
            )

            # Create session record
            session_id = serve_plan["session_id"]
            self.sessions[session_id] = {
                "session_id": session_id,
                "model_id": model_id,
                "name": session_name or f"UltraModel-{model_id}",
                # A session holds a serve plan, not a process. It used to say
                # "ready", which read as a model ready to answer.
                "status": "planned",
                "serve_plan": serve_plan,
                "created_at": serve_plan["created_at"],
                "project": project,
                "owner": owner,
            }
            self.session_metadata[session_id] = {"project": project, "owner": owner}

            self._save_manifest()

            return self.sessions[session_id]

        except Exception as e:
            logger.error(f"Failed to create session: {e}")
            return {"error": str(e)}

    @serialized_session_operation
    def launch_session(self, session_id: str, project: str = "default", owner: str = "default") -> dict[str, Any]:
        """Launch a session (start serving the model)."""
        missing = session_not_found(self.sessions, self.session_metadata, session_id, project, owner)
        if missing is not None:
            return missing

        try:
            verified = self.downloader.verify_cached_model(str(self.sessions[session_id]["model_id"]))
            planned = self.serve_manager.get_session(session_id, project, owner)
            if not planned or Path(str(planned["model_path"])).resolve() != verified.resolve():
                raise ValueError("The serving plan does not match the verified model.")
            # Start the serve process
            serve_result = self.serve_manager.start_serve(session_id, project, owner)

            if "error" in serve_result:
                self.sessions[session_id]["status"] = "failed"
            else:
                self.sessions[session_id]["status"] = serve_result.get("status", "running")
                self.sessions[session_id]["serve_session"] = serve_result

            self._save_manifest()
            return self.sessions[session_id]

        except Exception as e:
            logger.error(f"Failed to launch session: {e}")
            self.sessions[session_id]["status"] = "failed"
            self._save_manifest()
            return {"error": str(e)}

    @serialized_session_operation
    def stop_session(self, session_id: str, project: str = "default", owner: str = "default") -> dict[str, Any]:
        """Stop a running session."""
        missing = session_not_found(self.sessions, self.session_metadata, session_id, project, owner)
        if missing is not None:
            return missing

        try:
            # Stop the serve process
            serve_result = self.serve_manager.stop_serve(session_id, project, owner)
            if "error" in serve_result:
                return serve_result

            self.sessions[session_id]["status"] = serve_result.get("status", "stopped")
            self.sessions[session_id]["serve_session"] = serve_result

            self._save_manifest()
            return self.sessions[session_id]

        except Exception as e:
            logger.error(f"Failed to stop session: {e}")
            return {"error": str(e)}

    @serialized_session_operation
    def reload_session(self, session_id: str, project: str = "default", owner: str = "default") -> dict[str, Any]:
        """Reload a session (stop and restart)."""
        stop_result = self.stop_session(session_id, project, owner)
        if "error" in stop_result:
            return stop_result

        return self.launch_session(session_id, project, owner)

    @serialized_session_operation
    def get_session(self, session_id: str, project: str = "default", owner: str = "default") -> dict[str, Any] | None:
        """Get session details."""
        if session_id not in self.sessions:
            return None
        meta = self.session_metadata.get(session_id, {})
        if meta.get("project") != project or meta.get("owner") != owner:
            return None
        # Refresh serve status
        serve_status = self.serve_manager.get_session(session_id, project, owner)
        if serve_status:
            self.sessions[session_id]["serve_session"] = serve_status
            self.sessions[session_id]["status"] = serve_status["status"]
        return self.sessions[session_id]

    @serialized_session_operation
    def list_sessions(self, project: str = "default", owner: str = "default") -> list[dict[str, Any]]:
        """List all sessions."""
        result = []
        for session_id, session in self.sessions.items():
            meta = self.session_metadata.get(session_id, {})
            if meta.get("project") != project or meta.get("owner") != owner:
                continue
            # Refresh serve status
            serve_status = self.serve_manager.get_session(session_id, project, owner)
            if serve_status:
                session["serve_session"] = serve_status
                session["status"] = serve_status["status"]
            result.append(session)
        return result

    def get_readiness_status(self, project: str = "default", owner: str = "default") -> dict[str, Any]:
        """Check infrastructure readiness."""
        models = self.get_available_models(project=project, owner=owner)
        sessions = self.list_sessions(project=project, owner=owner)

        # Whether a model can be served is decided by the installed runtime.
        # This report used to answer with downloader_ready and
        # serve_manager_ready alone, which are true on any host and read as
        # "ready" even where nothing can serve a model.
        executable = locate_llama_server() or None
        cached = sum(1 for m in models.values() if m.get("cached"))
        if self._manifest_error:
            message = self._manifest_error
        elif executable is None:
            message = "llama-server is not installed, so no model can be served on this host"
        elif cached == 0:
            message = f"llama-server found at {executable}, but no model is downloaded yet"
        else:
            message = f"llama-server found at {executable}"

        return {
            "status": "ready" if executable and cached and not self._manifest_error else "blocked",
            "message": message,
            "llama_server_available": executable is not None,
            "llama_server_path": executable,
            "models_available": len(models),
            "models_cached": cached,
            "sessions_total": len(sessions),
            "sessions_running": sum(1 for s in sessions if s.get("status") == "running"),
            "downloader_ready": True,
            "serve_manager_ready": True,
            "models": models,
            "sample_command": "llama-server -m model.gguf -ngl 0 --mmap --host 127.0.0.1 --port 8000",
        }

    def calibrate_for_hardware(self, model_id: str, project: str = "default", owner: str = "default") -> dict[str, Any]:
        """Suggest hardware settings for a model."""
        model_info = self.downloader.get_model_info(model_id)
        if not model_info:
            return {"error": f"Unknown model: {model_id}"}

        size_mb = model_info["size_mb"]

        # Hardware recommendations based on model size
        if size_mb < 1000:
            return {
                "model_id": model_id,
                "model_size_mb": size_mb,
                "recommended_ram_gb": 4,
                "recommended_vram_gb": 0,
                "context_size": 2048,
                "gpu_layers": 0,
                "mmap": True,
                "batch_size": 8,
            }
        elif size_mb < 5000:
            return {
                "model_id": model_id,
                "model_size_mb": size_mb,
                "recommended_ram_gb": 8,
                "recommended_vram_gb": 0,
                "context_size": 4096,
                "gpu_layers": 0,
                "mmap": True,
                "batch_size": 16,
            }
        else:
            return {
                "model_id": model_id,
                "model_size_mb": size_mb,
                "recommended_ram_gb": 16,
                "recommended_vram_gb": 0,
                "context_size": 8192,
                "gpu_layers": 0,
                "mmap": True,
                "batch_size": 32,
            }
