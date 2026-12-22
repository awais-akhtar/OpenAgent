"""Model downloader and cache manager for production ML models."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from openagent.infrastructure.util.files import atomic_write_json, is_link, sha256_file
from openagent.infrastructure.persistence.models import utc_timestamp
from openagent.infrastructure.util.limits import MIB
from openagent.domain.security.egress import EgressClient

logger = logging.getLogger(__name__)


class ModelDownloader:
    """Download and cache ML models with versioning support."""

    # Production models: ~2GB quantized formats
    AVAILABLE_MODELS = {
        "tinyllama-q4": {
            "name": "TinyLlama-1.1B-Chat (Q4)",
            "url": "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
            "size_mb": 680,
            "format": "gguf",
            "quantization": "Q4_K_M",
            "checksummed": True,
            "sha256": "9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0",
        },
        "mistral-7b-q4": {
            "name": "Mistral-7B-Instruct (Q4)",
            "url": "https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.1-GGUF/resolve/main/mistral-7b-instruct-v0.1.Q4_K_M.gguf",
            "size_mb": 4500,
            "format": "gguf",
            "quantization": "Q4_K_M",
            "checksummed": True,
            "sha256": "14466f9d658bf4a79f96c3f3f22759707c291cac4e62fea625e80c7d32169991",
        },
        "neural-chat-q4": {
            "name": "Neural-Chat-7B (Q4)",
            "url": "https://huggingface.co/TheBloke/neural-chat-7B-v3-1-GGUF/resolve/main/neural-chat-7b-v3-1.Q4_K_M.gguf",
            "size_mb": 4200,
            "format": "gguf",
            "quantization": "Q4_K_M",
            "checksummed": True,
            "sha256": "727258f67a19cf83129f81cb12f42ed82b14caa7aab873b17477b619e67b8ccd",
        },
    }

    def __init__(self, cache_dir: str | None = None):
        self.cache_dir = Path(cache_dir or "models").expanduser()
        if self.cache_dir.is_symlink():
            raise ValueError("model cache directory cannot be a symbolic link")
        self.manifest_path = self.cache_dir / "manifest.json"
        self.manifest = self._load_manifest()

    def _load_manifest(self) -> dict[str, Any]:
        """Load or create manifest of cached models."""
        if is_link(self.manifest_path):
            raise ValueError("Model manifest cannot be a link.")
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, encoding="utf-8") as f:
                    document = json.load(f)
                    return document if isinstance(document, dict) else {}
            except (json.JSONDecodeError, IOError):
                return {}
        return {}

    def _save_manifest(self) -> None:
        """Save manifest to disk."""
        atomic_write_json(self.manifest_path, self.manifest, indent=2)

    def get_model_path(self, model_id: str) -> Path | None:
        """Get path to cached model, or None if not cached."""
        if model_id not in self.AVAILABLE_MODELS:
            return None

        model_path = self.cache_dir / f"{model_id}.gguf"

        if is_link(model_path):
            return None
        if model_path.is_file():
            try:
                from ...adaptive_engine.residency.nvme_storage import require_nvme_path
                require_nvme_path(model_path)
                return model_path
            except (OSError, RuntimeError, ValueError):
                return None

        return None

    def verify_cached_model(self, model_id: str) -> Path:
        """Verify the publisher-pinned bytes before launching a cached model."""
        path = self.get_model_path(model_id)
        if path is None:
            raise ValueError("The model is not available on admitted local storage.")
        with path.open("rb") as source:
            if source.read(4) != b"GGUF":
                raise ValueError("The cached model is not a GGUF file.")
        expected = self.AVAILABLE_MODELS[model_id].get("sha256")
        if not expected or sha256_file(path) != expected:
            raise ValueError("The cached model does not match its publisher checksum.")
        return path

    def download_model(self, model_id: str, on_progress=None) -> Path | None:
        """Download model from HuggingFace and cache it."""
        if model_id not in self.AVAILABLE_MODELS:
            logger.error(f"Unknown model: {model_id}")
            return None

        model_info = self.AVAILABLE_MODELS[model_id]
        model_path = self.cache_dir / f"{model_id}.gguf"
        from ...adaptive_engine.residency.nvme_storage import require_nvme_path
        ancestor = self.cache_dir
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        require_nvme_path(ancestor.resolve(strict=True))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        require_nvme_path(self.cache_dir.resolve(strict=True))

        # Check if already cached
        existing = self.get_model_path(model_id)
        if existing is not None:
            logger.info(f"Model {model_id} already cached at {model_path}")
            return existing
        if model_path.exists():
            logger.error("Existing model is not admitted from NVMe: %s", model_path)
            return None

        logger.info(f"Downloading {model_info['name']} from {model_info['url']}")

        temp_path = self.cache_dir / f".{model_id}.{uuid4().hex}.tmp"
        try:
            expected_size = int(model_info["size_mb"]) * MIB
            result = EgressClient().download(
                model_info["url"], temp_path, approved=True, purpose=f"model download: {model_id}",
                timeout_seconds=300, max_total_bytes=expected_size * 2, resume=False,
                on_progress=on_progress,
            )
            downloaded = int(result["bytes"])
            if downloaded < expected_size // 2:
                raise ValueError(f"model download is far below its declared size ({downloaded} bytes)")
            digest = sha256_file(temp_path)
            pinned = model_info.get("sha256")
            if pinned and digest != pinned:
                raise ValueError("model download does not match the publisher's SHA-256")

            # Verify and move to final location
            if temp_path.exists():
                require_nvme_path(temp_path)
                # The exclusive link cannot replace a model installed by a
                # concurrent downloader after our initial cache check.
                try:
                    os.link(temp_path, model_path)
                except FileExistsError:
                    temp_path.unlink()
                    return self.get_model_path(model_id)
                temp_path.unlink()
                logger.info(f"Model cached at {model_path}")

                # Update manifest
                self.manifest[model_id] = {
                    "path": str(model_path),
                    "size_mb": model_info["size_mb"],
                    "format": model_info["format"],
                    "quantization": model_info["quantization"],
                    "sha256": digest,
                    "downloaded_at": utc_timestamp(),
                }
                self._save_manifest()

                return model_path

        except Exception as e:
            logger.error(f"Failed to download {model_id}: {e}")
            if temp_path.exists():
                temp_path.unlink()
            return None

    def get_cached_models(self) -> dict[str, Any]:
        """List all cached models."""
        cached = {}
        for model_id, info in self.AVAILABLE_MODELS.items():
            path = self.get_model_path(model_id)
            cached[model_id] = {
                **info,
                "cached": path is not None,
                "path": str(path) if path else None,
            }
        return cached

    def get_model_info(self, model_id: str) -> dict[str, Any] | None:
        """Get info about a model."""
        if model_id not in self.AVAILABLE_MODELS:
            return None

        info = self.AVAILABLE_MODELS[model_id].copy()
        path = self.get_model_path(model_id)
        info["cached"] = path is not None
        info["path"] = str(path) if path else None

        return info

    def delete_model(self, model_id: str) -> bool:
        """Delete cached model."""
        path = self.get_model_path(model_id)
        if path and path.exists():
            path.unlink()
            if model_id in self.manifest:
                del self.manifest[model_id]
            self._save_manifest()
            return True
        return False
