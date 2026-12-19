"""Local vector embeddings using NVMe-backed model weights."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any

from ...model_gateway import local_hash_embedding
from openagent.domain.knowledge.embeddings import cosine_similarity
from openagent.infrastructure.util.files import is_within, sha256_file

logger = logging.getLogger(__name__)


class VectorEmbeddingsService:
    """Generate local embeddings without eagerly materializing model weights."""

    def __init__(
        self, model_name: str = "all-MiniLM-L6-v2", data_dir: str | Path | None = None
    ):
        self.model_name = model_name
        self.model_path = ""
        self.model_identity = ""
        self._inference_lock = threading.RLock()
        self.storage_mode = "unavailable"
        self.storage_error = ""
        # Nothing is written here, so nothing is created at construction time
        # (and never relative to the current working directory).
        self.cache_dir = Path(data_dir) / "embeddings_cache" if data_dir else None
        self.spaces_used: set[str] = set()
        self.model = None
        self.embedding_dim = 384
        self._load_model()

    def _load_model(self) -> None:
        """Require an exact local SafeTensors model and Accelerate disk hooks."""
        try:
            configured = os.environ.get("OPENAGENT_EMBEDDINGS_MODEL_DIR", "").strip()
            candidate = Path(configured or self.model_name).expanduser()
            if not candidate.is_dir() or candidate.is_symlink():
                raise RuntimeError(
                    "A local embedding checkpoint directory is required. Remote model IDs and downloads are disabled; "
                    "set OPENAGENT_EMBEDDINGS_MODEL_DIR to an NVMe-backed SentenceTransformer checkpoint."
                )
            root = candidate.resolve(strict=True)
            from ...adaptive_engine.residency.nvme_storage import require_nvme_path

            require_nvme_path(root)
            storage_root = (
                root.parent.parent.resolve(strict=True)
                if root.parent.name == "snapshots"
                and root.parent.parent.name.startswith("models--")
                else root
            )
            for entry in root.rglob("*"):
                if not entry.is_symlink():
                    continue
                target = entry.resolve(strict=True)
                if (
                    entry.suffix != ".safetensors"
                    or not target.is_file()
                    or not is_within(target, storage_root, allow_equal=False)
                ):
                    raise RuntimeError(
                        "Only SafeTensors links inside the admitted Hugging Face model store are allowed."
                    )
            weights = tuple(sorted(root.rglob("*.safetensors")))
            if not weights:
                raise RuntimeError(
                    "The local embedding checkpoint must contain SafeTensors weights."
                )
            for path in weights:
                resolved_weight = path.resolve(strict=True)
                if not resolved_weight.is_file() or (
                    path.is_symlink()
                    and not is_within(resolved_weight, storage_root, allow_equal=False)
                ):
                    raise RuntimeError(
                        "Embedding SafeTensors files must be regular files in the admitted local model store."
                    )
                require_nvme_path(resolved_weight)
            if any(root.rglob("*.bin")):
                raise RuntimeError(
                    "PyTorch .bin weights are not admitted for file-backed embedding inference."
                )

            identity_hash = hashlib.sha256()
            # Tokenizer and configuration files also define the embedding space.
            # Hash file contents so equal names, sizes or timestamps cannot
            # accidentally reuse another checkpoint's offload directory.
            for path in sorted(entry for entry in root.rglob("*") if entry.is_file()):
                identity_hash.update(path.relative_to(root).as_posix().encode("utf-8"))
                identity_hash.update(b"\0")
                identity_hash.update(bytes.fromhex(sha256_file(path)))
            identity = identity_hash.hexdigest()
            if importlib.util.find_spec("accelerate") is None:
                raise RuntimeError(
                    "Accelerate disk offload is required for embedding inference."
                )

            offload_base = (
                root.parent.parent
                if root.parent.name == "snapshots"
                and root.parent.parent.name.startswith("models--")
                else root.parent
            )
            offload_root = offload_base / ".openagent-offload"
            if offload_root.is_symlink():
                raise RuntimeError(
                    "Embedding offload storage cannot be a symbolic link."
                )
            offload_root.mkdir(parents=True, exist_ok=True)
            offload_root = offload_root.resolve(strict=True)
            require_nvme_path(offload_root)
            offload = offload_root / ("embeddings-" + identity[:32])
            if offload.is_symlink():
                raise RuntimeError(
                    "Embedding offload directory cannot be a symbolic link."
                )
            offload.mkdir(exist_ok=True)
            offload = offload.resolve(strict=True)
            if offload.parent != offload_root:
                raise RuntimeError(
                    "Embedding offload directory escaped its NVMe storage root."
                )

            marker = offload / ".openagent-embedding-offload.json"
            complete = offload / ".openagent-embedding-offload.complete"
            marker_data = json.dumps(
                {"format": "sentence-transformer-disk-v1", "identity": identity},
                sort_keys=True,
                separators=(",", ":"),
            )
            if marker.exists():
                if (
                    marker.is_symlink()
                    or not marker.is_file()
                    or marker.read_text(encoding="utf-8") != marker_data
                ):
                    raise RuntimeError(
                        "Embedding offload directory belongs to a different model identity."
                    )
                if complete.is_symlink() or (
                    complete.exists() and not complete.is_file()
                ):
                    raise RuntimeError(
                        "Embedding offload completion marker is invalid."
                    )
                if (
                    complete.exists()
                    and complete.read_text(encoding="ascii") != identity
                ):
                    raise RuntimeError("Embedding offload completion identity differs.")
                if not complete.exists():
                    for path in offload.iterdir():
                        if path in {marker, complete}:
                            continue
                        if path.is_symlink() or not path.is_file():
                            raise RuntimeError(
                                "Incomplete embedding offload contains an unsafe entry."
                            )
                        path.unlink()
                elif any(
                    path.is_symlink() or not path.is_file()
                    for path in offload.iterdir()
                ):
                    raise RuntimeError(
                        "Embedding offload directory contains an unsafe entry."
                    )
            else:
                if any(offload.iterdir()):
                    raise RuntimeError(
                        "Embedding offload directory contains unowned files."
                    )
                marker.write_text(marker_data, encoding="utf-8")

            from sentence_transformers import SentenceTransformer

            logger.info("Loading local embedding model with disk offload: %s", root)
            model = SentenceTransformer(
                str(root),
                device="cpu",
                local_files_only=True,
                model_kwargs={
                    "device_map": {"": "disk"},
                    "offload_folder": str(offload),
                    "offload_state_dict": True,
                    "low_cpu_mem_usage": True,
                    "local_files_only": True,
                },
            )
            parameters = tuple(model.parameters())
            if not parameters or any(
                parameter.device.type != "meta" for parameter in parameters
            ):
                raise RuntimeError(
                    "SentenceTransformer did not disk-offload every model parameter."
                )
            model.eval()
            temporary_marker = offload / ".openagent-embedding-offload.complete.tmp"
            if temporary_marker.exists() or temporary_marker.is_symlink():
                raise RuntimeError(
                    "Embedding offload completion publication is already in progress."
                )
            temporary_marker.write_text(identity, encoding="ascii")
            os.replace(temporary_marker, complete)
            self.model = model
            self.model_identity = identity
            self.embedding_dim = model.get_sentence_embedding_dimension()
            self.model_path = str(root)
            self.storage_mode = "accelerate-disk-offload"
            logger.info(
                "Local disk-offloaded embedding model is ready (dimension %s).",
                self.embedding_dim,
            )
        except Exception as exc:
            self.model = None
            self.embedding_dim = 384
            self.storage_mode = "unavailable"
            self.storage_error = str(exc)[:1000]
            logger.error(
                "Embedding inference disabled by the NVMe-only policy: %s", exc
            )

    @property
    def embedding_space(self) -> str:
        """Identify the vector space new embeddings currently come from."""
        if self.model is not None:
            return f"model:{self.model_identity}:{self.embedding_dim}"
        return f"hash-fallback:{self.embedding_dim}"

    def embed_text(self, text: str) -> list[float]:
        """Convert text to a vector.

        When the local model is unavailable (or fails) a deterministic hash
        vector is returned instead; use ``embed_text_with_space`` to learn which
        space a vector belongs to so the two are never mixed in one collection.
        """
        return self.embed_text_with_space(text)["embedding"]

    def embed_text_with_space(self, text: str) -> dict[str, Any]:
        """Embed text and report the embedding space the vector came from."""
        # Accelerate's disk hooks change parameter placement during forward.
        with self._inference_lock:
            return self._embed_text_with_space(text)

    def _embed_text_with_space(self, text: str) -> dict[str, Any]:
        if not text or not text.strip():
            return self._tagged([0.0] * self.embedding_dim, fallback=self.model is None)
        if self.model is None:
            return self._tagged(
                local_hash_embedding(text.strip()[:512], dimensions=self.embedding_dim),
                fallback=True,
            )
        text = text.strip()[:512]
        space = self.embedding_space
        try:
            if any(
                parameter.device.type != "meta" for parameter in self.model.parameters()
            ):
                raise RuntimeError(
                    "Embedding model parameters left the disk-offload tier before inference."
                )
            embedding = self.model.encode(text, convert_to_tensor=False)
            if any(
                parameter.device.type != "meta" for parameter in self.model.parameters()
            ):
                raise RuntimeError(
                    "Embedding model parameters remained in CPU memory after inference."
                )
            return self._tagged(embedding.tolist(), fallback=False, space=space)
        except Exception as exc:
            logger.error("Embedding inference failed: %s", exc)
            self.storage_error = f"NVMe-backed embedding inference failed: {exc}"[:1000]
            self.model = None
            self.storage_mode = "unavailable"
            result = self._tagged(
                local_hash_embedding(text, dimensions=self.embedding_dim), fallback=True
            )
            result["fallback_from"] = space
            return result

    def _tagged(
        self, embedding: list[float], *, fallback: bool, space: str | None = None
    ) -> dict[str, Any]:
        space = space or self.embedding_space
        self.spaces_used.add(space)
        return {"embedding": embedding, "embedding_space": space, "fallback": fallback}

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch, one text at a time via embed_text.

        Not strict: when real inference fails, embed_text falls back to local
        hash vectors tagged fallback and the batch still returns a vector for
        every text; it does not raise."""
        return [self.embed_text(text) for text in texts]

    def similarity(self, embedding1: list[float], embedding2: list[float]) -> float:
        return cosine_similarity(embedding1, embedding2)

    def get_cache_stats(self) -> dict[str, Any]:
        """Return embedding cache and model storage status."""
        cache_files = (
            list(self.cache_dir.glob("*.json"))
            if self.cache_dir is not None and self.cache_dir.is_dir()
            else []
        )
        total_size = sum(f.stat().st_size for f in cache_files)
        return {
            "cached_items": len(cache_files),
            "cache_size_bytes": total_size,
            "cache_dir": str(self.cache_dir) if self.cache_dir is not None else "",
            "embedding_space": self.embedding_space,
            "spaces_used": sorted(self.spaces_used),
            "mixed_embedding_spaces": len(self.spaces_used) > 1,
            "model": self.model_name,
            "model_path": self.model_path,
            "storage_mode": self.storage_mode,
            "storage_error": self.storage_error,
            "embedding_dimension": self.embedding_dim,
        }
