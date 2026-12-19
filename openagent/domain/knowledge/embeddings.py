"""Local-first embedding providers for OpenAgent."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

from openagent.model_gateway import local_hash_embedding


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Return cosine similarity, treating incompatible or zero vectors as unrelated."""
    if not left or not right or len(left) != len(right):
        return 0.0
    try:
        if not all(math.isfinite(value) for value in left) or not all(
            math.isfinite(value) for value in right
        ):
            return 0.0
        left_scale = max(abs(value) for value in left)
        right_scale = max(abs(value) for value in right)
        if not left_scale or not right_scale:
            return 0.0
        scaled_left = [value / left_scale for value in left]
        scaled_right = [value / right_scale for value in right]
        dot = math.fsum(a * b for a, b in zip(scaled_left, scaled_right))
        magnitude = math.hypot(*scaled_left) * math.hypot(*scaled_right)
        return max(-1.0, min(1.0, dot / magnitude)) if magnitude else 0.0
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return 0.0


@dataclass(frozen=True)
class EmbeddingResult:
    provider: str
    model: str
    dimensions: int
    vector: list[float]
    privacy_boundary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "dimensions": self.dimensions,
            "vector": self.vector,
            "privacy_boundary": self.privacy_boundary,
        }


class LocalHashEmbeddingProvider:
    """Deterministic CPU-only embedding fallback for offline indexing."""

    provider_id = "local-hash"
    model = "openagent-local-hash-embedding"
    privacy_boundary = (
        "Embedding is computed in-process from local text using deterministic hashing. "
        "No model server or external network call is used."
    )

    def embed(self, text: str, *, dimensions: int = 128) -> EmbeddingResult:
        dimensions = max(8, min(int(dimensions), 1024))
        return EmbeddingResult(
            provider=self.provider_id,
            model=self.model,
            dimensions=dimensions,
            vector=local_hash_embedding(text, dimensions=dimensions),
            privacy_boundary=self.privacy_boundary,
        )


class FastEmbedProvider:
    """Reserved ONNX lane, disabled until its model weights can be proven mmap-backed."""

    provider_id = "fastembed"
    default_model = "BAAI/bge-small-en-v1.5"
    privacy_boundary = (
        "FastEmbed is disabled because its ONNX model loader does not expose a verified "
        "NVMe-backed mmap contract in this provider. Deterministic local hashing remains available."
    )

    def __init__(self) -> None:
        self.model_name = (
            os.getenv("OPENAGENT_FASTEMBED_MODEL", self.default_model).strip()
            or self.default_model
        )

    @staticmethod
    def available() -> bool:
        return False

    def _load(self) -> None:
        raise ValueError(
            "FastEmbed is disabled until its ONNX runtime can prove NVMe-backed mmap weight loading. "
            "Use the deterministic local-hash embedding provider."
        )

    def embed(self, text: str, *, dimensions: int = 128) -> EmbeddingResult:
        raise ValueError(
            "FastEmbed is disabled until its ONNX runtime can prove NVMe-backed mmap weight loading. "
            "Use the deterministic local-hash embedding provider."
        )


class EmbeddingRouter:
    """Select embedding providers while preserving explicit privacy boundaries."""

    def __init__(self) -> None:
        self.local_hash = LocalHashEmbeddingProvider()
        self.fastembed = FastEmbedProvider()

    def providers(self) -> list[dict[str, Any]]:
        fastembed_available = self.fastembed.available()
        return [
            {
                "id": self.local_hash.provider_id,
                "name": "Local deterministic hash embeddings",
                "available": True,
                "default": True,
                "quality": "fallback",
                "privacy_boundary": self.local_hash.privacy_boundary,
            },
            {
                "id": "fastembed",
                "name": "FastEmbed / ONNX",
                "available": fastembed_available,
                "default": False,
                "quality": "high",
                "model": self.fastembed.model_name,
                "reason": "Disabled: ONNX model weight residency is not proven file-backed; deterministic local hashing remains available.",
                "privacy_boundary": self.fastembed.privacy_boundary,
            },
            {
                "id": "ollama",
                "name": "Ollama embeddings",
                "available": False,
                "default": False,
                "quality": "medium",
                "reason": "Provider hook; requires a local Ollama embedding model.",
                "privacy_boundary": "Calls the configured local Ollama server only.",
            },
            {
                "id": "openai-compatible",
                "name": "OpenAI-compatible embeddings",
                "available": False,
                "default": False,
                "quality": "external",
                "reason": "External provider hook; requires explicit approval and configuration.",
                "privacy_boundary": "Crosses the local boundary only when explicitly configured and approved.",
            },
        ]

    def embed(
        self, text: str, *, provider: str = "local-hash", dimensions: int = 128
    ) -> EmbeddingResult:
        provider = (
            (provider or os.getenv("OPENAGENT_EMBEDDING_PROVIDER", "local-hash"))
            .strip()
            .lower()
        )
        if provider in {"", "local", "local-hash", "auto"}:
            return self.local_hash.embed(text, dimensions=dimensions)
        if provider in {"fastembed", "fastembed-local", "onnx"}:
            return self.fastembed.embed(text, dimensions=dimensions)
        raise ValueError(
            f"Embedding provider '{provider}' is not configured for local use."
        )
