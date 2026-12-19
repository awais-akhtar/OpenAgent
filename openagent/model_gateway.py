"""Model provider gateway.

The gateway defaults to deterministic local behavior so OpenAgent can run
offline. Network providers are called only when a user explicitly selects them
or an auto-routing policy allows local network providers.
"""

from __future__ import annotations

import base64
import codecs
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import ipaddress
from itertools import islice
import json
import math
import numbers
import os
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time
from typing import Any, Callable, Iterator, Protocol
from urllib.parse import urlencode, urlsplit

from .providers.local_fallback import local_assistant_response, local_hash_embedding
from .providers.metadata import _public_base_url
from .infrastructure.util.numbers import env_int_clamped, validate_u64_seed
from .infrastructure.runtime.core_runtime import (
    CPU_MODEL_STACK,
    model_request_options,
    smooth_runtime_profile,
)
from .infrastructure.admission.cpu_model_admission import (
    CPUModelAdmissionError,
    admit_cpu_openvino_bundle,
)
from .domain.security.egress import EgressClient
from .adaptive_engine.failure_reporting import failure_detail, failure_summary
from .adaptive_engine.execution_service import ExecutionCancelled
from .adaptive_engine.serving.admission_scheduler import (
    AdmissionRejected,
    AdmissionScheduler,
    AdmissionTimedOut,
)
from openagent.infrastructure.util.hashing import sha256_hex, sha256_json
from openagent.infrastructure.util.text import scrub_payload_paths
from openagent.infrastructure.util.files import is_within
from openagent.infrastructure.util.limits import (
    MIB,
    MODEL_CLOSE_WAIT_SECONDS,
    MODEL_OUTPUT_TOKENS_MAX,
    MODEL_RESPONSE_MAX_BYTES,
)
from .infrastructure.runtime.inference_accelerator import (
    AdaptiveCPUInferenceEngine,
    active_runtime_options,
    estimate_messages_tokens,
    infer_task,
)


def _closing_provider_stream(
    chunks: Iterator["StreamChunk"],
) -> Iterator["StreamChunk"]:
    """Forward provider chunks and deterministically release the upstream iterator.

    A caller closing the gateway stream (for example after an HTTP disconnect)
    must not leave a provider response/socket owned only by a suspended iterator.
    Cleanup failures are surfaced on normal completion, but never replace the
    provider/consumer exception that caused unwinding.
    """
    source = iter(chunks)
    primary: BaseException | None = None
    try:
        for chunk in source:
            yield chunk
    except BaseException as exc:
        primary = exc
        raise
    finally:
        _release_stream(source, primary, "provider stream")


def _release_stream(
    resource: object, primary: BaseException | None, label: str
) -> None:
    """Close a stream/iterator owned by a provider generator (the one cleanup path).

    A close failure is raised when nothing else is unwinding; otherwise it is
    attached to the in-flight exception as a note and never replaces it.
    """
    close = getattr(resource, "close", None)
    if not callable(close):
        return
    try:
        close()
    except BaseException as cleanup:
        if primary is None:
            raise
        try:
            primary.add_note(f"{label} cleanup failed: " + failure_summary(cleanup))
        except BaseException:
            pass


def _message_text(item: object) -> str:
    """Return a streamed/vision record's ``message.content`` as text; never trust its shape."""
    message = item.get("message") if isinstance(item, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    return content if isinstance(content, str) else ""


class _LocalInferenceAdmission:
    """Bound waiting CPU requests and retain FIFO ownership through streams."""

    def __init__(self, *, max_waiting: int = 32) -> None:
        self._scheduler = AdmissionScheduler(
            max_active=1, max_bytes=1, max_waiting=max_waiting
        )

    @contextmanager
    def acquire(self, cancelled=None):
        try:
            lease = self._scheduler.acquire(1, cancelled=cancelled, timeout=1800.0)
        except AdmissionRejected as exc:
            raise ProviderAdmissionError(
                "The local CPU inference queue is full."
            ) from exc
        except AdmissionTimedOut as exc:
            raise ProviderAdmissionError(
                "The local CPU inference queue wait expired."
            ) from exc
        except RuntimeError as exc:
            raise ProviderAdmissionError(
                "The local CPU inference queue is closed."
            ) from exc
        try:
            yield lease
        finally:
            self._scheduler.release(lease)

    def close(self) -> None:
        self._scheduler.close()

    def status(self) -> dict[str, Any]:
        return self._scheduler.status()


def _generation_cancel(owner: Any, cancelled=None):
    """Cancellation check for one generation: the caller's, or the owner being closed."""
    epoch = owner._close_epoch

    def check() -> bool:
        return owner._close_epoch != epoch or bool(
            cancelled is not None and cancelled()
        )

    return check


def _close_after_generation(owner: Any, close_runtime) -> None:
    """Signal the running generation to stop, wait a bounded time for its lease, then close.

    Shutdown never hangs: when the generation does not end in time the runtime is
    closed anyway and the reason is kept in ``owner.close_notes``.
    """
    owner._close_epoch += 1
    leased = owner._generation_lock.acquire(timeout=MODEL_CLOSE_WAIT_SECONDS)
    try:
        if not leased:
            owner.close_notes.append(
                f"{owner.id}: generation did not stop within {MODEL_CLOSE_WAIT_SECONDS:g}s; closed anyway"
            )
        with owner._lock:
            close_runtime()
    finally:
        if leased:
            owner._generation_lock.release()


def _validate_stream_chunk(
    chunk: object, *, provider_id: str, terminal_seen: bool
) -> bool:
    """Validate provider event shape and enforce terminal-is-final ordering."""
    if terminal_seen:
        raise ProviderUnavailableError(
            f"Provider '{provider_id}' emitted an event after its terminal stream event"
        )
    if (
        not isinstance(chunk, StreamChunk)
        or type(chunk.provider) is not str
        or chunk.provider != provider_id
        or type(chunk.model) is not str
        or not chunk.model
        or type(chunk.content) is not str
        or type(chunk.done) is not bool
        or type(chunk.metadata) is not dict
    ):
        raise ProviderUnavailableError(
            f"Provider '{provider_id}' emitted an invalid stream event"
        )
    return chunk.done


@dataclass(frozen=True)
class ModelResult:
    provider: str
    model: str
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class StreamChunk:
    provider: str
    model: str
    content: str
    done: bool
    metadata: dict[str, Any]


@dataclass(frozen=True)
class EmbeddingResult:
    provider: str
    model: str
    embeddings: list[list[float]]
    dimensions: int
    metadata: dict[str, Any]


def _validate_embedding_result(
    result: Any, *, expected_vectors: int, expected_provider: str
) -> EmbeddingResult:
    """Reject malformed provider vectors before returning or caching them."""
    if (
        not isinstance(result, EmbeddingResult)
        or type(result.provider) is not str
        or result.provider != expected_provider
        or type(result.model) is not str
        or not result.model
        or type(result.dimensions) is not int
        or result.dimensions <= 0
        or type(result.embeddings) is not list
        or len(result.embeddings) != expected_vectors
        or type(result.metadata) is not dict
    ):
        raise ProviderUnavailableError(
            "Embedding provider returned an invalid result envelope."
        )
    vectors: list[list[float]] = []
    for vector in result.embeddings:
        if type(vector) not in (list, tuple) or len(vector) != result.dimensions:
            raise ProviderUnavailableError(
                "Embedding provider returned inconsistent vector dimensions."
            )
        values: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ProviderUnavailableError(
                    "Embedding provider returned a nonnumeric vector value."
                )
            try:
                number = float(value)
            except (OverflowError, ValueError) as exc:
                raise ProviderUnavailableError(
                    "Embedding provider returned an invalid vector value."
                ) from exc
            if not math.isfinite(number):
                raise ProviderUnavailableError(
                    "Embedding provider returned a nonfinite vector value."
                )
            values.append(number)
        vectors.append(values)
    return EmbeddingResult(
        result.provider, result.model, vectors, result.dimensions, dict(result.metadata)
    )


class ModelProvider(Protocol):
    id: str
    label: str
    local: bool
    network: bool
    default_model: str
    privacy_warning: str

    def available(self) -> bool: ...

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
    ) -> ModelResult: ...

    def complete_vision(
        self,
        messages: list[dict[str, str]],
        image: bytes,
        *,
        media_type: str,
        model: str | None = None,
        max_output_tokens: int | None = None,
        cancelled=None,
    ) -> ModelResult: ...

    def stream_complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
    ) -> Iterator[StreamChunk]: ...

    def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> EmbeddingResult: ...


class ProviderConfigurationError(RuntimeError):
    """Raised when a selected provider is missing required configuration."""


class ProviderUnavailableError(RuntimeError):
    """Raised when a selected provider cannot complete a request."""


class ProviderAdmissionError(ProviderUnavailableError):
    """A bounded local inference queue declined work before dispatch."""


_external_approval: ContextVar[bool] = ContextVar(
    "model_external_approval", default=False
)
_model_timeout_override: ContextVar[float | None] = ContextVar(
    "model_timeout_override", default=None
)


@contextmanager
def _approve_model_egress(approved: bool) -> Iterator[None]:
    token = _external_approval.set(approved)
    try:
        yield
    finally:
        _external_approval.reset(token)


@contextmanager
def model_timeout_override(seconds: float) -> Iterator[None]:
    """Set a request-local model timeout without changing process-wide settings."""
    try:
        value = float(seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("model timeout override must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError("model timeout override must be finite")
    token = _model_timeout_override.set(max(5.0, min(900.0, value)))
    try:
        yield
    finally:
        _model_timeout_override.reset(token)


class _EgressScopedStream:
    """Approve external egress only while the provider iterator is running.

    The approval ContextVar is set around each ``next()``/``close()`` of the
    provider iterator and never while a chunk is handed to the consumer, so a
    suspended gateway generator cannot leak approval into the consumer's
    context and can be resumed from a different Context.
    """

    def __init__(
        self, factory: Callable[[], Iterator["StreamChunk"]], approved: bool
    ) -> None:
        self._approved = bool(approved)
        self._iterator: Iterator["StreamChunk"] | None = None
        self._factory = factory

    def __iter__(self) -> "_EgressScopedStream":
        return self

    def __next__(self) -> "StreamChunk":
        with _approve_model_egress(self._approved):
            if self._iterator is None:
                self._iterator = iter(self._factory())
            return next(self._iterator)

    def close(self) -> None:
        iterator, self._iterator = self._iterator, None
        close = getattr(iterator, "close", None)
        if callable(close):
            with _approve_model_egress(self._approved):
                close()


class BaseProvider:
    id = "base"
    label = "Base"
    local = True
    network = False
    default_model = "base"
    privacy_warning = "Provider behavior is not documented."

    def available(self) -> bool:
        return True

    def _selected_model(self, requested: str | None) -> str:
        """*requested*, or the configured default when none is named or only its file name is.

        Accounts other than the installation owner are shown a model path as its file
        name (``scrub_payload_paths``); only this provider's own default is matched.
        """
        if not requested or requested == scrub_payload_paths(self.default_model):
            return self.default_model
        return requested

    def stream_complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
    ) -> Iterator[StreamChunk]:
        result = self.complete(messages, model=model)
        for part in chunk_text(result.content):
            yield StreamChunk(
                provider=result.provider,
                model=result.model,
                content=part,
                done=False,
                metadata=result.metadata,
            )
        yield StreamChunk(
            provider=result.provider,
            model=result.model,
            content="",
            done=True,
            metadata=result.metadata,
        )

    def complete_vision(
        self,
        messages: list[dict[str, str]],
        image: bytes,
        *,
        media_type: str,
        model: str | None = None,
        max_output_tokens: int | None = None,
        cancelled=None,
    ) -> ModelResult:
        raise ProviderUnavailableError(
            f"Provider '{self.id}' does not support vision completion."
        )

    def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> EmbeddingResult:
        raise ProviderUnavailableError(
            f"Provider '{self.id}' does not support embeddings."
        )


class LocalProvider(BaseProvider):
    id = "local"
    label = "OpenAgent Local"
    local = True
    network = False
    default_model = "openagent-local"
    default_embedding_model = "openagent-local-hash-embedding"
    privacy_warning = "Offline deterministic provider. No network calls are made."

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
    ) -> ModelResult:
        user_message = next(
            (
                message["content"]
                for message in reversed(messages)
                if message["role"] == "user"
            ),
            "",
        )
        system_context = "\n".join(
            message["content"] for message in messages if message["role"] == "system"
        )
        content = local_assistant_response(user_message, system_context)
        return ModelResult(
            provider=self.id,
            model=model or self.default_model,
            content=content,
            metadata={
                "offline": True,
                "network": False,
                "routed": False,
                "deterministic_fallback": True,
                "local_model_server": False,
                "smooth_runtime": smooth_runtime_profile(task="chat").to_dict(),
            },
        )

    def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> EmbeddingResult:
        dimensions = 64
        embeddings = [
            local_hash_embedding(text, dimensions=dimensions) for text in texts
        ]
        return EmbeddingResult(
            provider=self.id,
            model=model or self.default_embedding_model,
            embeddings=embeddings,
            dimensions=dimensions,
            metadata={"offline": True, "network": False, "algorithm": "sha256-hashing"},
        )


def _clamped_output_limit(max_output_tokens: int | None) -> int:
    """The caller's output limit bounded by MODEL_OUTPUT_TOKENS_MAX (the one clamp)."""
    if max_output_tokens is None:
        return MODEL_OUTPUT_TOKENS_MAX
    return min(MODEL_OUTPUT_TOKENS_MAX, max(1, int(max_output_tokens)))


def _ollama_think_payload() -> dict[str, bool]:
    """Ollama's `think` switch. Off only when OPENAGENT_OLLAMA_THINK=false is set.

    Thinking models such as qwen3.5 spend the output budget on hidden reasoning, so a
    planner call can exceed the egress timeout. Without the variable the request is
    unchanged, so the default behaviour does not move.
    """
    value = os.environ.get("OPENAGENT_OLLAMA_THINK", "").strip().lower()
    return {"think": False} if value in {"0", "false", "off", "no"} else {}


def _thought_without_answering(item: object) -> bool:
    """True when an Ollama record carries hidden reasoning, which the app never shows."""
    message = item.get("message") if isinstance(item, dict) else None
    return isinstance(message, dict) and bool(message.get("thinking"))


def _ollama_file_backed_options(messages: list[dict[str, str]]) -> dict[str, Any]:
    """Request demand-paged local weights and prohibit memory locking in Ollama."""
    options = dict(provider_request_options(messages))
    options["use_mmap"] = True
    options["use_mlock"] = False
    options["num_gpu"] = 0
    return options


def _strict_local_model_storage() -> bool:
    """NVMe admission is a product invariant and cannot be disabled by env."""
    return True


def _require_loopback_model_service(base_url: str, provider: str) -> None:
    """Reject remote HTTP daemons before asking them for local filesystem paths."""
    try:
        parsed = urlsplit(base_url)
        host = (parsed.hostname or "").lower().rstrip(".")
        _ = parsed.port
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except (ValueError, TypeError):
        loopback = False
        parsed = None
    if (
        parsed is None
        or parsed.scheme != "http"
        or not loopback
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ProviderConfigurationError(
            f"{provider} must use a loopback HTTP endpoint for strict local model storage admission."
        )


def _admit_ollama_model_files(base_url: str, model: str) -> tuple[str, ...]:
    """Require every file-bearing Ollama Modelfile directive to point to NVMe."""
    _require_loopback_model_service(base_url, "Ollama")
    try:
        details = post_json(
            f"{base_url}/api/show", {"model": model}, headers={}, timeout_seconds=8.0
        )
    except Exception as exc:
        raise ProviderConfigurationError(
            f"Ollama model '{model}' cannot be admitted because /api/show is unavailable."
        ) from exc
    modelfile = details.get("modelfile")
    if (
        not isinstance(modelfile, str)
        or not modelfile
        or len(modelfile.encode("utf-8")) > 4 * 1024**2
    ):
        raise ProviderConfigurationError(
            f"Ollama model '{model}' has no bounded local Modelfile for storage admission."
        )

    file_paths: list[Path] = []
    from_count = 0
    # TEMPLATE, SYSTEM and LICENSE values are free text, often with unpaired quotes,
    # and may span lines inside triple quotes. Only file directives are parsed.
    in_block = False
    try:
        for line in modelfile.splitlines():
            stripped = line.strip()
            if in_block:
                in_block = stripped.count('"""') % 2 == 0
                continue
            if not stripped or stripped.startswith("#"):
                continue
            in_block = stripped.count('"""') % 2 == 1
            parts = stripped.split(maxsplit=1)
            directive = parts[0].upper()
            if directive not in {"FROM", "ADAPTER", "PROJECTOR", "DRAFT"}:
                continue
            if directive == "FROM":
                from_count += 1
            if len(parts) != 2:
                raise ProviderConfigurationError(
                    f"Ollama {directive} must identify exactly one local model file."
                )
            raw_path = parts[1].strip().strip("\"'")
            path = Path(raw_path).expanduser()
            if not path.is_absolute() or path.is_symlink():
                raise ProviderConfigurationError(
                    f"Ollama {directive} path is not an absolute, non-symlink local file."
                )
            resolved = path.resolve(strict=True)
            if not resolved.is_file():
                raise ProviderConfigurationError(
                    f"Ollama {directive} path is not a regular file."
                )
            from .adaptive_engine.residency.nvme_storage import require_nvme_path

            require_nvme_path(resolved)
            file_paths.append(resolved)
            if len(file_paths) > 32:
                raise ProviderConfigurationError(
                    "Ollama Modelfile names too many model files."
                )
    except (OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, ProviderConfigurationError):
            raise
        raise ProviderConfigurationError(
            f"Ollama model '{model}' has a model file that cannot be proven to reside on NVMe."
        ) from exc
    if not file_paths or from_count != 1:
        raise ProviderConfigurationError(
            f"Ollama model '{model}' must expose exactly one admitted local FROM file."
        )
    return tuple(dict.fromkeys(str(path) for path in file_paths))


def _ollama_vision_messages(
    messages: list[dict[str, str]], image: bytes
) -> list[dict[str, Any]]:
    """Attach one image to the latest user turn using Ollama's image field."""
    encoded = base64.b64encode(image).decode("ascii")
    result = [dict(message) for message in messages]
    image_index = next(
        (
            index
            for index in range(len(result) - 1, -1, -1)
            if result[index].get("role") == "user"
        ),
        None,
    )
    if image_index is None:
        result.append(
            {
                "role": "user",
                "content": "Describe the supplied image.",
                "images": [encoded],
            }
        )
    else:
        result[image_index]["images"] = [encoded]
    return result


_EXTERNAL_VISION_MAX_IMAGE_BYTES = 20 * 1024**2


def _openai_vision_messages(
    messages: list[dict[str, str]],
    image: bytes,
    media_type: str,
) -> list[dict[str, Any]]:
    """Attach one image to the latest user turn using OpenAI image_url parts."""
    if len(image) > _EXTERNAL_VISION_MAX_IMAGE_BYTES:
        # Bound the base64 JSON body BEFORE encoding (4/3 expansion) for
        # providers that receive the image over the network.
        raise ValueError(
            f"Image is {len(image)} bytes; external vision providers accept at most "
            f"{_EXTERNAL_VISION_MAX_IMAGE_BYTES} bytes."
        )
    data_url = f"data:{media_type};base64,{base64.b64encode(image).decode('ascii')}"
    result: list[dict[str, Any]] = []
    image_attached = False
    for message in reversed(messages):
        if not image_attached and message.get("role") == "user":
            content: list[dict[str, Any]] = []
            if message.get("content"):
                content.append({"type": "text", "text": str(message["content"])})
            content.append({"type": "image_url", "image_url": {"url": data_url}})
            result.append({"role": "user", "content": content})
            image_attached = True
        else:
            result.append(dict(message))
    result.reverse()
    if not image_attached:
        result.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the supplied image."},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        )
    return result


class OllamaProvider(BaseProvider):
    id = "ollama"
    label = "Ollama"
    local = True
    network = True
    privacy_warning = "Calls the configured Ollama server, normally on localhost."
    # Keep a short warm window for follow-up tokens; close requests unload.
    DEFAULT_KEEP_ALIVE = "2m"

    def __init__(self) -> None:
        self.base_url = os.environ.get(
            "OPENAGENT_OLLAMA_URL", "http://127.0.0.1:11434"
        ).rstrip("/")
        self.default_model = normalize_model_name(
            os.environ.get("OPENAGENT_OLLAMA_MODEL", CPU_MODEL_STACK["chat"])
        )
        self.default_embedding_model = normalize_model_name(
            os.environ.get("OPENAGENT_OLLAMA_EMBED_MODEL", self.default_model)
        )
        self._models_cache: list[str] = []
        self._models_cached_at = 0.0
        self._models_cached_approval = False
        self._cache_lock = threading.RLock()
        self._storage_status_by_model: dict[str, dict[str, Any]] = {}
        # Models this process asked Ollama to run. They are unloaded on close, so
        # closing the app does not leave them resident in a server it did not start.
        self._used_models: set[str] = set()
        # Listing-only admission cache (available()/discovery). Serving paths
        # always re-run /api/show. Only successes are cached.
        self._admission_cache: dict[
            str, tuple[float, tuple, tuple[str, ...], tuple]
        ] = {}
        self._tag_identity: dict[str, tuple] = {}

    ADMISSION_LISTING_TTL_SECONDS = 30.0

    def invalidate_admission_cache(self) -> None:
        with self._cache_lock:
            self._admission_cache.clear()
            self._tag_identity.clear()
            self._models_cached_at = 0.0

    @staticmethod
    def _file_signature(paths: tuple[str, ...]) -> tuple:
        records = []
        for path in paths:
            info = os.stat(path)
            records.append((path, info.st_size, info.st_mtime_ns, info.st_ino))
        return tuple(records)

    def _admit_model_storage_cached(self, model: str) -> tuple[str, ...]:
        """Admission for listings: reuse a recent success while nothing changed."""
        key = model
        now = time.monotonic()
        with self._cache_lock:
            entry = self._admission_cache.get(key)
            identity = (self.base_url, self._tag_identity.get(model))
        if entry is not None:
            expires, cached_identity, paths, signature = entry
            if (
                now < expires
                and cached_identity == identity
                and identity[1] is not None
            ):
                try:
                    if self._file_signature(paths) == signature:
                        self._storage_status_by_model[model] = {
                            "policy": "nvme-required",
                            "strict": True,
                            "admitted": True,
                            "reason": "all Modelfile weight and adapter paths resolve to NVMe",
                            "model_files": paths,
                        }
                        return paths
                except OSError:
                    pass
            with self._cache_lock:
                self._admission_cache.pop(key, None)
        paths = self._admit_model_storage(model)
        if paths and identity[1] is not None:
            try:
                signature = self._file_signature(paths)
            except OSError:
                return paths
            with self._cache_lock:
                self._admission_cache[key] = (
                    time.monotonic() + self.ADMISSION_LISTING_TTL_SECONDS,
                    identity,
                    paths,
                    signature,
                )
        return paths

    def _admit_model_storage(self, model: str) -> tuple[str, ...]:
        if not _strict_local_model_storage():
            self._storage_status_by_model[model] = {
                "policy": "nvme-required",
                "strict": False,
                "admitted": False,
                "reason": "strict local model storage policy is disabled",
            }
            return ()
        try:
            paths = _admit_ollama_model_files(self.base_url, model)
        except Exception as exc:
            self._storage_status_by_model[model] = {
                "policy": "nvme-required",
                "strict": True,
                "admitted": False,
                "reason": str(exc)[:500],
            }
            raise
        self._storage_status_by_model[model] = {
            "policy": "nvme-required",
            "strict": True,
            "admitted": True,
            "reason": "all Modelfile weight and adapter paths resolve to NVMe",
            "model_files": paths,
        }
        return paths

    def storage_admission_status(self, model: str | None = None) -> dict[str, Any]:
        model = model or self.default_model
        return dict(
            self._storage_status_by_model.get(
                model,
                {
                    "policy": "nvme-required",
                    "strict": _strict_local_model_storage(),
                    "admitted": False,
                    "reason": "model storage has not been admitted",
                },
            )
        )

    def admit_model_storage(self, model: str) -> dict[str, Any]:
        """Admit one selected model for management routes that do not serve it."""
        paths = self._admit_model_storage(model)
        return self._storage_metadata(paths) | self.storage_admission_status(model)

    def _request_keep_alive(self) -> str:
        return (
            os.environ.get(
                "OPENAGENT_OLLAMA_KEEP_ALIVE", self.DEFAULT_KEEP_ALIVE
            ).strip()
            or self.DEFAULT_KEEP_ALIVE
        )

    def _storage_metadata(self, paths: tuple[str, ...]) -> dict[str, Any]:
        if paths:
            return {
                "storage_tier": "nvme",
                "storage_admission": "modelfile-paths-verified",
                "weight_loading": "ollama-mmap-requested",
                "residency_policy": "mmap_warm_cache_during_configured_keep_alive_grace",
                "keep_alive_grace": self._request_keep_alive(),
                "model_files": paths,
            }
        return {
            "storage_tier": "unverified",
            "storage_admission": "strict-policy-disabled",
            "weight_loading": "ollama-mmap-requested",
        }

    def _remember_model(self, model: str) -> None:
        with self._cache_lock:
            self._used_models.add(model)

    def unload_models(self) -> list[str]:
        """Ask Ollama to release every model this process used; never raises.

        ``keep_alive: 0`` makes Ollama unload a model immediately, and it is a no-op
        for a model that is not loaded or a server that is not running.
        """
        if _strict_local_model_storage():
            try:
                _require_loopback_model_service(self.base_url, "Ollama")
            except ProviderConfigurationError:
                return []
        with self._cache_lock:
            models = sorted(self._used_models)
            self._used_models.clear()
        unloaded: list[str] = []
        for model in models:
            try:
                post_json(
                    f"{self.base_url}/api/generate",
                    {"model": model, "keep_alive": 0},
                    headers={},
                    timeout_seconds=3.0,
                )
                unloaded.append(model)
            except Exception:
                continue
        return unloaded

    def available(self) -> bool:
        models = self.installed_models()
        if not models:
            self._storage_status_by_model[self.default_model] = {
                "policy": "nvme-required",
                "strict": _strict_local_model_storage(),
                "admitted": False,
                "reason": "no local Ollama models are available",
            }
            return False
        if not _strict_local_model_storage():
            return True
        try:
            for selected in models:
                self._admit_model_storage_cached(selected)
        except (
            ProviderConfigurationError,
            ProviderUnavailableError,
            OSError,
            RuntimeError,
            ValueError,
        ):
            status = next(
                (
                    item
                    for item in list(self._storage_status_by_model.values())
                    if item.get("admitted") is False
                ),
                None,
            )
            self._storage_status_by_model[self.default_model] = dict(
                status
                or {
                    "policy": "nvme-required",
                    "strict": True,
                    "admitted": False,
                    "reason": "one or more installed Ollama models failed NVMe admission",
                }
            )
            return False
        self._storage_status_by_model[self.default_model] = {
            "policy": "nvme-required",
            "strict": True,
            "admitted": True,
            "reason": "every installed Ollama model has NVMe-backed Modelfile paths",
            "model_count": len(models),
        }
        return True

    def installed_models(self) -> list[str]:
        if _strict_local_model_storage():
            try:
                _require_loopback_model_service(self.base_url, "Ollama")
            except ProviderConfigurationError:
                return []
        now = time.monotonic()
        with self._cache_lock:
            if (
                now - self._models_cached_at <= 3.0
                and self._models_cached_approval == _external_approval.get()
            ):
                return list(self._models_cache)
        try:
            data = get_json(
                f"{self.base_url}/api/tags",
                timeout_seconds=_LOCAL_LISTING_TIMEOUT_SECONDS,
            )
            models = [
                str(item.get("name", "")).strip()
                for item in data.get("models", [])
                if str(item.get("name", "")).strip()
            ]
            identities = {
                str(item.get("name", "")).strip(): (
                    item.get("digest"),
                    item.get("modified_at"),
                    item.get("size"),
                )
                for item in data.get("models", [])
                if str(item.get("name", "")).strip()
                and (item.get("digest") or item.get("modified_at"))
            }
        except Exception:
            models = []
            identities = {}
        with self._cache_lock:
            self._tag_identity = identities
            self._models_cache = list(models)
            self._models_cached_at = now
            self._models_cached_approval = _external_approval.get()
        return models

    def resolve_model(self, requested: str | None) -> str:
        installed = self.installed_models()
        if not installed:
            return normalize_model_name(requested or self.default_model)
        wanted = normalize_model_name(requested or self.default_model)
        for name in installed:
            if model_name_matches(wanted, name):
                return name
        for preferred in preferred_ollama_models():
            for name in installed:
                if model_name_matches(preferred, name):
                    return name
        return installed[0]

    def resolve_vision_model(self, requested: str | None) -> str:
        installed = self.installed_models()
        if requested:
            wanted = normalize_model_name(requested)
            for name in installed:
                if model_name_matches(wanted, name):
                    return name
        vision_markers = (
            "llava",
            "qwen2.5vl",
            "qwen2-vl",
            "qwen3-vl",
            "minicpm-v",
            "moondream",
            "vision",
            "gemma3",
        )
        for name in installed:
            compact = name.lower().replace("_", "-")
            if any(marker in compact for marker in vision_markers):
                return name
        return self.resolve_model(requested)

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        response_format: str | dict[str, Any] | None = None,
        max_output_tokens: int | None = None,
        cancelled=None,
    ) -> ModelResult:
        selected_model = self.resolve_model(model)
        storage_paths = self._admit_model_storage(selected_model)
        self._remember_model(selected_model)
        options = _ollama_file_backed_options(messages)
        if max_output_tokens is not None:
            options["num_predict"] = _clamped_output_limit(max_output_tokens)
        keep_alive = self._request_keep_alive()
        payload = {
            "model": selected_model,
            "messages": messages,
            "stream": False,
            "options": options,
            "keep_alive": keep_alive,
            **_ollama_think_payload(),
        }
        if response_format is not None:
            payload["format"] = response_format
        stop = {"cancelled": cancelled} if cancelled is not None else {}
        response = post_json(f"{self.base_url}/api/chat", payload, headers={}, **stop)
        if (
            "think" not in payload
            and not _message_text(response)
            and _thought_without_answering(response)
        ):
            # The whole output budget went on reasoning: ask once for the answer.
            response = post_json(
                f"{self.base_url}/api/chat",
                {**payload, "think": False},
                headers={},
                **stop,
            )
        message = response.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content:
            # An empty/odd 200 is a provider failure, never assistant text.
            # A message that legitimately carries only tool calls is valid.
            if not (
                isinstance(message, dict)
                and message.get("tool_calls")
                and (content is None or content == "")
            ):
                raise ProviderUnavailableError(
                    "Ollama returned a response without assistant message content."
                )
            content = ""
        return ModelResult(
            provider=self.id,
            model=selected_model,
            content=content,
            metadata={
                "base_url": _public_base_url(self.base_url),
                "network": True,
                "local_network": True,
                **self._storage_metadata(storage_paths),
                "smooth_options": options,
            },
        )

    def complete_vision(
        self,
        messages: list[dict[str, str]],
        image: bytes,
        *,
        media_type: str,
        model: str | None = None,
        max_output_tokens: int | None = None,
        cancelled=None,
    ) -> ModelResult:
        selected_model = self.resolve_vision_model(model)
        storage_paths = self._admit_model_storage(selected_model)
        self._remember_model(selected_model)
        options = _ollama_file_backed_options(messages)
        if max_output_tokens is not None:
            options["num_predict"] = _clamped_output_limit(max_output_tokens)
        # Image patches consume considerably more prompt context than plain
        # text. The normal CPU profile can be as low as 512 tokens, which makes
        # even a small local vision request fail before generation starts.
        output_budget = int(options.get("num_predict", 192))
        options["num_ctx"] = max(int(options.get("num_ctx", 0)), output_budget + 2048)
        vision_messages = _ollama_vision_messages(messages, image)
        keep_alive = self._request_keep_alive()
        response = post_json(
            f"{self.base_url}/api/chat",
            {
                "model": selected_model,
                "messages": vision_messages,
                "stream": False,
                "options": options,
                "keep_alive": keep_alive,
                **_ollama_think_payload(),
            },
            headers={},
            timeout_seconds=vision_model_timeout_seconds(),
            cancelled=cancelled,
        )
        content = _message_text(response)
        if not content:
            raise ProviderUnavailableError(
                f"Ollama model '{selected_model}' returned no vision response. Confirm that the model supports images."
            )
        return ModelResult(
            provider=self.id,
            model=selected_model,
            content=content,
            metadata={
                "base_url": _public_base_url(self.base_url),
                "network": True,
                "local_network": True,
                "modality": "vision",
                "media_type": media_type,
                "image_transport": "ollama-message-images",
                **self._storage_metadata(storage_paths),
                "smooth_options": options,
            },
        )

    def stream_complete_vision(
        self,
        messages: list[dict[str, str]],
        image: bytes,
        *,
        media_type: str,
        model: str | None = None,
        max_output_tokens: int | None = None,
        cancelled=None,
    ) -> Iterator[StreamChunk]:
        selected_model = self.resolve_vision_model(model)
        storage_paths = self._admit_model_storage(selected_model)
        self._remember_model(selected_model)
        options = _ollama_file_backed_options(messages)
        if max_output_tokens is not None:
            options["num_predict"] = _clamped_output_limit(max_output_tokens)
        # Same image-patch context headroom as complete_vision.
        output_budget = int(options.get("num_predict", 192))
        options["num_ctx"] = max(int(options.get("num_ctx", 0)), output_budget + 2048)
        keep_alive = self._request_keep_alive()
        response = stream_json_lines(
            f"{self.base_url}/api/chat",
            {
                "model": selected_model,
                "messages": _ollama_vision_messages(messages, image),
                "stream": True,
                "options": options,
                "keep_alive": keep_alive,
                **_ollama_think_payload(),
            },
            headers={},
            cancelled=cancelled,
        )
        primary: BaseException | None = None
        done_seen = False
        try:
            for item in response:
                content = _message_text(item)
                done = bool(item.get("done"))
                done_seen = done_seen or done
                yield StreamChunk(
                    provider=self.id,
                    model=selected_model,
                    content=content,
                    done=done,
                    metadata={
                        "base_url": _public_base_url(self.base_url),
                        "network": True,
                        "local_network": True,
                        "modality": "vision",
                        "media_type": media_type,
                        "image_transport": "ollama-message-images",
                        **self._storage_metadata(storage_paths),
                        "smooth_options": options,
                    },
                )
                if done:
                    break
            if not done_seen:
                raise ProviderUnavailableError(
                    "Ollama vision stream ended without a done record"
                )
        except BaseException as exc:
            primary = exc
            raise
        finally:
            _release_stream(response, primary, "Ollama vision stream")

    def stream_complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_output_tokens: int | None = None,
        cancelled=None,
    ) -> Iterator[StreamChunk]:
        selected_model = self.resolve_model(model)
        storage_paths = self._admit_model_storage(selected_model)
        self._remember_model(selected_model)
        options = _ollama_file_backed_options(messages)
        if max_output_tokens is not None:
            options["num_predict"] = _clamped_output_limit(max_output_tokens)
        keep_alive = self._request_keep_alive()
        payload = {
            "model": selected_model,
            "messages": messages,
            "stream": True,
            "options": options,
            "keep_alive": keep_alive,
            **_ollama_think_payload(),
        }
        while True:
            response = stream_json_lines(
                f"{self.base_url}/api/chat", payload, headers={}, cancelled=cancelled
            )
            primary: BaseException | None = None
            done_seen = answered = thought = False
            try:
                for item in response:
                    content = _message_text(item)
                    done = bool(item.get("done"))
                    if done:
                        done_seen = True
                    answered = answered or bool(content)
                    thought = thought or _thought_without_answering(item)
                    if done and not answered and thought and "think" not in payload:
                        break
                    yield StreamChunk(
                        provider=self.id,
                        model=selected_model,
                        content=content,
                        done=done,
                        metadata={
                            "base_url": _public_base_url(self.base_url),
                            "network": True,
                            "local_network": True,
                            **self._storage_metadata(storage_paths),
                            "smooth_options": options,
                        },
                    )
                    if done:
                        # Ollama's done record is the protocol terminal boundary;
                        # do not dispatch trailing records as more assistant text.
                        break
                if not done_seen:
                    raise ProviderUnavailableError(
                        "Ollama stream ended without a done record"
                    )
            except BaseException as exc:
                primary = exc
                raise
            finally:
                _release_stream(response, primary, "Ollama stream")
            if answered or not thought or "think" in payload:
                return
            # The whole output budget went on reasoning: ask once for the answer.
            payload = {**payload, "think": False}

    def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> EmbeddingResult:
        selected_model = self.resolve_model(model or self.default_embedding_model)
        storage_paths = self._admit_model_storage(selected_model)
        self._remember_model(selected_model)
        embeddings: list[list[float]] = []
        for text in texts:
            response = post_json(
                f"{self.base_url}/api/embeddings",
                {
                    "model": selected_model,
                    "prompt": text,
                    "options": {"use_mmap": True, "use_mlock": False, "num_gpu": 0},
                    "keep_alive": self._request_keep_alive(),
                },
                headers={},
            )
            embeddings.append([float(value) for value in response.get("embedding", [])])
        dimensions = len(embeddings[0]) if embeddings else 0
        return EmbeddingResult(
            provider=self.id,
            model=selected_model,
            embeddings=embeddings,
            dimensions=dimensions,
            metadata={
                "base_url": _public_base_url(self.base_url),
                "network": True,
                "local_network": True,
                **self._storage_metadata(storage_paths),
            },
        )


# Listing a local server's models. Windows takes about 2s to refuse a connection
# to a closed port, so a server that is not running costs this whole timeout.
_LOCAL_LISTING_TIMEOUT_SECONDS = 0.5


class LlamaCppProvider(BaseProvider):
    id = "llamacpp"
    label = "llama.cpp"
    local = True
    network = True
    privacy_warning = "Calls the configured llama.cpp server, normally on localhost."

    def __init__(self) -> None:
        self.base_url = os.environ.get(
            "OPENAGENT_LLAMACPP_URL", "http://127.0.0.1:8080"
        ).rstrip("/")
        self.default_model = os.environ.get(
            "OPENAGENT_LLAMACPP_MODEL", CPU_MODEL_STACK["chat"]
        )
        self._storage_status_by_model: dict[str, dict[str, Any]] = {}

    def _admit_model_storage(self, requested: str | None) -> tuple[str, dict[str, Any]]:
        requested = model = self._selected_model(requested)
        try:
            selected, metadata = self._admit_model_storage_checked(requested)
        except Exception as exc:
            self._storage_status_by_model[model] = {
                "policy": "nvme-required",
                "strict": _strict_local_model_storage(),
                "admitted": False,
                "reason": str(exc)[:500],
            }
            raise
        self._storage_status_by_model[selected] = {
            "policy": "nvme-required",
            "strict": _strict_local_model_storage(),
            "admitted": metadata.get("storage_admission") == "props-paths-verified",
            "reason": (
                "/props model artifacts resolve to NVMe"
                if metadata.get("storage_admission") == "props-paths-verified"
                else "strict local model storage policy is disabled"
            ),
            "model_files": metadata.get("model_files", ()),
            "weight_loading": metadata.get("weight_loading"),
        }
        if model != selected:
            self._storage_status_by_model[model] = dict(
                self._storage_status_by_model[selected]
            )
        return selected, metadata

    def storage_admission_status(self, model: str | None = None) -> dict[str, Any]:
        model = self._selected_model(model)
        return dict(
            self._storage_status_by_model.get(
                model,
                {
                    "policy": "nvme-required",
                    "strict": _strict_local_model_storage(),
                    "admitted": False,
                    "reason": "model storage has not been admitted",
                },
            )
        )

    def _admit_model_storage_checked(
        self, requested: str | None
    ) -> tuple[str, dict[str, Any]]:
        if not _strict_local_model_storage():
            return requested or self.default_model, {
                "storage_tier": "unverified",
                "storage_admission": "strict-policy-disabled",
                "weight_loading": "llama-server-default-unverified",
            }
        _require_loopback_model_service(self.base_url, "llama.cpp")
        try:
            listing = get_json(
                f"{self.base_url}/v1/models",
                timeout_seconds=_LOCAL_LISTING_TIMEOUT_SECONDS,
            )
            records = listing.get("data")
            model_ids = (
                [
                    item.get("id")
                    for item in records
                    if isinstance(item, dict)
                    and isinstance(item.get("id"), str)
                    and item.get("id")
                ]
                if isinstance(records, list)
                else []
            )
            if not model_ids:
                raise ProviderConfigurationError(
                    "llama.cpp did not advertise a model ID."
                )
            wanted = str(requested or self.default_model).strip()
            if wanted in model_ids:
                selected = wanted
            elif wanted == self.default_model and len(model_ids) == 1:
                selected = model_ids[0]
            else:
                raise ProviderConfigurationError(
                    f"llama.cpp cannot prove which local model serves '{wanted}'."
                )
            props_url = f"{self.base_url}/props?{urlencode({'model': selected, 'autoload': 'false'})}"
            props = get_json(props_url, timeout_seconds=3.0)
        except ProviderConfigurationError:
            raise
        except Exception as exc:
            raise ProviderConfigurationError(
                "llama.cpp storage admission requires a loopback /v1/models and /props response."
            ) from exc

        alias = props.get("model_alias")
        if alias and alias != selected:
            raise ProviderConfigurationError(
                "llama.cpp /props returned a different model than requested."
            )
        if props.get("use_mmap") is not True or props.get("use_mlock") is not False:
            raise ProviderConfigurationError(
                "llama.cpp cannot be admitted for strict NVMe-backed serving unless /props "
                "proves mmap enabled and memory locking disabled."
            )
        if type(props.get("n_gpu_layers")) is not int or props["n_gpu_layers"] != 0:
            raise ProviderConfigurationError(
                "llama.cpp cannot be admitted for the CPU-only NVMe policy unless /props "
                "reports n_gpu_layers=0."
            )
        raw_paths: list[str] = []
        for key in (
            "model_path",
            "mmproj_path",
            "mmproj",
            "projector_path",
            "adapter_path",
            "draft_model_path",
        ):
            value = props.get(key)
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ProviderConfigurationError(
                        f"llama.cpp /props has an invalid {key}."
                    )
                raw_paths.append(value.strip())
        extra_paths = props.get("model_paths")
        if extra_paths is not None:
            if (
                not isinstance(extra_paths, list)
                or not extra_paths
                or any(
                    not isinstance(value, str) or not value.strip()
                    for value in extra_paths
                )
            ):
                raise ProviderConfigurationError(
                    "llama.cpp /props has an invalid model_paths inventory."
                )
            raw_paths.extend(value.strip() for value in extra_paths)
        if not raw_paths:
            raise ProviderConfigurationError(
                "llama.cpp /props did not expose a model_path."
            )
        modalities = props.get("modalities")
        if (
            isinstance(modalities, dict)
            and modalities.get("vision") is True
            and not any(
                key in props for key in ("mmproj_path", "mmproj", "projector_path")
            )
        ):
            raise ProviderConfigurationError(
                "llama.cpp vision model storage is unprovable because /props exposes no projector path."
            )
        from .adaptive_engine.residency.nvme_storage import require_nvme_path

        admitted: list[str] = []
        for raw_path in raw_paths:
            path = Path(raw_path).expanduser()
            if not path.is_absolute() or path.is_symlink():
                raise ProviderConfigurationError(
                    "llama.cpp model artifacts must be absolute local files."
                )
            try:
                resolved = path.resolve(strict=True)
                if not resolved.is_file():
                    raise ProviderConfigurationError(
                        "llama.cpp model artifacts must be regular files."
                    )
                require_nvme_path(resolved)
            except (OSError, RuntimeError, ValueError) as exc:
                if isinstance(exc, ProviderConfigurationError):
                    raise
                raise ProviderConfigurationError(
                    "llama.cpp model artifacts cannot be proven to reside on NVMe."
                ) from exc
            admitted.append(str(resolved))
        return selected, {
            "storage_tier": "nvme",
            "storage_admission": "props-paths-verified",
            "weight_loading": "llama-server-mmap-config-reported-not-runtime-proven",
            "compute_device": "cpu",
            "model_files": tuple(dict.fromkeys(admitted)),
        }

    def available(self) -> bool:
        try:
            self._admit_model_storage(self.default_model)
            return True
        except (
            ProviderConfigurationError,
            ProviderUnavailableError,
            OSError,
            RuntimeError,
            ValueError,
        ):
            return False

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_output_tokens: int | None = None,
    ) -> ModelResult:
        selected_model, storage = self._admit_model_storage(model or self.default_model)
        options = dict(provider_request_options(messages))
        if max_output_tokens is not None:
            options["num_predict"] = _clamped_output_limit(max_output_tokens)
        response = post_json(
            f"{self.base_url}/v1/chat/completions",
            {
                "model": selected_model,
                "messages": messages,
                "stream": False,
                "max_tokens": options["num_predict"],
                "temperature": options["temperature"],
                "top_p": options["top_p"],
                "cache_prompt": True,
            },
            headers={},
        )
        content = chat_completion_content(response)
        return ModelResult(
            provider=self.id,
            model=selected_model,
            content=content,
            metadata={
                "base_url": _public_base_url(self.base_url),
                "network": True,
                "local_network": True,
                **storage,
                "smooth_options": options,
            },
        )

    def stream_complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_output_tokens: int | None = None,
        cancelled=None,
    ) -> Iterator[StreamChunk]:
        selected_model, storage = self._admit_model_storage(model or self.default_model)
        options = dict(provider_request_options(messages))
        if max_output_tokens is not None:
            options["num_predict"] = _clamped_output_limit(max_output_tokens)
        response = stream_sse_json(
            f"{self.base_url}/v1/chat/completions",
            {
                "model": selected_model,
                "messages": messages,
                "stream": True,
                "max_tokens": options["num_predict"],
                "temperature": options["temperature"],
                "top_p": options["top_p"],
                "cache_prompt": True,
            },
            headers={},
            cancelled=cancelled,
        )
        primary: BaseException | None = None
        done_seen = False
        try:
            for item in response:
                content = delta_content(item)
                done = item.get("done") is True
                if done:
                    done_seen = True
                yield StreamChunk(
                    provider=self.id,
                    model=selected_model,
                    content=content,
                    done=done,
                    metadata={
                        "base_url": _public_base_url(self.base_url),
                        "network": True,
                        "local_network": True,
                        **storage,
                        "smooth_options": options,
                    },
                )
                if done:
                    break
            if not done_seen:
                raise ProviderUnavailableError(
                    "llama.cpp stream ended without a done marker"
                )
        except BaseException as exc:
            primary = exc
            raise
        finally:
            _release_stream(response, primary, "llama.cpp stream")


class OpenVINODirectProvider(BaseProvider):
    """Serve converted OpenVINO GenAI models through the resident native worker."""

    id = "openvino-direct"
    label = "OpenVINO Direct"
    local = True
    network = False
    privacy_warning = "Runs a converted OpenVINO model directly on the local CPU through inherited process pipes."

    def __init__(self, client: Any) -> None:
        self.client = client
        configured_path = os.environ.get("OPENAGENT_OPENVINO_MODEL_DIR", "").strip()
        # A checkout with the small, already-local INT4 CPU model should work
        # without a separate setup/download step. Explicit configuration wins.
        bundled_cpu = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "openvino"
            / "qwen2.5-1.5b-instruct-int4-ov"
        )
        required = (
            "config.json",
            "openvino_model.xml",
            "openvino_model.bin",
            "tokenizer.json",
        )
        self.model_path = configured_path or (
            str(bundled_cpu)
            if all((bundled_cpu / name).is_file() for name in required)
            else ""
        )
        requested_device = (
            os.environ.get("OPENAGENT_OPENVINO_DEVICE", "CPU").strip() or "CPU"
        )
        try:
            self._require_cpu_device(requested_device)
        except ProviderConfigurationError as exc:
            # A bad provider-specific setting must disable this route without
            # preventing unrelated local or cloud providers from starting.
            self._configuration_error = str(exc)
        else:
            self._configuration_error = ""
        self.device = "CPU"
        self.default_model = (
            os.environ.get(
                "OPENAGENT_OPENVINO_MODEL_ID", "openagent-direct-chat"
            ).strip()
            or "openagent-direct-chat"
        )
        self._load_lock = threading.RLock()
        self._admission = _LocalInferenceAdmission()
        self._resident_model_ids: set[str] = set()
        self._resident_model_signatures: dict[str, tuple[Any, ...]] = {}
        self._cache_identity_state: (
            tuple[tuple[tuple[str, int, int, int, int], ...], int, str, str] | None
        ) = None

    def available(self) -> bool:
        with self._load_lock:
            model_path = self.model_path
            configuration_error = self._configuration_error
        if (
            configuration_error
            or self.client is None
            or not model_path
            or not Path(model_path).expanduser().is_dir()
        ):
            return False
        try:
            admit_cpu_openvino_bundle(
                Path(model_path).expanduser(), model_identity="qwen2.5-1.5b-instruct"
            )
            from .adaptive_engine.residency.nvme_storage import require_nvme_path

            require_nvme_path(Path(model_path).expanduser())
            if self.client.available():
                return True
            status = self.client.status()
            if status.get("running"):
                live = self.client.status(start=True)
                return any(item.get("kind") == "llm" for item in live.get("models", []))
        except Exception:
            return False
        return False

    def cache_identity(self) -> str:
        with self._load_lock:
            configured_path = self.model_path
            configured_model = self.default_model
        try:
            admission = admit_cpu_openvino_bundle(
                Path(configured_path).expanduser(),
                model_identity="qwen2.5-1.5b-instruct",
            )
            root = Path(configured_path).expanduser().resolve(strict=True)
            bundle_files = sorted(
                item
                for item in root.rglob("*")
                if item.is_file() and not item.is_symlink()
            )

            def signature_for(files):
                records = []
                for path in files:
                    info = path.stat()
                    if not path.is_file() or path.is_symlink():
                        raise ValueError(
                            "OpenVINO cache identity requires regular bundle files"
                        )
                    records.append(
                        (
                            str(path.resolve(strict=True)),
                            info.st_size,
                            info.st_mtime_ns,
                            info.st_ctime_ns,
                            info.st_ino,
                        )
                    )
                return tuple(records)

            signature = signature_for(bundle_files)
            with self._load_lock:
                cached = self._cache_identity_state
                if (
                    cached is not None
                    and cached[0] == signature
                    and cached[1] == admission
                    and cached[2] == configured_model
                ):
                    return cached[3]
            bundle_hash = hashlib.sha256()
            for path in bundle_files:
                relative = path.relative_to(root).as_posix().encode("utf-8")
                bundle_hash.update(len(relative).to_bytes(4, "little"))
                bundle_hash.update(relative)
                bundle_hash.update(path.stat().st_size.to_bytes(8, "little"))
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        bundle_hash.update(chunk)
            identity = sha256_json(
                {
                    "model_id": configured_model,
                    "device": "CPU",
                    "bundle_bytes": admission,
                    "bundle_sha256": bundle_hash.hexdigest(),
                },
                compact=False,
                default=str,
            )
            if signature_for(bundle_files) != signature:
                return "openvino-changing:" + configured_path + ":" + configured_model
            with self._load_lock:
                if (
                    self.model_path == configured_path
                    and self.default_model == configured_model
                ):
                    self._cache_identity_state = (
                        signature,
                        admission,
                        configured_model,
                        identity,
                    )
            return identity
        except (OSError, CPUModelAdmissionError, TypeError, ValueError):
            return "openvino-unavailable:" + configured_path + ":" + configured_model

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        cancelled=None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_strings=(),
    ) -> ModelResult:
        with self._admission.acquire(cancelled):
            return self._complete_admitted(
                messages,
                model=model,
                cancelled=cancelled,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_strings=stop_strings,
            )

    def _complete_admitted(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        cancelled=None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_strings=(),
    ) -> ModelResult:
        model_id = model or self.default_model
        self._ensure_loaded(model_id, cancelled=cancelled)
        self._require_cpu_device(self.device)
        runtime_messages = self._runtime_messages(messages)
        options = provider_request_options(messages)
        generation = self._generation_options(
            options,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_strings=stop_strings,
        )
        generate_options = {"cancelled": cancelled} if cancelled is not None else {}
        result = self.client.generate(
            model_id,
            messages=runtime_messages,
            generation=generation,
            **generate_options,
        )
        content = str(result.get("text", ""))
        if not content:
            raise ProviderUnavailableError(
                "The direct OpenVINO model returned an empty response."
            )
        factual = self._runtime_fact_response(messages)
        if factual:
            content = factual
        return ModelResult(
            provider=self.id,
            model=model_id,
            content=content,
            metadata={
                "network": False,
                "direct_hardware": True,
                "device": result.get("device", self.device),
                "latency_ms": result.get("latency_ms"),
                "resident": True,
                "storage_tier": "nvme",
                "weight_loading": "openvino-enable-mmap",
            },
        )

    def stream_complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        cancelled=None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_strings=(),
    ) -> Iterator[StreamChunk]:
        with self._admission.acquire(cancelled):
            yield from self._stream_complete_admitted(
                messages,
                model=model,
                cancelled=cancelled,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_strings=stop_strings,
            )

    def _stream_complete_admitted(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        cancelled=None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_strings=(),
    ) -> Iterator[StreamChunk]:
        model_id = model or self.default_model
        self._ensure_loaded(model_id, cancelled=cancelled)
        self._require_cpu_device(self.device)
        runtime_messages = self._runtime_messages(messages)
        options = provider_request_options(messages)
        generation = self._generation_options(
            options,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_strings=stop_strings,
        )
        emitted = False
        done_seen = False
        final: dict[str, Any] = {}
        stream_options = {"cancelled": cancelled} if cancelled is not None else {}
        events = self.client.stream_generate(
            model_id, messages=runtime_messages, generation=generation, **stream_options
        )
        primary: BaseException | None = None
        try:
            for event in events:
                if event.get("type") == "token":
                    content = str(event.get("content", ""))
                    if content:
                        emitted = True
                        yield StreamChunk(
                            self.id,
                            model_id,
                            content,
                            False,
                            {
                                "network": False,
                                "direct_hardware": True,
                                "device": self.device,
                                "streamed": True,
                                "storage_tier": "nvme",
                                "weight_loading": "openvino-enable-mmap",
                            },
                        )
                elif event.get("type") == "done":
                    final = event
                    done_seen = True
                    break
        except BaseException as exc:
            primary = exc
            raise
        finally:
            _release_stream(events, primary, "OpenVINO stream")
        if not done_seen:
            if cancelled is not None and cancelled():
                raise ExecutionCancelled("OpenVINO generation cancelled")
            raise ProviderUnavailableError(
                "OpenVINO worker stream ended without a completion event."
            )
        if not emitted and final.get("text"):
            yield StreamChunk(
                self.id,
                model_id,
                str(final["text"]),
                False,
                {
                    "network": False,
                    "direct_hardware": True,
                    "device": final.get("device", self.device),
                    "streamed": False,
                    "storage_tier": "nvme",
                    "weight_loading": "openvino-enable-mmap",
                },
            )
        yield StreamChunk(
            self.id,
            model_id,
            "",
            True,
            {
                "network": False,
                "direct_hardware": True,
                "device": final.get("device", self.device),
                "latency_ms": final.get("latency_ms"),
                "first_token_ms": final.get("first_token_ms"),
                "resident": True,
                "streamed": bool(final.get("streamed", emitted)),
                "storage_tier": "nvme",
                "weight_loading": "openvino-enable-mmap",
            },
        )

    @staticmethod
    def _generation_options(
        options, *, temperature=None, top_p=None, top_k=None, stop_strings=()
    ) -> dict[str, Any]:
        stop_strings = _olmoe_stop_strings(stop_strings)
        selected_temperature = (
            options.get("temperature", 0.7) if temperature is None else temperature
        )
        selected_top_p = options.get("top_p", 0.9) if top_p is None else top_p
        selected_top_k = options.get("top_k", 50) if top_k is None else top_k
        if (
            isinstance(selected_temperature, bool)
            or not isinstance(selected_temperature, (int, float))
            or not math.isfinite(selected_temperature)
            or not 0 <= selected_temperature <= 4
            or 0 < selected_temperature < 0.01
        ):
            raise ValueError("OpenVINO CPU temperature must be zero or in [0.01, 4]")
        if (
            isinstance(selected_top_p, bool)
            or not isinstance(selected_top_p, (int, float))
            or not math.isfinite(selected_top_p)
            or not 0.01 <= selected_top_p <= 1
        ):
            raise ValueError("OpenVINO CPU top_p must be finite and in [0.01, 1]")
        if type(selected_top_k) is not int or not 0 <= selected_top_k <= 1000:
            raise ValueError("OpenVINO CPU top_k must be an integer in [0, 1000]")
        generation = {
            "max_new_tokens": int(options.get("num_predict", 256)),
            "temperature": float(selected_temperature),
            "top_p": float(selected_top_p),
            "top_k": selected_top_k,
            "do_sample": selected_temperature > 0.0,
        }
        if stop_strings:
            generation["stop_strings"] = list(stop_strings)
        return generation

    def configure(
        self, *, model_path: str = "", device: str = "", model_id: str = ""
    ) -> None:
        if device:
            self._require_cpu_device(device)
        with self._load_lock:
            changed = False
            if model_path:
                changed = changed or model_path != self.model_path
                self.model_path = model_path
            if device:
                self.device = "CPU"
            if model_id:
                changed = changed or model_id != self.default_model
                self.default_model = model_id
            if changed:
                self._cache_identity_state = None

    @staticmethod
    def _require_cpu_device(device: str) -> None:
        if not isinstance(device, str) or device.strip().upper() != "CPU":
            raise ProviderConfigurationError(
                "The local Phase 1 OpenVINO route is CPU-only; select device CPU."
            )

    def _runtime_messages(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        runtime_fact = {
            "role": "system",
            "content": (
                "Runtime facts you must not contradict: You are OpenAgent running fully locally on the user's machine. "
                f"This response is generated by OpenVINO Direct on the local {self.device.upper()} device. "
                "No cloud model or external provider is involved. Never claim cloud infrastructure. "
                "When asked about runtime hardware, state these facts briefly and accurately."
            ),
        }
        return [runtime_fact, *messages]

    def _runtime_fact_response(self, messages: list[dict[str, str]]) -> str:
        user = next(
            (
                item.get("content", "")
                for item in reversed(messages)
                if item.get("role") == "user"
            ),
            "",
        ).lower()
        asks_runtime = any(
            phrase in user
            for phrase in (
                "what hardware",
                "which hardware",
                "what device",
                "which device",
                "running locally",
                "running on cloud",
                "are you local",
            )
        )
        if not asks_runtime:
            return ""
        return (
            f"I am running fully locally through OpenVINO Direct on this machine's {self.device.upper()} device; "
            "no cloud model or external provider handled this response."
        )

    def _ensure_loaded(self, model_id: str, *, cancelled=None) -> None:
        if self._configuration_error:
            raise ProviderConfigurationError(self._configuration_error)
        if cancelled is not None and not callable(cancelled):
            raise ValueError("OpenVINO cancellation must be callable")

        def check_cancelled() -> None:
            if cancelled is not None and cancelled():
                raise ExecutionCancelled("OpenVINO model admission was cancelled")

        def retire_cancelled_load(failure: BaseException) -> None:
            try:
                self.client.unload(model_id)
            except BaseException as cleanup_error:
                self._resident_model_ids.add(model_id)
                self._resident_model_signatures.pop(model_id, None)
                try:
                    failure.add_note(
                        "cancelled OpenVINO load cleanup failed: "
                        + failure_summary(cleanup_error)
                    )
                except BaseException:
                    pass
            else:
                self._resident_model_ids.discard(model_id)
                self._resident_model_signatures.pop(model_id, None)

        check_cancelled()
        with self._load_lock:
            check_cancelled()
            self._require_cpu_device(self.device)
            path = Path(self.model_path).expanduser() if self.model_path else None
            if path is None or not path.is_dir():
                raise ProviderConfigurationError(
                    "Set OPENAGENT_OPENVINO_MODEL_DIR to a locally converted OpenVINO GenAI model directory."
                )
            if self.device.upper() == "CPU":
                try:
                    admit_cpu_openvino_bundle(
                        path, model_identity="qwen2.5-1.5b-instruct"
                    )
                    from .adaptive_engine.residency.nvme_storage import (
                        require_nvme_path,
                    )

                    require_nvme_path(path)
                except CPUModelAdmissionError as exc:
                    raise ProviderConfigurationError(str(exc)) from exc
                except ValueError as exc:
                    raise ProviderConfigurationError(str(exc)) from exc
            try:
                admitted_signature = self._bundle_resident_signature(path)
            except (OSError, RuntimeError) as exc:
                raise ProviderConfigurationError(
                    f"OpenVINO model bundle changed or could not be inventoried: {exc}"
                ) from exc
            try:
                admit_cpu_openvino_bundle(path, model_identity="qwen2.5-1.5b-instruct")
                if self._bundle_resident_signature(path) != admitted_signature:
                    raise ProviderConfigurationError(
                        "OpenVINO model bundle changed during exact CPU admission"
                    )
            except (CPUModelAdmissionError, OSError, RuntimeError) as exc:
                raise ProviderConfigurationError(str(exc)) from exc
            try:
                check_cancelled()
                status = self.client.status(start=True)
                check_cancelled()
                if not status.get("running"):
                    self._resident_model_ids.clear()
                    self._resident_model_signatures.clear()
                else:
                    worker_llm_ids = {
                        item.get("model_id")
                        for item in status.get("models", [])
                        if item.get("kind") == "llm"
                        and isinstance(item.get("model_id"), str)
                    }
                    self._resident_model_ids.intersection_update(worker_llm_ids)
                    self._resident_model_signatures = {
                        resident_id: signature
                        for resident_id, signature in self._resident_model_signatures.items()
                        if resident_id in worker_llm_ids
                    }
                active_model_loaded = any(
                    item.get("model_id") == model_id and item.get("kind") == "llm"
                    for item in status.get("models", [])
                )
                if active_model_loaded:
                    if (
                        self._resident_model_signatures.get(model_id)
                        == admitted_signature
                    ):
                        self._retire_stale_models(model_id)
                        check_cancelled()
                        return
                    unload = getattr(self.client, "unload", None)
                    if not callable(unload):
                        raise ProviderUnavailableError(
                            "OpenVINO worker cannot retire the mismatched resident model before replacement"
                        )
                    unload(model_id)
                    self._resident_model_ids.discard(model_id)
                    self._resident_model_signatures.pop(model_id, None)
                # A cancelled request may retire the worker. Never trust the
                # previous process's cached residency after a fresh status.
                else:
                    self._resident_model_ids.discard(model_id)
                    self._resident_model_signatures.pop(model_id, None)
            except Exception as exc:
                if isinstance(exc, (ExecutionCancelled, InterruptedError)):
                    raise
                raise ProviderUnavailableError(
                    f"The direct CPU worker is unavailable: {exc}"
                ) from exc
            try:
                check_cancelled()
                if self._bundle_resident_signature(path) != admitted_signature:
                    raise ProviderConfigurationError(
                        "OpenVINO model bundle changed before worker model allocation"
                    )
                # Track the worker owner before dispatch: load_llm can fail
                # after creating a partial resident model, and close/retry
                # must still know which ID may need retirement.
                self._resident_model_ids.add(model_id)
                self._resident_model_signatures.pop(model_id, None)
                self.client.load_llm(
                    str(path.resolve()),
                    device=self.device,
                    model_id=model_id,
                    scheduler={
                        "enabled": True,
                        "enable_prefix_caching": True,
                        "dynamic_split_fuse": True,
                        "max_num_seqs": 4,
                    },
                )
                try:
                    check_cancelled()
                except (ExecutionCancelled, InterruptedError) as cancelled_error:
                    # load_llm itself is not interruptible. Retire the model
                    # immediately after it returns instead of publishing a
                    # cancelled request's residency as a reusable owner.
                    retire_cancelled_load(cancelled_error)
                    raise
                if self._bundle_resident_signature(path) != admitted_signature:
                    try:
                        self.client.unload(model_id)
                    except Exception as cleanup_error:
                        self._resident_model_ids.add(model_id)
                        self._resident_model_signatures.pop(model_id, None)
                        raise ProviderConfigurationError(
                            "OpenVINO model bundle changed during load and its partially admitted worker model "
                            f"could not be retired: {cleanup_error}"
                        ) from cleanup_error
                    self._resident_model_ids.discard(model_id)
                    self._resident_model_signatures.pop(model_id, None)
                    raise ProviderConfigurationError(
                        "OpenVINO model bundle changed while the direct CPU model was loading"
                    )
                try:
                    check_cancelled()
                except (ExecutionCancelled, InterruptedError) as cancelled_error:
                    retire_cancelled_load(cancelled_error)
                    raise
                self._resident_model_ids.add(model_id)
                self._resident_model_signatures[model_id] = admitted_signature
                self._retire_stale_models(model_id)
                try:
                    check_cancelled()
                except (ExecutionCancelled, InterruptedError) as cancelled_error:
                    retire_cancelled_load(cancelled_error)
                    raise
            except ProviderConfigurationError:
                raise
            except (ExecutionCancelled, InterruptedError):
                raise
            except Exception as exc:
                raise ProviderUnavailableError(
                    f"OpenVINO could not load the direct model: {exc}"
                ) from exc

    def _retire_stale_models(self, active_model_id: str) -> None:
        """Release provider-owned models left resident after route reconfiguration."""
        unload = getattr(self.client, "unload", None)
        if not callable(unload):
            return
        failures: list[str] = []
        for stale_id in tuple(self._resident_model_ids - {active_model_id}):
            try:
                unload(stale_id)
            except Exception as exc:
                failures.append(f"{stale_id}: {exc}")
                continue
            self._resident_model_ids.discard(stale_id)
            self._resident_model_signatures.pop(stale_id, None)
        if failures:
            raise ProviderUnavailableError(
                "OpenVINO loaded the active model but could not retire stale resident models: "
                + "; ".join(failures)
            )

    @staticmethod
    def _bundle_resident_signature(root: Path) -> tuple[Any, ...]:
        resolved_root = root.resolve(strict=True)
        records = []
        for path in sorted(resolved_root.rglob("*")):
            if path.is_symlink():
                raise ProviderConfigurationError(
                    "OpenVINO model bundle contains a symbolic link"
                )
            if not path.is_file():
                continue
            info = path.stat()
            records.append(
                (
                    path.relative_to(resolved_root).as_posix(),
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                    info.st_ino,
                )
            )
        if not records:
            raise ProviderConfigurationError(
                "OpenVINO model bundle contains no regular files"
            )
        return (str(resolved_root), *records)


_OLMOE_KERNEL_BY_FORMAT = {
    "float32": "native-cpu-numba",
    "int8-row": "native-cpu-numba",
    "int2-row": "int2-row-numba",
    "int3-grouped-g64": "int3-grouped-g64-numba",
    "int4-row": "packed-int4-numba",
    "int4-grouped-g64": "grouped-int4-numba",
    "mxfp4-e2m1-g32-ue8m0": "mxfp4-e2m1-g32-ue8m0-numba",
    "q4_0": "q4_0-numba",
    "q4_1": "q4_1-numba",
    "q5_0": "q5_0-numba",
    "q5_1": "q5_1-numba",
    "q8_0": "q8_0-numba",
    "q8_1": "q8_1-numba",
    "fp8-e4m3-b128-f32": "fp8-e4m3-b128-f32-numba",
}

# The selected local-model goal is explicitly CPU-only. Keep this allowlist
# next to the provider's format mapping so environment and UI configuration
# cannot opt into an accelerator kernel through the general gateway.
_OLMOE_DIRECT_RESIDENT_WORKING_SET_BYTES = 8 * 1024**3


def _olmoe_environment_float(
    name: str, default: float, *, minimum: float, maximum: float
) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except (TypeError, ValueError, OverflowError):
        value = default
    if not math.isfinite(value):
        value = default
    return min(maximum, max(minimum, value))


def _olmoe_environment_budget(name: str, default: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError, OverflowError):
        return default
    if value <= 0 or value > 2**63 - 1:
        return default
    return min(value, maximum)


def _require_olmoe_cpu_kernel(kernel: str | None) -> None:
    if kernel is None or kernel in _OLMOE_KERNEL_BY_FORMAT.values():
        return
    raise ProviderConfigurationError(
        f"OLMoE direct CPU mode does not allow kernel {kernel!r}; "
        "select a declared CPU kernel."
    )


def _olmoe_default_kernel_for_format(persisted_format: str) -> str:
    """Select the format's declared native consumer; never fall back implicitly."""
    try:
        return _OLMOE_KERNEL_BY_FORMAT[persisted_format]
    except KeyError:
        raise ProviderConfigurationError(
            f"OLMoE format {persisted_format!r} has no default native consumer"
        ) from None


class OlmoeDirectProvider(BaseProvider):
    """Run the independently implemented OLMoE decoder and streamed experts."""

    id = "olmoe-direct"
    label = "OLMoE Direct"
    local = True
    network = False
    default_model = "allenai/OLMoE-1B-7B-0125-Instruct"
    privacy_warning = "Runs the configured OLMoE checkpoint and expert container entirely on this machine."

    def __init__(self, direct_hardware: Any = None) -> None:
        self.direct_hardware = direct_hardware
        self._configuration_error = None
        self.model_path = os.environ.get("OPENAGENT_OLMOE_MODEL_DIR", "").strip()
        self.manifest_path = os.environ.get("OPENAGENT_OLMOE_MANIFEST", "").strip()
        self.native_library_path = os.environ.get(
            "OPENAGENT_OLMOE_NATIVE_LIBRARY", ""
        ).strip()
        # Keep the default packed CPU working set within the gateway's
        # 8 GiB resident admission envelope for the local OLMoE geometry.
        self.cache_gb = _olmoe_environment_float(
            "OPENAGENT_OLMOE_EXPERT_CACHE_GB", 3.0, minimum=0.25, maximum=8.0
        )
        self.context_tokens = env_int_clamped(
            "OPENAGENT_OLMOE_CONTEXT", 4096, minimum=1, maximum=32768
        )
        self.max_output_tokens = env_int_clamped(
            "OPENAGENT_OLMOE_MAX_OUTPUT", 128, minimum=1, maximum=8192
        )
        self.native_max_resident_bytes = _olmoe_environment_budget(
            "OPENAGENT_OLMOE_NATIVE_MAX_RESIDENT_BYTES", 8 * 1024**3, 8 * 1024**3
        )
        self.native_max_edge_resident_bytes = _olmoe_environment_budget(
            "OPENAGENT_OLMOE_NATIVE_MAX_EDGE_RESIDENT_BYTES", 2 * 1024**3, 2 * 1024**3
        )
        self.native_max_transfer_bytes = _olmoe_environment_budget(
            "OPENAGENT_OLMOE_NATIVE_MAX_TRANSFER_BYTES", 1024**3, 1024**3
        )
        self.native_max_staging_bytes = _olmoe_environment_budget(
            "OPENAGENT_OLMOE_NATIVE_MAX_STAGING_BYTES", 2 * 1024**3, 2 * 1024**3
        )
        self.native_max_conversion_bytes = _olmoe_environment_budget(
            "OPENAGENT_OLMOE_NATIVE_MAX_CONVERSION_BYTES", 2 * 1024**3, 2 * 1024**3
        )
        self.io_mode = (
            os.environ.get("OPENAGENT_OLMOE_IO_MODE", "direct").strip().lower()
        )
        if self.io_mode not in {"buffered", "mmap", "direct", "uring"}:
            self.io_mode = "direct"
        self.weight_storage = (
            os.environ.get("OPENAGENT_OLMOE_WEIGHT_STORAGE", "file-backed")
            .strip()
            .lower()
        )
        if self.weight_storage != "file-backed":
            self._configuration_error = "OPENAGENT_OLMOE_WEIGHT_STORAGE must be file-backed; resident weights are disabled"
        self.prefetch_workers = env_int_clamped(
            "OPENAGENT_OLMOE_PREFETCH_WORKERS", 2, minimum=1, maximum=16
        )
        self.prefetch_depth = max(
            self.prefetch_workers,
            env_int_clamped(
                "OPENAGENT_OLMOE_PREFETCH_DEPTH", 8, minimum=1, maximum=1024
            ),
        )
        try:
            self.storage_roots = _olmoe_storage_roots(
                os.environ.get("OPENAGENT_OLMOE_STORAGE_ROOTS", "")
            )
        except (OSError, ValueError) as exc:
            self.storage_roots = {}
            self._configuration_error = str(exc)
        # Format-specific CPU kernels are selected from the admitted manifest;
        # external configuration cannot override that mapping.
        configured_kernel = os.environ.get("OPENAGENT_OLMOE_KERNEL", "").strip()
        self.preferred_kernel = configured_kernel or None
        self._runtime: Any = None
        self._lock = threading.RLock()
        # Single-flight lease for engine generation. A plain Lock may be
        # released from another thread when a suspended stream is resumed
        # there, and read-only calls (available/specs) never take it.
        self._generation_lock = threading.Lock()
        self._close_epoch = 0
        self.close_notes: list[str] = []
        self._admission = _LocalInferenceAdmission()
        self._artifact_signature = None
        self._artifact_ready = False

    def _manifest_route_metadata(self, manifest_override=None) -> dict[str, Any]:
        model_bytes = 0
        try:
            if self.weight_storage != "file-backed":
                raise ValueError("OLMoE serving requires file-backed weights")
            root = Path(self.model_path).resolve(strict=True)
            from .adaptive_engine.residency.nvme_storage import require_nvme_path

            require_nvme_path(root)
            _, model_bytes = _olmoe_safetensors(root)
            from .adaptive_engine.experts.expert_runtime import SparseExpertManifest
            from .adaptive_engine.families.olmoe.olmoe import (
                OlmoeConfig,
                olmoe_metadata_fingerprint,
            )
            from .adaptive_engine.families.olmoe.olmoe_leased_cpu_decoder import (
                C_LEASED_CPU_FORMATS,
                NUMBA_LEASED_FORMATS,
                olmoe_numba_backend,
                olmoe_resident_working_set_bytes,
            )

            manifest = manifest_override or SparseExpertManifest.read(
                self.manifest_path
            )
            if (
                manifest.architecture != "olmoe"
                or manifest.fingerprint != olmoe_metadata_fingerprint(root)
            ):
                raise ValueError(
                    "OLMoE manifest does not match the configured checkpoint"
                )
            config = OlmoeConfig.read(root)
            formats = {layer.dtype for layer in manifest.layers}
            if len(formats) != 1:
                raise ValueError("mixed OLMoE persisted formats")
            persisted_format = next(iter(formats))
            resident_working_set = olmoe_resident_working_set_bytes(
                config,
                context_tokens=self.context_tokens,
                expert_cache_bytes=int(self.cache_gb * 1024**3),
            )
            from .adaptive_engine.families.olmoe.olmoe_leased_cpu_decoder import (
                olmoe_cpu_format_route,
            )

            route = olmoe_cpu_format_route(
                persisted_format,
                model_bytes=model_bytes,
                resident_limit_bytes=_OLMOE_DIRECT_RESIDENT_WORKING_SET_BYTES,
                resident_working_set_bytes=resident_working_set,
            )
            native_library = (
                Path(self.native_library_path).expanduser()
                if self.native_library_path
                else None
            )
            if self.weight_storage == "file-backed":
                try:
                    olmoe_numba_backend(persisted_format)
                except (ImportError, ValueError):
                    route = (
                        "native-leased-cpu"
                        if persisted_format in C_LEASED_CPU_FORMATS
                        and native_library is not None
                        and native_library.is_file()
                        else "unavailable"
                    )
                else:
                    route = "file-backed-cpu"
            if route == "native-leased-cpu" and (
                native_library is None or not native_library.is_file()
            ):
                route = "unavailable"
            elif (
                route == "native-leased-cpu"
                and persisted_format in NUMBA_LEASED_FORMATS
            ):
                try:
                    olmoe_numba_backend(persisted_format)
                except (ImportError, ValueError):
                    route = "unavailable"
            elif route == "numba-cpu":
                try:
                    olmoe_numba_backend(persisted_format)
                except (ImportError, ValueError):
                    route = (
                        "native-leased-cpu"
                        if persisted_format in C_LEASED_CPU_FORMATS
                        and native_library is not None
                        and native_library.is_file()
                        else "unavailable"
                    )
            return {
                "architecture": "olmoe",
                "persisted_format": persisted_format,
                "execution_backend": route,
                "model_bytes": model_bytes,
                "resident_working_set_bytes": resident_working_set,
                "native_library_configured": bool(self.native_library_path),
                "weight_storage": self.weight_storage,
            }
        except (ImportError, OSError, ValueError, KeyError, TypeError):
            return {"architecture": "olmoe", "execution_backend": "unavailable"}

    def cache_identity(self) -> str:
        """Bind gateway response cache entries to the exact local OLMoE tuple."""
        try:
            with self._lock:
                model_path = self.model_path
                manifest_configured_path = self.manifest_path
                model_id = self.default_model
                kernel = self.preferred_kernel
                weight_storage = self.weight_storage
                context_tokens = self.context_tokens
                expert_cache_bytes = int(self.cache_gb * 1024**3)
            from .adaptive_engine.experts.expert_runtime import SparseExpertManifest

            manifest_path = Path(manifest_configured_path)
            manifest_stat_before = manifest_path.stat()
            manifest = SparseExpertManifest.read(manifest_path)
            manifest_stat_after = manifest_path.stat()
            if (
                manifest_stat_before.st_size,
                manifest_stat_before.st_mtime_ns,
                manifest_stat_before.st_ctime_ns,
                manifest_stat_before.st_ino,
            ) != (
                manifest_stat_after.st_size,
                manifest_stat_after.st_mtime_ns,
                manifest_stat_after.st_ctime_ns,
                manifest_stat_after.st_ino,
            ):
                return "olmoe-changing:" + model_path + ":" + manifest_configured_path
            root = Path(model_path).resolve(strict=True)
            files = [
                root / "config.json",
                root / "tokenizer.json",
                Path(self.manifest_path),
            ]
            shards, _ = _olmoe_safetensors(root)
            files.extend(shards)

            def signature_for_files():
                records = []
                for path in files:
                    info = path.stat()
                    records.append(
                        (
                            str(path.resolve(strict=True)),
                            info.st_size,
                            info.st_mtime_ns,
                            info.st_ctime_ns,
                            info.st_ino,
                        )
                    )
                return records

            signature = signature_for_files()
            manifest_identity = sha256_json(manifest.to_dict(), allow_nan=False)
            tokenizer_identity = sha256_hex((root / "tokenizer.json").read_bytes())
            payload = {
                "architecture": "olmoe",
                "fingerprint": manifest.fingerprint,
                "manifest_sha256": manifest_identity,
                "tokenizer_sha256": tokenizer_identity,
                "checkpoint_metadata": __import__(
                    "openagent.adaptive_engine.families.olmoe.olmoe",
                    fromlist=["olmoe_metadata_fingerprint"],
                ).olmoe_metadata_fingerprint(root),
                "formats": sorted({layer.dtype for layer in manifest.layers}),
                "weight_storage": weight_storage,
                "files": signature,
                "kernel": kernel,
                "model": model_id,
                "context_tokens": context_tokens,
                "expert_cache_bytes": expert_cache_bytes,
            }
            if signature_for_files() != signature:
                return "olmoe-changing:" + model_path + ":" + manifest_configured_path
            with self._lock:
                if (
                    self.model_path != model_path
                    or self.manifest_path != manifest_configured_path
                    or self.default_model != model_id
                    or self.preferred_kernel != kernel
                    or self.weight_storage != weight_storage
                    or self.context_tokens != context_tokens
                    or int(self.cache_gb * 1024**3) != expert_cache_bytes
                ):
                    return (
                        "olmoe-changing:" + model_path + ":" + manifest_configured_path
                    )
            return sha256_json(payload, compact=False)
        except (OSError, ValueError, KeyError, TypeError):
            return "olmoe-unavailable:" + self.model_path + ":" + self.manifest_path

    def available(self) -> bool:
        with self._lock:
            return self._available_locked()

    def generation_vocab_size(self) -> int:
        from .adaptive_engine.families.olmoe.olmoe import OlmoeConfig

        with self._lock:
            model_path = self.model_path
        return OlmoeConfig.read(model_path).vocab_size

    def _available_locked(self) -> bool:
        if self._configuration_error is not None:
            return False
        try:
            _require_olmoe_cpu_kernel(self.preferred_kernel)
        except ProviderConfigurationError:
            return False
        root = Path(self.model_path) if self.model_path else None
        manifest = Path(self.manifest_path) if self.manifest_path else None
        try:
            if root is not None:
                from .adaptive_engine.residency.nvme_storage import require_nvme_path

                require_nvme_path(root)
            shards, model_bytes = (
                _olmoe_safetensors(root) if root and root.is_dir() else ((), 0)
            )
        except (OSError, ValueError):
            return False
        configured = bool(
            root
            and root.is_dir()
            and (root / "config.json").is_file()
            and (root / "tokenizer.json").is_file()
            and shards
            and manifest
            and manifest.is_file()
        )
        if not configured:
            return False
        try:
            files = [root / "config.json", root / "tokenizer.json", manifest, *shards]
            library = (
                Path(self.native_library_path).expanduser()
                if self.native_library_path
                else None
            )
            if library is not None and library.is_file():
                files.append(library)
            index = root / "model.safetensors.index.json"
            if index.is_file():
                files.append(index)

            def current_artifact_signature():
                records = []
                for path in files:
                    info = path.stat()
                    records.append(
                        (
                            str(path),
                            info.st_size,
                            info.st_mtime_ns,
                            info.st_ctime_ns,
                            info.st_ino,
                        )
                    )
                return (
                    (
                        "policy",
                        self.native_library_path,
                        self.context_tokens,
                        int(self.cache_gb * 1024**3),
                    ),
                    *records,
                )

            signature = current_artifact_signature()
            with self._lock:
                if signature != self._artifact_signature:
                    from .adaptive_engine.experts.expert_packing import _scan_directory
                    from .adaptive_engine.experts.expert_runtime import (
                        SparseExpertManifest,
                    )
                    from .adaptive_engine.families.olmoe.olmoe import (
                        OlmoeConfig,
                        validate_olmoe_tensors,
                        olmoe_metadata_fingerprint,
                    )

                    self._artifact_ready = False
                    self._artifact_signature = signature
                    validate_olmoe_tensors(
                        OlmoeConfig.read(root), _scan_directory(root)
                    )
                    parsed = SparseExpertManifest.read(manifest)
                    if (
                        parsed.architecture != "olmoe"
                        or parsed.fingerprint != olmoe_metadata_fingerprint(root)
                    ):
                        return False
                    formats = {layer.dtype for layer in parsed.layers}
                    if len(formats) != 1:
                        return False
                    try:
                        route_metadata = self._manifest_route_metadata(parsed)
                        if route_metadata.get("execution_backend") == "unavailable":
                            return False
                    except ValueError:
                        return False
                    expected_kernel = _olmoe_default_kernel_for_format(
                        next(iter(formats))
                    )
                    if self.preferred_kernel not in (None, expected_kernel):
                        return False
                    _require_olmoe_cpu_kernel(expected_kernel)
                    if current_artifact_signature() != signature:
                        self._artifact_signature = None
                        return False
                    self.preferred_kernel = expected_kernel
                    self._artifact_ready = True
                return self._artifact_ready
        except (
            ImportError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            ProviderConfigurationError,
        ):
            return False

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        cancelled=None,
        max_output_tokens: int | None = None,
        temperature: float = 0.0,
        stop_token_ids=(),
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int = 0,
        stop_strings=(),
    ) -> ModelResult:
        with self._admission.acquire(cancelled):
            return self._complete_admitted(
                messages,
                model=model,
                cancelled=cancelled,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                stop_token_ids=stop_token_ids,
                seed=seed,
                top_p=top_p,
                top_k=top_k,
                stop_strings=stop_strings,
            )

    def _complete_admitted(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        cancelled=None,
        max_output_tokens: int | None = None,
        temperature: float = 0.0,
        stop_token_ids=(),
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int = 0,
        stop_strings=(),
    ) -> ModelResult:
        stop_token_ids = _olmoe_stop_token_ids(stop_token_ids)
        stop_strings = _olmoe_stop_strings(stop_strings)
        request_sampling = provider_request_options(messages)
        top_p = request_sampling.get("top_p", 1.0) if top_p is None else top_p
        top_k = request_sampling.get("top_k", 0) if top_k is None else top_k
        if not self.available():
            raise ProviderUnavailableError(
                "Configure OPENAGENT_OLMOE_MODEL_DIR and OPENAGENT_OLMOE_MANIFEST with completed local artifacts."
            )
        prompt = _olmoe_prompt(messages)
        token_limit = self._request_output_limit(max_output_tokens)
        started = time.perf_counter()
        with self._generation_lock:
            cancelled = _generation_cancel(self, cancelled)
            # The state lock covers loading only: status reads and a timed-out
            # close must not wait for the whole generation.
            with self._lock:
                runtime = self._load()
            from .adaptive_engine.families.olmoe.olmoe_leased_cpu_decoder import (
                NativeLeasedOlmoeCPUDecoder,
            )

            if isinstance(runtime, NativeLeasedOlmoeCPUDecoder):
                prompt_ids = runtime.encode(prompt)
                content = runtime.decode(
                    runtime.generate_ids(
                        prompt_ids,
                        max_tokens=token_limit,
                        temperature=temperature,
                        cancelled=cancelled,
                        stop_token_ids=stop_token_ids,
                        seed=seed,
                        top_p=top_p,
                        top_k=top_k,
                    )
                )
            else:
                prompt_ids = runtime.encode(prompt)
                if len(prompt_ids) + token_limit > runtime.context_tokens:
                    raise ProviderConfigurationError(
                        "OLMoE prompt and output exceed configured context"
                    )
                content = runtime.decode(
                    runtime.generate_ids(
                        prompt_ids,
                        max_tokens=token_limit,
                        temperature=temperature,
                        cancelled=cancelled,
                        stop_token_ids=stop_token_ids,
                        seed=seed,
                        top_p=top_p,
                        top_k=top_k,
                    )
                )
            content = _trim_at_stop_string(content, stop_strings)
            status = runtime.status()
        if not content.strip():
            raise ProviderUnavailableError("OLMoE completed without producing text.")
        return ModelResult(
            self.id,
            model or self.default_model,
            content,
            {
                "network": False,
                "offline": True,
                "engine": status.get("backend", "openagent-olmoe-cpu"),
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "runtime": status,
            },
        )

    def close(self) -> None:
        def close_runtime() -> None:
            runtime = self._runtime
            if runtime is not None:
                runtime.close()
                self._runtime = None

        _close_after_generation(self, close_runtime)

    def _request_output_limit(self, requested: int | None) -> int:
        if requested is None:
            return self.max_output_tokens
        if type(requested) is not int or requested <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        return min(self.max_output_tokens, requested)

    def stream_complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        cancelled=None,
        max_output_tokens: int | None = None,
        temperature: float = 0.0,
        stop_token_ids=(),
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int = 0,
        stop_strings=(),
    ) -> Iterator[StreamChunk]:
        with self._admission.acquire(cancelled):
            yield from self._stream_complete_admitted(
                messages,
                model=model,
                cancelled=cancelled,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                stop_token_ids=stop_token_ids,
                seed=seed,
                top_p=top_p,
                top_k=top_k,
                stop_strings=stop_strings,
            )

    def _stream_complete_admitted(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        cancelled=None,
        max_output_tokens: int | None = None,
        temperature: float = 0.0,
        stop_token_ids=(),
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int = 0,
        stop_strings=(),
    ) -> Iterator[StreamChunk]:
        stop_token_ids = _olmoe_stop_token_ids(stop_token_ids)
        stop_strings = _olmoe_stop_strings(stop_strings)
        request_sampling = provider_request_options(messages)
        top_p = request_sampling.get("top_p", 1.0) if top_p is None else top_p
        top_k = request_sampling.get("top_k", 0) if top_k is None else top_k
        if not self.available():
            raise ProviderUnavailableError(
                "Configure OPENAGENT_OLMOE_MODEL_DIR and OPENAGENT_OLMOE_MANIFEST with completed local artifacts."
            )
        prompt = _olmoe_prompt(messages)
        token_limit = self._request_output_limit(max_output_tokens)
        name = model or self.default_model
        started = time.perf_counter()
        with self._generation_lock:
            cancelled = _generation_cancel(self, cancelled)
            with self._lock:
                runtime = self._load()
            from .adaptive_engine.families.olmoe.olmoe_leased_cpu_decoder import (
                NativeLeasedOlmoeCPUDecoder,
            )

            prompt_ids = runtime.encode(prompt)
            output_ids: list[int] = []
            decoded_text = ""
            stop_filter = _StopStringFilter(stop_strings)
            first_token_ms: float | None = None
            if isinstance(runtime, NativeLeasedOlmoeCPUDecoder):
                iterator = runtime.generate_id_stream(
                    prompt_ids,
                    max_tokens=token_limit,
                    temperature=temperature,
                    cancelled=cancelled,
                    stop_token_ids=stop_token_ids,
                    seed=seed,
                    top_p=top_p,
                    top_k=top_k,
                )
            else:
                iterator = runtime.generate_id_stream(
                    prompt_ids,
                    max_tokens=token_limit,
                    temperature=temperature,
                    cancelled=cancelled,
                    stop_token_ids=stop_token_ids,
                    seed=seed,
                    top_p=top_p,
                    top_k=top_k,
                )
            primary: BaseException | None = None
            try:
                for token in iterator:
                    output_ids.append(int(token))
                    decoded = runtime.decode(output_ids)
                    if "\ufffd" in decoded:
                        continue
                    delta = decoded[len(decoded_text) :]
                    decoded_text = decoded
                    if delta:
                        delta, stopped = stop_filter.push(delta)
                        if first_token_ms is None:
                            if delta:
                                first_token_ms = (time.perf_counter() - started) * 1000
                        if delta:
                            yield StreamChunk(
                                self.id,
                                name,
                                delta,
                                False,
                                {"network": False, "offline": True},
                            )
                        if stopped:
                            break
                final_text = runtime.decode(output_ids)
                final_delta = final_text[len(decoded_text) :]
                if final_delta:
                    final_delta, stopped = stop_filter.push(final_delta)
                    if stopped:
                        final_delta = ""
                else:
                    stopped = False
                if not stopped:
                    final_delta += stop_filter.finish()
                if final_delta:
                    if first_token_ms is None:
                        first_token_ms = (time.perf_counter() - started) * 1000
                    yield StreamChunk(
                        self.id,
                        name,
                        final_delta,
                        False,
                        {"network": False, "offline": True},
                    )
            except BaseException as exc:
                primary = exc
                raise
            finally:
                _release_stream(iterator, primary, "OLMoE generation")
            if cancelled is not None and cancelled():
                raise InterruptedError("OLMoE generation was cancelled")
            status = runtime.status()
        if (
            not decoded_text.strip()
            or not (
                decoded_text
                if not stop_strings
                else _trim_at_stop_string(decoded_text, stop_strings)
            ).strip()
        ):
            raise ProviderUnavailableError("OLMoE completed without producing text.")
        yield StreamChunk(
            self.id,
            name,
            "",
            True,
            {
                "network": False,
                "offline": True,
                "engine": status.get("backend", "openagent-olmoe-cpu"),
                "prompt_tokens": len(prompt_ids),
                "output_tokens": len(output_ids),
                "first_token_ms": round(first_token_ms, 3)
                if first_token_ms is not None
                else None,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "runtime": status,
            },
        )

    def _load(self):
        if self._runtime is None:
            if self.weight_storage != "file-backed":
                raise ProviderConfigurationError(
                    "OLMoE serving requires file-backed weights"
                )
            if self._configuration_error is not None:
                raise ProviderConfigurationError(
                    "OLMoE direct provider configuration is invalid: "
                    + self._configuration_error
                )
            _require_olmoe_cpu_kernel(self.preferred_kernel)
            root = Path(self.model_path).resolve(strict=True)
            _, model_bytes = _olmoe_safetensors(root)
            from .adaptive_engine import OlmoeModel

            from .adaptive_engine.experts.expert_runtime import SparseExpertManifest
            from .adaptive_engine.families.olmoe.olmoe import (
                OlmoeConfig,
                olmoe_metadata_fingerprint,
            )

            manifest = SparseExpertManifest.read(self.manifest_path)
            if (
                manifest.architecture != "olmoe"
                or manifest.fingerprint != olmoe_metadata_fingerprint(root)
            ):
                raise ProviderConfigurationError(
                    "OLMoE manifest does not match the configured checkpoint"
                )
            config = OlmoeConfig.read(root)
            formats = {layer.dtype for layer in manifest.layers}
            if len(formats) != 1:
                raise ProviderConfigurationError(
                    "OLMoE direct provider requires one homogeneous persisted expert format"
                )
            expected_kernel = _olmoe_default_kernel_for_format(next(iter(formats)))
            if self.preferred_kernel is None:
                self.preferred_kernel = expected_kernel
            _require_olmoe_cpu_kernel(self.preferred_kernel)
            if self.preferred_kernel != expected_kernel:
                raise ProviderConfigurationError(
                    "OLMoE gateway kernel must match the persisted-format CPU mapping"
                )
            from .adaptive_engine.families.olmoe.olmoe_leased_cpu_decoder import (
                C_LEASED_CPU_FORMATS,
                olmoe_cpu_format_route,
                olmoe_numba_backend,
                olmoe_resident_working_set_bytes,
            )

            resident_working_set = olmoe_resident_working_set_bytes(
                config,
                context_tokens=self.context_tokens,
                expert_cache_bytes=int(self.cache_gb * 1024**3),
            )
            execution_route = olmoe_cpu_format_route(
                next(iter(formats)),
                model_bytes=model_bytes,
                resident_limit_bytes=_OLMOE_DIRECT_RESIDENT_WORKING_SET_BYTES,
                resident_working_set_bytes=resident_working_set,
            )
            backend = None
            if self.weight_storage == "file-backed":
                try:
                    backend = olmoe_numba_backend(next(iter(formats)))
                except (ImportError, ValueError) as exc:
                    native_library = (
                        Path(self.native_library_path).expanduser()
                        if self.native_library_path
                        else None
                    )
                    persisted_format = next(iter(formats))
                    if (
                        persisted_format not in C_LEASED_CPU_FORMATS
                        or native_library is None
                        or not native_library.is_file()
                    ):
                        raise ProviderConfigurationError(str(exc)) from exc
                    execution_route = "native-leased-cpu"
                else:
                    if not backend.info().available:
                        raise ProviderConfigurationError(
                            f"OLMoE CPU consumer for {next(iter(formats))!r} is unavailable."
                        )
                    execution_route = "file-backed-cpu"
            if execution_route in ("numba-cpu", "file-backed-cpu"):
                if backend is None:
                    try:
                        backend = olmoe_numba_backend(next(iter(formats)))
                    except (ImportError, ValueError) as exc:
                        persisted_format = next(iter(formats))
                        native_library = (
                            Path(self.native_library_path).expanduser()
                            if self.native_library_path
                            else None
                        )
                        if (
                            persisted_format not in C_LEASED_CPU_FORMATS
                            or native_library is None
                            or not native_library.is_file()
                        ):
                            raise ProviderConfigurationError(str(exc)) from exc
                        execution_route = "native-leased-cpu"
                if (
                    execution_route in ("numba-cpu", "file-backed-cpu")
                    and not backend.info().available
                ):
                    raise ProviderConfigurationError(
                        f"OLMoE CPU consumer for {next(iter(formats))!r} is unavailable."
                    )
            if execution_route == "native-leased-cpu":
                native_library = (
                    Path(self.native_library_path).expanduser()
                    if self.native_library_path
                    else None
                )
                if native_library is None or not native_library.is_file():
                    raise ProviderConfigurationError(
                        "OLMoE requires the native leased CPU route, but its configured library is not a regular file."
                    )
                from .adaptive_engine.families.olmoe.olmoe_leased_cpu_decoder import (
                    NativeLeasedOlmoeCPUDecoder,
                )

                self._runtime = NativeLeasedOlmoeCPUDecoder(
                    root,
                    self.manifest_path,
                    self.native_library_path,
                    expert_cache_bytes=int(self.cache_gb * 1024**3),
                    context_tokens=self.context_tokens,
                    storage_roots=self.storage_roots,
                    max_resident_bytes=self.native_max_resident_bytes,
                    max_edge_resident_bytes=self.native_max_edge_resident_bytes,
                    max_transfer_bytes=self.native_max_transfer_bytes,
                    max_staging_bytes=self.native_max_staging_bytes,
                    max_conversion_bytes=self.native_max_conversion_bytes,
                )
                return self._runtime

            from .adaptive_engine import ExpertKernelRegistry
            from .adaptive_engine.families.olmoe.olmoe_leased_cpu_decoder import (
                olmoe_numba_backend,
            )

            backend = olmoe_numba_backend(next(iter(formats)))
            info = backend.info()
            expected_name = self.preferred_kernel
            if not info.available or info.name != expected_name:
                raise ProviderConfigurationError(
                    info.unavailable_reason
                    or f"CPU backend identity mismatch: {info.name}"
                )
            kernels = ExpertKernelRegistry([backend])
            self._runtime = OlmoeModel(
                self.model_path,
                self.manifest_path,
                expert_cache_bytes=int(self.cache_gb * 1024**3),
                # The 50,304 x 2,048 embedding requires about 1.24 GiB of
                # bounded decode workspace (12 bytes per source element).
                max_matrix_decode_bytes=_OLMOE_DIRECT_RESIDENT_WORKING_SET_BYTES,
                weight_storage=self.weight_storage,
                context_tokens=self.context_tokens,
                io_mode=self.io_mode,
                prefetch_workers=self.prefetch_workers,
                prefetch_depth=self.prefetch_depth,
                storage_roots=self.storage_roots,
                kernels=kernels,
                preferred_kernel=self.preferred_kernel,
            )
        return self._runtime


class OpenAICompatibleProvider(BaseProvider):
    id = "openai-compatible"
    label = "OpenAI Compatible"
    local = False
    network = True
    privacy_warning = "External provider. Prompts may leave user infrastructure."
    # The request field this API family uses for the output token limit.
    output_limit_field = "max_tokens"

    def _output_limit(self, max_output_tokens: int | None) -> dict[str, int]:
        """The one place the caller's output limit becomes a provider request field."""
        return {self.output_limit_field: _clamped_output_limit(max_output_tokens)}

    def __init__(self) -> None:
        self.base_url = os.environ.get("OPENAGENT_OPENAI_BASE_URL", "").rstrip("/")
        self.api_key = os.environ.get("OPENAGENT_OPENAI_API_KEY", "")
        self.default_model = os.environ.get("OPENAGENT_OPENAI_MODEL", "gpt-4o-mini")
        self.default_embedding_model = os.environ.get(
            "OPENAGENT_OPENAI_EMBED_MODEL",
            "text-embedding-3-small",
        )

    def available(self) -> bool:
        return bool(self.base_url and self.api_key)

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_output_tokens: int | None = None,
    ) -> ModelResult:
        self.require_configured()
        selected_model = self._selected_model(model)
        response = post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": selected_model,
                "messages": messages,
                "stream": False,
                **self._output_limit(max_output_tokens),
            },
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        return ModelResult(
            provider=self.id,
            model=selected_model,
            content=chat_completion_content(response),
            metadata={
                "base_url": _public_base_url(self.base_url),
                "network": True,
                "external": True,
            },
        )

    def complete_vision(
        self,
        messages: list[dict[str, str]],
        image: bytes,
        *,
        media_type: str,
        model: str | None = None,
        max_output_tokens: int | None = None,
    ) -> ModelResult:
        self.require_configured()
        selected_model = self._selected_model(model)
        vision_messages = _openai_vision_messages(messages, image, media_type)
        payload: dict[str, Any] = {
            "model": selected_model,
            "messages": vision_messages,
            "stream": False,
            **self._output_limit(max_output_tokens),
        }
        response = post_json(
            f"{self.base_url}/chat/completions",
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        content = chat_completion_content(response)
        if not content:
            raise ProviderUnavailableError(
                f"OpenAI-compatible model '{selected_model}' returned no vision response. Confirm that the endpoint and model support image_url content."
            )
        return ModelResult(
            provider=self.id,
            model=selected_model,
            content=content,
            metadata={
                "base_url": _public_base_url(self.base_url),
                "network": True,
                "external": True,
                "modality": "vision",
                "media_type": media_type,
                "image_transport": "openai-image-url",
            },
        )

    def stream_complete_vision(
        self,
        messages: list[dict[str, str]],
        image: bytes,
        *,
        media_type: str,
        model: str | None = None,
        max_output_tokens: int | None = None,
        cancelled=None,
    ) -> Iterator[StreamChunk]:
        self.require_configured()
        selected_model = self._selected_model(model)
        payload: dict[str, Any] = {
            "model": selected_model,
            "messages": _openai_vision_messages(messages, image, media_type),
            "stream": True,
            **self._output_limit(max_output_tokens),
        }
        response = stream_sse_json(
            f"{self.base_url}/chat/completions",
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            cancelled=cancelled,
        )
        primary: BaseException | None = None
        done_seen = False
        try:
            for item in response:
                done = item.get("done") is True
                done_seen = done_seen or done
                yield StreamChunk(
                    provider=self.id,
                    model=selected_model,
                    content=delta_content(item),
                    done=done,
                    metadata={
                        "base_url": _public_base_url(self.base_url),
                        "network": True,
                        "external": True,
                        "modality": "vision",
                        "media_type": media_type,
                        "image_transport": "openai-image-url",
                    },
                )
                if done:
                    break
            if not done_seen:
                raise ProviderUnavailableError(
                    "OpenAI-compatible vision stream ended without a terminal event"
                )
        except BaseException as exc:
            primary = exc
            raise
        finally:
            _release_stream(response, primary, "OpenAI-compatible vision stream")

    def stream_complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_output_tokens: int | None = None,
        cancelled=None,
    ) -> Iterator[StreamChunk]:
        self.require_configured()
        selected_model = self._selected_model(model)
        response = stream_sse_json(
            f"{self.base_url}/chat/completions",
            {
                "model": selected_model,
                "messages": messages,
                "stream": True,
                **self._output_limit(max_output_tokens),
            },
            headers={"Authorization": f"Bearer {self.api_key}"},
            cancelled=cancelled,
        )
        primary: BaseException | None = None
        try:
            for item in response:
                yield StreamChunk(
                    provider=self.id,
                    model=selected_model,
                    content=delta_content(item),
                    done=item.get("done") is True,
                    metadata={
                        "base_url": _public_base_url(self.base_url),
                        "network": True,
                        "external": True,
                    },
                )
        except BaseException as exc:
            primary = exc
            raise
        finally:
            _release_stream(response, primary, "OpenAI-compatible stream")

    def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> EmbeddingResult:
        self.require_configured()
        selected_model = model or self.default_embedding_model
        response = post_json(
            f"{self.base_url}/embeddings",
            {"model": selected_model, "input": texts},
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        embeddings = _openai_embedding_vectors(response.get("data", []))
        dimensions = len(embeddings[0]) if embeddings else 0
        return EmbeddingResult(
            provider=self.id,
            model=selected_model,
            embeddings=embeddings,
            dimensions=dimensions,
            metadata={
                "base_url": _public_base_url(self.base_url),
                "network": True,
                "external": True,
            },
        )

    def require_configured(self) -> None:
        if not self.available():
            raise ProviderConfigurationError(
                "OPENAGENT_OPENAI_BASE_URL and OPENAGENT_OPENAI_API_KEY are required."
            )


class ConfiguredOpenAICompatibleProvider(OpenAICompatibleProvider):
    """A named provider using the OpenAI-compatible chat and embedding API."""

    def __init__(
        self,
        *,
        provider_id: str,
        label: str,
        environment_prefix: str,
        default_base_url: str,
        default_model: str,
    ) -> None:
        self.id = provider_id
        self.label = label
        self.environment_prefix = environment_prefix
        self.base_url = os.environ.get(
            f"{environment_prefix}_BASE_URL", default_base_url
        ).rstrip("/")
        self.api_key = os.environ.get(f"{environment_prefix}_API_KEY", "")
        self.default_model = os.environ.get(
            f"{environment_prefix}_MODEL", default_model
        )
        self.default_embedding_model = os.environ.get(
            f"{environment_prefix}_EMBED_MODEL", ""
        )

    def embed(self, texts: list[str], *, model: str | None = None) -> EmbeddingResult:
        if not (model or self.default_embedding_model):
            raise ProviderConfigurationError(
                f"{self.environment_prefix}_EMBED_MODEL is required because {self.label} embedding defaults are not assumed."
            )
        return super().embed(texts, model=model or self.default_embedding_model)

    def require_configured(self) -> None:
        if not self.available():
            raise ProviderConfigurationError(
                f"{self.environment_prefix}_API_KEY is required for provider '{self.id}'."
            )


COMPATIBLE_PROVIDER_SPECS = (
    (
        "deepseek",
        "DeepSeek",
        "OPENAGENT_DEEPSEEK",
        "https://api.deepseek.com/v1",
        "deepseek-chat",
    ),
    (
        "mistral",
        "Mistral",
        "OPENAGENT_MISTRAL",
        "https://api.mistral.ai/v1",
        "mistral-small-latest",
    ),
    (
        "groq",
        "Groq",
        "OPENAGENT_GROQ",
        "https://api.groq.com/openai/v1",
        "llama-3.3-70b-versatile",
    ),
    (
        "together",
        "Together AI",
        "OPENAGENT_TOGETHER",
        "https://api.together.xyz/v1",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    ),
    (
        "openrouter",
        "OpenRouter",
        "OPENAGENT_OPENROUTER",
        "https://openrouter.ai/api/v1",
        "openai/gpt-4o-mini",
    ),
    ("xai", "xAI", "OPENAGENT_XAI", "https://api.x.ai/v1", "grok-2-latest"),
    (
        "fireworks",
        "Fireworks AI",
        "OPENAGENT_FIREWORKS",
        "https://api.fireworks.ai/inference/v1",
        "accounts/fireworks/models/llama-v3p1-8b-instruct",
    ),
    (
        "perplexity",
        "Perplexity",
        "OPENAGENT_PERPLEXITY",
        "https://api.perplexity.ai",
        "sonar",
    ),
    (
        "qwen",
        "Qwen",
        "OPENAGENT_QWEN",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "qwen-plus",
    ),
)


class ModelGateway:
    def __init__(self, *, direct_hardware: Any = None) -> None:
        from .adaptive_engine.families.qwen35.qwen35_dense_cpu_provider import (
            Qwen35DenseCPUProvider,
        )

        self.providers: dict[str, ModelProvider] = {
            "local": LocalProvider(),
            "openvino-direct": OpenVINODirectProvider(direct_hardware),
            "olmoe-direct": OlmoeDirectProvider(direct_hardware),
            "qwen3moe-direct": Qwen3MoeDirectProvider(),
            "qwen35-dense-direct": Qwen35DenseCPUProvider(),
            "ollama": OllamaProvider(),
            "llamacpp": LlamaCppProvider(),
            "openai-compatible": OpenAICompatibleProvider(),
        }
        self.providers.update(
            {
                provider_id: ConfiguredOpenAICompatibleProvider(
                    provider_id=provider_id,
                    label=label,
                    environment_prefix=environment_prefix,
                    default_base_url=base_url,
                    default_model=default_model,
                )
                for provider_id, label, environment_prefix, base_url, default_model in COMPATIBLE_PROVIDER_SPECS
            }
        )
        if os.environ.get("OPENAGENT_HF_MOE_MODEL_DIR"):
            from .adaptive_engine.hf_moe_provider import HFMoeProvider

            self.providers["hf-moe-direct"] = HFMoeProvider()
        if os.environ.get("OPENAGENT_NATIVE_PUBLISHER_CONFIG"):
            from .adaptive_engine.publisher_loading.publisher_provider import (
                NativePublisherProvider,
            )

            self.providers["native-publisher"] = NativePublisherProvider()
        self.routing_policy = (
            os.environ.get("OPENAGENT_MODEL_ROUTING", "local-first").strip()
            or "local-first"
        )
        # Older desktop launches set cpu-baseline, which silently forced every
        # Auto request onto the tiny OpenVINO bundle. Keep old installations
        # working, but interpret that legacy value as the normal local CPU route.
        if self.routing_policy == "cpu-baseline":
            self.routing_policy = "local-first"
            os.environ["OPENAGENT_MODEL_ROUTING"] = self.routing_policy
        self.fallback_policy = os.environ.get("OPENAGENT_MODEL_FALLBACK", "local")
        self.inference = AdaptiveCPUInferenceEngine()
        from .adaptive_engine.residency.nvme_residency import IdleWorkingSetTrimmer

        self._idle_trimmer = IdleWorkingSetTrimmer()

    def _begin_local_model_activity(self, provider: object):
        """Keep local model pages warm through the configured idle grace period."""
        if not bool(getattr(provider, "local", False)):
            return lambda: None
        self._idle_trimmer.begin()
        finished = False

        def finish() -> dict[str, Any] | None:
            nonlocal finished
            if finished:
                return None
            finished = True
            try:
                return self._idle_trimmer.end()
            except Exception:
                return {"scheduled": False, "trimmed": False}

        return finish

    def specs(self) -> list[dict[str, Any]]:
        specs = []
        for provider in self.providers.values():
            spec = {
                "id": provider.id,
                "label": provider.label,
                "local": provider.local,
                "network": provider.network,
                "available": provider.available(),
                "supports_streaming": callable(
                    getattr(type(provider), "stream_complete", None)
                )
                and getattr(type(provider), "stream_complete", None)
                is not BaseProvider.stream_complete,
                "default_model": provider.default_model,
                "smooth_runtime": smooth_runtime_profile(task="chat").to_dict(),
                "privacy_warning": provider.privacy_warning,
            }
            if isinstance(provider, OllamaProvider):
                installed = provider.installed_models()
                spec.update(
                    {
                        "installed_models": installed,
                        "selected_model": provider.resolve_model(None)
                        if installed
                        else provider.default_model,
                        "default_model_ready": any(
                            model_name_matches(provider.default_model, name)
                            for name in installed
                        ),
                    }
                )
            if isinstance(provider, (OllamaProvider, LlamaCppProvider)):
                spec["storage_admission"] = provider.storage_admission_status()
            if provider.id == "native-publisher":
                spec["vision_configured"] = provider.supports_vision()
            specs.append(spec)
        return [
            {
                "id": "auto",
                "label": "Auto Route",
                "local": True,
                "network": False,
                "available": True,
                "default_model": "policy-selected",
                "smooth_runtime": smooth_runtime_profile(task="chat").to_dict(),
                "privacy_warning": "Routes by policy. Default policy prefers local model servers, then the offline fallback.",
            },
            *specs,
        ]

    def policies(self) -> dict[str, Any]:
        external_providers = [
            provider_id
            for provider_id, provider in self.providers.items()
            if not provider.local
        ]
        local_direct = [
            provider_id
            for provider_id in (
                "hf-moe-direct",
                "qwen3moe-direct",
                "qwen35-dense-direct",
            )
            if provider_id in self.providers
        ]
        return {
            "routing_policy": self.routing_policy,
            "fallback_policy": self.fallback_policy,
            "routes": {
                # Prefer configured local model servers. Direct CPU bundles are
                # still available when a server is absent or the user selects one.
                "local-first": [
                    "ollama",
                    "llamacpp",
                    "openvino-direct",
                    "olmoe-direct",
                    *local_direct,
                    "local",
                ],
                "local-server-first": [
                    "ollama",
                    "llamacpp",
                    "openvino-direct",
                    "olmoe-direct",
                    *local_direct,
                    "local",
                ],
                "openvino-only": ["openvino-direct"],
                "offline": ["local"],
                **(
                    {"native-publisher": ["native-publisher"]}
                    if "native-publisher" in self.providers
                    else {}
                ),
                "cloud-allowed": [
                    *external_providers,
                    "openvino-direct",
                    "olmoe-direct",
                    *local_direct,
                    "ollama",
                    "llamacpp",
                    "local",
                ],
            },
            "fallbacks": {
                "none": [],
                "local": ["local"],
            },
            "smooth_runtime": smooth_runtime_profile(task="chat").to_dict(),
            "runtime_settings": runtime_settings_snapshot(),
        }

    def apply_runtime_settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        timeout = str(settings.get("model_timeout_seconds", "")).strip()
        if timeout:
            try:
                finite = math.isfinite(float(timeout))
            except ValueError:
                finite = False
            if not finite:
                raise ValueError("model_timeout_seconds must be a number of seconds")
        if "openvino_device" in settings:
            OpenVINODirectProvider._require_cpu_device(
                str(settings.get("openvino_device", ""))
            )
        if str(settings.get("openvino_model_dir", "")).strip():
            admit_cpu_openvino_bundle(
                Path(str(settings["openvino_model_dir"])),
                model_identity="qwen2.5-1.5b-instruct",
            )
        mapping = {
            "ollama_url": "OPENAGENT_OLLAMA_URL",
            "ollama_model": "OPENAGENT_OLLAMA_MODEL",
            "llamacpp_url": "OPENAGENT_LLAMACPP_URL",
            "llamacpp_model": "OPENAGENT_LLAMACPP_MODEL",
            "chat_model": "OPENAGENT_SMOOTH_CHAT_MODEL",
            "code_model": "OPENAGENT_SMOOTH_CODE_MODEL",
            "research_model": "OPENAGENT_SMOOTH_RESEARCH_MODEL",
            "voice_model": "OPENAGENT_SMOOTH_VOICE_ENGINE",
            "quantization_mode": "OPENAGENT_QUANTIZATION_MODE",
            "target_ram_gb": "OPENAGENT_TOTAL_RAM_GB",
            "model_timeout_seconds": "OPENAGENT_MODEL_TIMEOUT_SECONDS",
            "openvino_model_dir": "OPENAGENT_OPENVINO_MODEL_DIR",
            "openvino_device": "OPENAGENT_OPENVINO_DEVICE",
            "openvino_model_id": "OPENAGENT_OPENVINO_MODEL_ID",
            "olmoe_model_dir": "OPENAGENT_OLMOE_MODEL_DIR",
            "olmoe_manifest": "OPENAGENT_OLMOE_MANIFEST",
            "olmoe_native_library": "OPENAGENT_OLMOE_NATIVE_LIBRARY",
            "olmoe_expert_cache_gb": "OPENAGENT_OLMOE_EXPERT_CACHE_GB",
            "olmoe_context": "OPENAGENT_OLMOE_CONTEXT",
            "olmoe_native_max_resident_bytes": "OPENAGENT_OLMOE_NATIVE_MAX_RESIDENT_BYTES",
            "olmoe_native_max_edge_resident_bytes": "OPENAGENT_OLMOE_NATIVE_MAX_EDGE_RESIDENT_BYTES",
            "olmoe_native_max_transfer_bytes": "OPENAGENT_OLMOE_NATIVE_MAX_TRANSFER_BYTES",
            "olmoe_native_max_staging_bytes": "OPENAGENT_OLMOE_NATIVE_MAX_STAGING_BYTES",
            "olmoe_native_max_conversion_bytes": "OPENAGENT_OLMOE_NATIVE_MAX_CONVERSION_BYTES",
            "olmoe_weight_storage": "OPENAGENT_OLMOE_WEIGHT_STORAGE",
            "olmoe_io_mode": "OPENAGENT_OLMOE_IO_MODE",
            "olmoe_prefetch_workers": "OPENAGENT_OLMOE_PREFETCH_WORKERS",
            "olmoe_prefetch_depth": "OPENAGENT_OLMOE_PREFETCH_DEPTH",
            "olmoe_storage_roots": "OPENAGENT_OLMOE_STORAGE_ROOTS",
            "olmoe_kernel": "OPENAGENT_OLMOE_KERNEL",
            "olmoe_accelerator_cache_gb": "OPENAGENT_OLMOE_ACCELERATOR_CACHE_GB",
            "qwen3moe_gguf": "OPENAGENT_QWEN3MOE_GGUF",
            "qwen3moe_expert_cache_gb": "OPENAGENT_QWEN3MOE_EXPERT_CACHE_GB",
            "qwen3moe_context": "OPENAGENT_QWEN3MOE_CONTEXT",
            "qwen3moe_io_mode": "OPENAGENT_QWEN3MOE_IO_MODE",
            "qwen3moe_weight_storage": "OPENAGENT_QWEN3MOE_WEIGHT_STORAGE",
        }
        native_budget_keys = {
            "olmoe_native_max_resident_bytes": "OPENAGENT_OLMOE_NATIVE_MAX_RESIDENT_BYTES",
            "olmoe_native_max_edge_resident_bytes": "OPENAGENT_OLMOE_NATIVE_MAX_EDGE_RESIDENT_BYTES",
            "olmoe_native_max_transfer_bytes": "OPENAGENT_OLMOE_NATIVE_MAX_TRANSFER_BYTES",
            "olmoe_native_max_staging_bytes": "OPENAGENT_OLMOE_NATIVE_MAX_STAGING_BYTES",
            "olmoe_native_max_conversion_bytes": "OPENAGENT_OLMOE_NATIVE_MAX_CONVERSION_BYTES",
        }
        parsed_native_budgets: dict[str, int] = {}
        native_budget_limits = {
            "olmoe_native_max_resident_bytes": 8 * 1024**3,
            "olmoe_native_max_edge_resident_bytes": 2 * 1024**3,
            "olmoe_native_max_transfer_bytes": 1024**3,
            "olmoe_native_max_staging_bytes": 2 * 1024**3,
            "olmoe_native_max_conversion_bytes": 2 * 1024**3,
        }
        for key, env_key in native_budget_keys.items():
            if str(settings.get(key, "")).strip():
                parsed = _olmoe_positive_budget(str(settings[key]), env_key)
                if parsed > native_budget_limits[key]:
                    raise ValueError(
                        f"{env_key} exceeds the CPU-only admission ceiling"
                    )
                parsed_native_budgets[key] = parsed
        for key in ("olmoe_model_dir", "olmoe_manifest", "olmoe_native_library"):
            if str(settings.get(key, "")).strip():
                _olmoe_nonempty_path(str(settings[key]), key)
        parsed_olmoe_context = None
        if str(settings.get("olmoe_context", "")).strip():
            parsed_olmoe_context = _olmoe_positive_budget(
                str(settings["olmoe_context"]), "OPENAGENT_OLMOE_CONTEXT"
            )
            if parsed_olmoe_context > 32768:
                raise ValueError(
                    "OPENAGENT_OLMOE_CONTEXT exceeds the CPU-only context ceiling"
                )
        parsed_weight_storage = None
        if str(settings.get("olmoe_weight_storage", "")).strip():
            parsed_weight_storage = (
                str(settings["olmoe_weight_storage"]).strip().lower()
            )
            if parsed_weight_storage != "file-backed":
                raise ValueError("olmoe_weight_storage must be file-backed")
            mapping.pop("olmoe_weight_storage", None)
        parsed_cache_gb = None
        if str(settings.get("olmoe_expert_cache_gb", "")).strip():
            if isinstance(settings["olmoe_expert_cache_gb"], bool):
                raise ValueError(
                    "olmoe_expert_cache_gb must be a finite number, not a boolean"
                )
            parsed_cache_gb = float(settings["olmoe_expert_cache_gb"])
            if not math.isfinite(parsed_cache_gb) or not 0.25 <= parsed_cache_gb <= 8.0:
                raise ValueError(
                    "olmoe_expert_cache_gb must be finite and in [0.25, 8]"
                )
        parsed_storage_roots = None
        if "olmoe_storage_roots" in settings:
            parsed_storage_roots = _olmoe_storage_roots(
                str(settings.get("olmoe_storage_roots", ""))
            )
            mapping.pop("olmoe_storage_roots", None)
        parsed_io_mode = None
        if str(settings.get("olmoe_io_mode", "")).strip():
            parsed_io_mode = str(settings["olmoe_io_mode"]).strip().lower()
            if parsed_io_mode not in {"buffered", "mmap", "direct", "uring"}:
                raise ValueError(
                    "olmoe_io_mode must be buffered, mmap, direct or uring"
                )
            mapping.pop("olmoe_io_mode", None)
        parsed_prefetch_workers = None
        if str(settings.get("olmoe_prefetch_workers", "")).strip():
            parsed_prefetch_workers = _olmoe_positive_budget(
                str(settings["olmoe_prefetch_workers"]), "olmoe_prefetch_workers"
            )
            if parsed_prefetch_workers > 16:
                raise ValueError(
                    "olmoe_prefetch_workers exceeds the CPU-only limit of 16"
                )
            mapping.pop("olmoe_prefetch_workers", None)
        parsed_prefetch_depth = None
        if str(settings.get("olmoe_prefetch_depth", "")).strip():
            parsed_prefetch_depth = _olmoe_positive_budget(
                str(settings["olmoe_prefetch_depth"]), "olmoe_prefetch_depth"
            )
            if parsed_prefetch_depth > 1024:
                raise ValueError(
                    "olmoe_prefetch_depth exceeds the CPU-only limit of 1024"
                )
            mapping.pop("olmoe_prefetch_depth", None)
        if (
            parsed_prefetch_workers is not None
            and parsed_prefetch_depth is not None
            and parsed_prefetch_depth < parsed_prefetch_workers
        ):
            raise ValueError(
                "olmoe_prefetch_depth must be at least olmoe_prefetch_workers"
            )
        parsed_qwen3moe: dict[str, Any] = {}
        if str(settings.get("qwen3moe_gguf", "")).strip():
            parsed_qwen3moe["gguf_path"] = _olmoe_nonempty_path(
                str(settings["qwen3moe_gguf"]), "qwen3moe_gguf"
            )
            mapping.pop("qwen3moe_gguf", None)
        if str(settings.get("qwen3moe_expert_cache_gb", "")).strip():
            value = settings["qwen3moe_expert_cache_gb"]
            if isinstance(value, bool):
                raise ValueError("qwen3moe_expert_cache_gb must be a finite number")
            parsed = float(value)
            if not math.isfinite(parsed) or not 0.25 <= parsed <= 8.0:
                raise ValueError(
                    "qwen3moe_expert_cache_gb must be finite and in [0.25, 8]"
                )
            parsed_qwen3moe["cache_gb"] = parsed
            mapping.pop("qwen3moe_expert_cache_gb", None)
        if str(settings.get("qwen3moe_context", "")).strip():
            value = _olmoe_positive_budget(
                str(settings["qwen3moe_context"]), "qwen3moe_context"
            )
            if value > 8192:
                raise ValueError(
                    "qwen3moe_context exceeds the CPU-only ceiling of 8192"
                )
            parsed_qwen3moe["context_tokens"] = value
            mapping.pop("qwen3moe_context", None)
        if str(settings.get("qwen3moe_io_mode", "")).strip():
            value = str(settings["qwen3moe_io_mode"]).strip().lower()
            if value not in {"buffered", "mmap", "direct", "uring"}:
                raise ValueError(
                    "qwen3moe_io_mode must be buffered, mmap, direct or uring"
                )
            parsed_qwen3moe["io_mode"] = value
            mapping.pop("qwen3moe_io_mode", None)
        if str(settings.get("qwen3moe_weight_storage", "")).strip():
            value = str(settings["qwen3moe_weight_storage"]).strip().lower()
            if value != "file-backed":
                raise ValueError("qwen3moe_weight_storage must be file-backed")
            parsed_qwen3moe["weight_storage"] = value
            mapping.pop("qwen3moe_weight_storage", None)
        if str(settings.get("olmoe_kernel", "")).strip():
            raise ValueError(
                "olmoe_kernel is selected from the persisted format and is read-only"
            )
        if str(settings.get("olmoe_accelerator_cache_gb", "")).strip():
            raise ValueError(
                "accelerator cache settings are unsupported in CPU-only OLMoE scope"
            )
        path_updates = {
            key: (
                str(_olmoe_nonempty_path(str(settings[key]), key))
                if str(settings[key]).strip()
                else ""
            )
            for key in ("olmoe_model_dir", "olmoe_manifest", "olmoe_native_library")
            if key in settings
        }
        olmoe = self.providers.get("olmoe-direct")
        if isinstance(olmoe, OlmoeDirectProvider):
            current_workers = olmoe.prefetch_workers
            current_depth = olmoe.prefetch_depth
            current_paths = {
                "olmoe_model_dir": olmoe.model_path,
                "olmoe_manifest": olmoe.manifest_path,
                "olmoe_native_library": olmoe.native_library_path,
            }
            current_context = olmoe.context_tokens
            current_cache_gb = olmoe.cache_gb
            current_io_mode = olmoe.io_mode
            current_weight_storage = olmoe.weight_storage
            current_storage_roots = olmoe.storage_roots
            current_budgets = {
                "olmoe_native_max_resident_bytes": olmoe.native_max_resident_bytes,
                "olmoe_native_max_edge_resident_bytes": olmoe.native_max_edge_resident_bytes,
                "olmoe_native_max_transfer_bytes": olmoe.native_max_transfer_bytes,
                "olmoe_native_max_staging_bytes": olmoe.native_max_staging_bytes,
                "olmoe_native_max_conversion_bytes": olmoe.native_max_conversion_bytes,
            }
        else:
            current_workers = _olmoe_positive_budget(
                os.environ.get("OPENAGENT_OLMOE_PREFETCH_WORKERS", "2"),
                "OPENAGENT_OLMOE_PREFETCH_WORKERS",
            )
            current_depth = _olmoe_positive_budget(
                os.environ.get("OPENAGENT_OLMOE_PREFETCH_DEPTH", "8"),
                "OPENAGENT_OLMOE_PREFETCH_DEPTH",
            )
            current_paths = {
                "olmoe_model_dir": os.environ.get("OPENAGENT_OLMOE_MODEL_DIR", ""),
                "olmoe_manifest": os.environ.get("OPENAGENT_OLMOE_MANIFEST", ""),
                "olmoe_native_library": os.environ.get(
                    "OPENAGENT_OLMOE_NATIVE_LIBRARY", ""
                ),
            }
            current_context = _olmoe_positive_budget(
                os.environ.get("OPENAGENT_OLMOE_CONTEXT", "4096"),
                "OPENAGENT_OLMOE_CONTEXT",
            )
            try:
                current_cache_gb = float(
                    os.environ.get("OPENAGENT_OLMOE_EXPERT_CACHE_GB", "3")
                )
            except ValueError as exc:
                raise ValueError(
                    "existing OLMoE expert cache setting is invalid"
                ) from exc
            current_io_mode = os.environ.get("OPENAGENT_OLMOE_IO_MODE", "direct")
            current_weight_storage = (
                os.environ.get("OPENAGENT_OLMOE_WEIGHT_STORAGE", "file-backed")
                .strip()
                .lower()
            )
            current_storage_roots = _olmoe_storage_roots(
                os.environ.get("OPENAGENT_OLMOE_STORAGE_ROOTS", "")
            )
            current_budgets = {
                key: _olmoe_positive_budget(
                    os.environ.get(env_key, str(default)), env_key
                )
                for key, env_key, default in (
                    (
                        "olmoe_native_max_resident_bytes",
                        "OPENAGENT_OLMOE_NATIVE_MAX_RESIDENT_BYTES",
                        8 * 1024**3,
                    ),
                    (
                        "olmoe_native_max_edge_resident_bytes",
                        "OPENAGENT_OLMOE_NATIVE_MAX_EDGE_RESIDENT_BYTES",
                        2 * 1024**3,
                    ),
                    (
                        "olmoe_native_max_transfer_bytes",
                        "OPENAGENT_OLMOE_NATIVE_MAX_TRANSFER_BYTES",
                        1024**3,
                    ),
                    (
                        "olmoe_native_max_staging_bytes",
                        "OPENAGENT_OLMOE_NATIVE_MAX_STAGING_BYTES",
                        2 * 1024**3,
                    ),
                    (
                        "olmoe_native_max_conversion_bytes",
                        "OPENAGENT_OLMOE_NATIVE_MAX_CONVERSION_BYTES",
                        2 * 1024**3,
                    ),
                )
            }
        next_workers = (
            parsed_prefetch_workers
            if parsed_prefetch_workers is not None
            else current_workers
        )
        next_depth = (
            parsed_prefetch_depth
            if parsed_prefetch_depth is not None
            else current_depth
        )
        if next_depth < next_workers:
            raise ValueError(
                "olmoe_prefetch_depth must be at least olmoe_prefetch_workers"
            )
        olmoe_route_changed = (
            any(
                key in path_updates and path_updates[key] != current_paths[key]
                for key in current_paths
            )
            or (
                parsed_olmoe_context is not None
                and parsed_olmoe_context != current_context
            )
            or (parsed_cache_gb is not None and parsed_cache_gb != current_cache_gb)
            or (parsed_io_mode is not None and parsed_io_mode != current_io_mode)
            or (
                parsed_weight_storage is not None
                and parsed_weight_storage != current_weight_storage
            )
            or (
                parsed_prefetch_workers is not None
                and parsed_prefetch_workers != current_workers
            )
            or (
                parsed_prefetch_depth is not None
                and parsed_prefetch_depth != current_depth
            )
            or (
                parsed_storage_roots is not None
                and parsed_storage_roots != current_storage_roots
            )
            or any(
                key in parsed_native_budgets
                and parsed_native_budgets[key] != current_budgets[key]
                for key in native_budget_keys
            )
        )
        for key, value in path_updates.items():
            os.environ[mapping[key]] = value
        if parsed_olmoe_context is not None:
            os.environ["OPENAGENT_OLMOE_CONTEXT"] = str(parsed_olmoe_context)
        if parsed_cache_gb is not None:
            os.environ["OPENAGENT_OLMOE_EXPERT_CACHE_GB"] = str(parsed_cache_gb)
        if parsed_weight_storage is not None:
            os.environ["OPENAGENT_OLMOE_WEIGHT_STORAGE"] = parsed_weight_storage
        if parsed_storage_roots is not None:
            os.environ["OPENAGENT_OLMOE_STORAGE_ROOTS"] = str(
                settings.get("olmoe_storage_roots", "")
            ).strip()
        for key in (
            "olmoe_context",
            "olmoe_io_mode",
            "olmoe_prefetch_workers",
            "olmoe_prefetch_depth",
        ):
            if str(settings.get(key, "")).strip():
                # Not mapping[key]: validated keys are popped from the mapping above.
                os.environ[f"OPENAGENT_{key.upper()}"] = str(settings[key]).strip()
        for key, env_key in native_budget_keys.items():
            if key in parsed_native_budgets:
                os.environ[env_key] = str(parsed_native_budgets[key])
        for key, env_key in mapping.items():
            value = str(settings.get(key, "")).strip()
            if value:
                os.environ[env_key] = value
        qwen3moe = self.providers.get("qwen3moe-direct")
        if isinstance(qwen3moe, Qwen3MoeDirectProvider) and parsed_qwen3moe:
            with qwen3moe._generation_lock, qwen3moe._lock:
                route_changed = any(
                    getattr(qwen3moe, key) != value
                    for key, value in parsed_qwen3moe.items()
                )
                if route_changed and qwen3moe._decoder is not None:
                    qwen3moe._decoder.close()
                    qwen3moe._decoder = None
                    qwen3moe._tokenizer = None
                for key, value in parsed_qwen3moe.items():
                    setattr(qwen3moe, key, value)
                    env_key = {
                        "gguf_path": "OPENAGENT_QWEN3MOE_GGUF",
                        "cache_gb": "OPENAGENT_QWEN3MOE_EXPERT_CACHE_GB",
                        "context_tokens": "OPENAGENT_QWEN3MOE_CONTEXT",
                        "io_mode": "OPENAGENT_QWEN3MOE_IO_MODE",
                        "weight_storage": "OPENAGENT_QWEN3MOE_WEIGHT_STORAGE",
                    }[key]
                    os.environ[env_key] = str(value)
        ollama = self.providers.get("ollama")
        if ollama and str(settings.get("ollama_url", "")).strip():
            setattr(ollama, "base_url", str(settings["ollama_url"]).strip().rstrip("/"))
        if ollama is not None and callable(
            getattr(ollama, "invalidate_admission_cache", None)
        ):
            ollama.invalidate_admission_cache()
        if ollama and str(settings.get("ollama_model", "")).strip():
            setattr(
                ollama,
                "default_model",
                normalize_model_name(str(settings["ollama_model"]).strip()),
            )
        llamacpp = self.providers.get("llamacpp")
        if llamacpp and str(settings.get("llamacpp_url", "")).strip():
            setattr(
                llamacpp, "base_url", str(settings["llamacpp_url"]).strip().rstrip("/")
            )
        if llamacpp and str(settings.get("llamacpp_model", "")).strip():
            setattr(llamacpp, "default_model", str(settings["llamacpp_model"]).strip())
        direct = self.providers.get("openvino-direct")
        if isinstance(direct, OpenVINODirectProvider):
            direct.configure(
                model_path=str(settings.get("openvino_model_dir", "")).strip(),
                device=str(settings.get("openvino_device", "")).strip(),
                model_id=str(settings.get("openvino_model_id", "")).strip(),
            )
        if isinstance(olmoe, OlmoeDirectProvider):
            # Wait for any in-flight generation before replacing its runtime.
            with olmoe._generation_lock, olmoe._lock:
                if olmoe_route_changed:
                    if olmoe._runtime is not None:
                        olmoe._runtime.close()
                        olmoe._runtime = None
                    olmoe._artifact_signature = None
                    olmoe._artifact_ready = False
                    olmoe.preferred_kernel = None
                if "olmoe_model_dir" in path_updates:
                    olmoe.model_path = path_updates["olmoe_model_dir"]
                if "olmoe_manifest" in path_updates:
                    olmoe.manifest_path = path_updates["olmoe_manifest"]
                if "olmoe_native_library" in path_updates:
                    olmoe.native_library_path = path_updates["olmoe_native_library"]
                if parsed_cache_gb is not None:
                    olmoe.cache_gb = parsed_cache_gb
                if parsed_weight_storage is not None:
                    olmoe.weight_storage = parsed_weight_storage
                if parsed_olmoe_context is not None:
                    olmoe.context_tokens = parsed_olmoe_context
                for key, attribute in (
                    ("olmoe_native_max_resident_bytes", "native_max_resident_bytes"),
                    (
                        "olmoe_native_max_edge_resident_bytes",
                        "native_max_edge_resident_bytes",
                    ),
                    ("olmoe_native_max_transfer_bytes", "native_max_transfer_bytes"),
                    ("olmoe_native_max_staging_bytes", "native_max_staging_bytes"),
                    (
                        "olmoe_native_max_conversion_bytes",
                        "native_max_conversion_bytes",
                    ),
                ):
                    if key in parsed_native_budgets:
                        setattr(olmoe, attribute, parsed_native_budgets[key])
                if parsed_io_mode is not None:
                    olmoe.io_mode = parsed_io_mode
                if parsed_prefetch_workers is not None:
                    olmoe.prefetch_workers = parsed_prefetch_workers
                if parsed_prefetch_depth is not None:
                    olmoe.prefetch_depth = parsed_prefetch_depth
                if parsed_storage_roots is not None:
                    olmoe.storage_roots = parsed_storage_roots
                    olmoe._configuration_error = None
        # Cache keys do not name a provider's default model or endpoint, so
        # answers from the previous configuration must not outlive it.
        self.inference.clear()
        return runtime_settings_snapshot()

    def discover_models(self) -> list[dict[str, Any]]:
        """Auto-discover available local models from Ollama and llama.cpp.

        Attempts to query each local server provider and returns the list of
        available models. Does not call external cloud providers.
        """
        discovered: list[dict[str, Any]] = []
        # Always include the offline local provider
        discovered.append(
            {
                "provider": "local",
                "model": "openagent-local",
                "available": True,
                "type": "offline",
            }
        )
        direct_provider = self.providers.get("openvino-direct")
        if (
            isinstance(direct_provider, OpenVINODirectProvider)
            and direct_provider.available()
        ):
            discovered.append(
                {
                    "provider": direct_provider.id,
                    "model": direct_provider.default_model,
                    "available": True,
                    "type": "direct-hardware",
                    "device": direct_provider.device,
                    "path": direct_provider.model_path,
                }
            )
        olmoe_provider = self.providers.get("olmoe-direct")
        if (
            isinstance(olmoe_provider, OlmoeDirectProvider)
            and olmoe_provider.available()
        ):
            route_metadata = olmoe_provider._manifest_route_metadata()
            discovered.append(
                {
                    "provider": olmoe_provider.id,
                    "model": olmoe_provider.default_model,
                    "available": route_metadata.get("execution_backend")
                    != "unavailable",
                    "type": "direct-sparse-expert",
                    "path": olmoe_provider.model_path,
                    **route_metadata,
                }
            )
        # Advertise Ollama models as runnable only after their complete
        # Modelfile source and adapter inventory passes strict NVMe admission.
        ollama_provider = next(
            (p for p in self.providers.values() if p.id == "ollama"), None
        )
        if isinstance(ollama_provider, OllamaProvider):
            for model_name in ollama_provider.installed_models():
                try:
                    paths = ollama_provider._admit_model_storage_cached(model_name)
                    storage = ollama_provider._storage_metadata(paths)
                    available = True
                except (
                    ProviderConfigurationError,
                    ProviderUnavailableError,
                    OSError,
                    RuntimeError,
                    ValueError,
                ):
                    storage = ollama_provider.storage_admission_status(model_name)
                    available = False
                discovered.append(
                    {
                        "provider": "ollama",
                        "model": model_name,
                        "available": available,
                        "type": "local-server",
                        "storage_admission": storage,
                    }
                )
        # Try llama.cpp model info
        llamacpp_provider = next(
            (p for p in self.providers.values() if p.id == "llamacpp"), None
        )
        if llamacpp_provider is not None and llamacpp_provider.available():
            try:
                base_url = getattr(
                    llamacpp_provider, "base_url", "http://127.0.0.1:8080"
                )
                data = get_json(f"{base_url}/v1/models", timeout_seconds=4)
                for model in data.get("data", []):
                    model_name = model.get("id", "llama.cpp")
                    try:
                        _, storage = llamacpp_provider._admit_model_storage(model_name)
                        available = True
                    except (
                        ProviderConfigurationError,
                        ProviderUnavailableError,
                        OSError,
                        RuntimeError,
                        ValueError,
                    ):
                        storage = llamacpp_provider.storage_admission_status(model_name)
                        available = False
                    discovered.append(
                        {
                            "provider": "llamacpp",
                            "model": model_name,
                            "available": available,
                            "type": "local-server",
                            "storage_admission": storage,
                        }
                    )
            except Exception:
                pass
        return discovered

    def score_brio(
        self,
        state: Any,
        options: list[str] | tuple[str, ...],
        *,
        question: str = "",
        model: str | None = None,
        normalize: str = "mean",
        cancelled: Any = None,
        cache_slot: int | None = None,
    ) -> dict[str, Any]:
        """Route closed-set scoring only to the explicitly configured native engine."""
        provider = self.providers.get("native-publisher")
        if provider is None:
            raise ProviderUnavailableError("native publisher scoring is not configured")
        scorer = getattr(provider, "score_brio", None)
        if not callable(scorer):
            raise ProviderUnavailableError(
                "native publisher does not expose closed-set scoring"
            )
        return scorer(
            state,
            options,
            question=question,
            model=model,
            normalize=normalize,
            cancelled=cancelled,
            cache_slot=cache_slot,
        )

    def score_brio_questions(
        self,
        state: Any,
        questions: list[dict[str, Any]],
        *,
        model: str | None = None,
        normalize: str = "mean",
        cancelled: Any = None,
        option_limit: int = 64,
        cache_slot: int | None = None,
        jev_model_alias: bool = False,
    ) -> dict[str, Any]:
        provider = self.providers.get("native-publisher")
        scorer = getattr(provider, "score_brio_questions", None)
        if not callable(scorer):
            raise ProviderUnavailableError(
                "native publisher batch scoring is not configured"
            )
        return scorer(
            state,
            questions,
            model=model,
            normalize=normalize,
            cancelled=cancelled,
            option_limit=option_limit,
            cache_slot=cache_slot,
            jev_model_alias=jev_model_alias,
        )

    def score_brio_schema(
        self,
        state: Any,
        schema: dict[str, Any],
        *,
        task: str = "",
        model: str | None = None,
        normalize: str = "mean",
        cancelled: Any = None,
        cache_slot: int | None = None,
    ) -> dict[str, Any]:
        provider = self.providers.get("native-publisher")
        scorer = getattr(provider, "score_brio_schema", None)
        if not callable(scorer):
            raise ProviderUnavailableError(
                "native publisher schema scoring is not configured"
            )
        return scorer(
            state,
            schema,
            task=task,
            model=model,
            normalize=normalize,
            cancelled=cancelled,
            cache_slot=cache_slot,
        )

    @staticmethod
    def serialize_jev_state(value: Any) -> str:
        if type(value) is str:
            return value
        if type(value) in (dict, list):
            try:
                rendered = json.dumps(
                    value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
            except (TypeError, ValueError) as error:
                raise ProviderConfigurationError(
                    "Jev state/instructions must be JSON-serializable"
                ) from error
            if len(rendered.encode("utf-8")) > 1024**2:
                raise ProviderConfigurationError(
                    "serialized Jev text exceeds the 1 MiB limit"
                )
            return rendered
        raise ProviderConfigurationError(
            "Jev state/instructions must be text, object or array"
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        provider_id: str = "local",
        model: str | None = None,
        allow_external: bool = False,
        max_output_tokens: int | None = None,
        response_format: str | dict[str, Any] | None = None,
        cancelled=None,
        temperature: float | None = None,
        stop_token_ids=None,
        seed: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_strings=None,
    ) -> ModelResult:
        if cancelled is not None and not callable(cancelled):
            raise ValueError("completion cancellation must be callable")

        def check_cancelled() -> None:
            if cancelled is not None and cancelled():
                raise ExecutionCancelled("completion request cancelled")

        check_cancelled()
        provider = self.select_provider(provider_id, allow_external=allow_external)
        if response_format is not None and provider.id != "ollama":
            raise ProviderConfigurationError(
                "response_format requires the Ollama completion provider"
            )
        controls = self.validate_generation_options(
            provider=provider,
            temperature=temperature,
            seed=seed,
            stop_token_ids=stop_token_ids,
            top_p=top_p,
            top_k=top_k,
            stop_strings=stop_strings,
        )
        temperature, seed, stop_token_ids, top_p, top_k, stop_strings = (
            controls["temperature"],
            controls["seed"],
            controls["stop_token_ids"],
            controls["top_p"],
            controls["top_k"],
            controls["stop_strings"],
        )
        selected_model = self._effective_provider_model(
            provider, provider_id=provider_id, model=model
        )
        cache_identity = getattr(provider, "cache_identity", None)
        plan = self.inference.plan(
            messages,
            provider_id=provider.id,
            model=selected_model,
            allow_external=allow_external,
            max_output_tokens=max_output_tokens,
            response_format=response_format,
            temperature=temperature,
            cache_identity=cache_identity() if callable(cache_identity) else None,
        )
        started = time.perf_counter()
        # Sampled requests must not reuse or publish cache entries whose keys
        # do not encode their RNG and filtering controls.
        cacheable_request = not any(
            value is not None
            for value in (
                temperature,
                stop_token_ids,
                seed,
                top_p,
                top_k,
                stop_strings if stop_strings else None,
            )
        )
        if (
            provider.id in {"openvino-direct", "qwen35-dense-direct"}
            and float(plan.options.get("temperature", 0.0)) > 0
        ):
            cacheable_request = False
        cached = self.inference.get(plan.cache_key) if cacheable_request else None
        if cached is not None:
            check_cancelled()
            latency_ms = (time.perf_counter() - started) * 1000
            metadata = {
                **cached.metadata,
                "cache_hit": True,
                "inference": plan.metadata(),
                "routing_policy": self.routing_policy,
                "fallback_policy": self.fallback_policy,
            }
            self.inference.record(
                plan,
                provider=cached.provider,
                model=cached.model,
                latency_ms=latency_ms,
                first_token_ms=latency_ms,
                cache_hit=True,
            )
            return ModelResult(cached.provider, cached.model, cached.content, metadata)
        fallback_used = False
        idle_memory_trim = None
        try:
            check_cancelled()
            provider_options = {"model": selected_model}
            if isinstance(provider, (OllamaProvider, LlamaCppProvider)):
                provider_options["max_output_tokens"] = plan.options["num_predict"]
            if provider.id == "olmoe-direct":
                provider_options["max_output_tokens"] = plan.options["num_predict"]
                provider_options["temperature"] = (
                    0.0 if temperature is None else temperature
                )
                if stop_token_ids is not None:
                    provider_options["stop_token_ids"] = stop_token_ids
                if seed is not None:
                    provider_options["seed"] = seed
                if top_p is not None:
                    provider_options["top_p"] = top_p
                if top_k is not None:
                    provider_options["top_k"] = top_k
                if stop_strings:
                    provider_options["stop_strings"] = stop_strings
            if provider.id == "openvino-direct":
                provider_options.update(
                    temperature=temperature, top_p=top_p, top_k=top_k
                )
                if stop_strings:
                    provider_options["stop_strings"] = stop_strings
            if response_format is not None and provider.id == "ollama":
                provider_options["response_format"] = response_format
            if provider.id == "ollama" and cancelled is not None:
                provider_options["cancelled"] = cancelled
            if isinstance(provider, OpenAICompatibleProvider):
                provider_options["max_output_tokens"] = plan.options["num_predict"]
                if cancelled is not None:
                    provider_options["cancelled"] = cancelled
            if (
                provider.id
                in {
                    "native-publisher",
                    "openvino-direct",
                    "olmoe-direct",
                    "qwen3moe-direct",
                    "qwen35-dense-direct",
                }
                and cancelled is not None
            ):
                provider_options["cancelled"] = cancelled
            if provider.id == "qwen3moe-direct":
                provider_options["max_output_tokens"] = max_output_tokens
            if provider.id == "qwen35-dense-direct":
                provider_options.update(
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                    seed=seed,
                    stop_token_ids=stop_token_ids,
                    top_p=top_p,
                    top_k=top_k,
                )
                if stop_strings:
                    provider_options["stop_strings"] = stop_strings
            with self.inference.activate(plan), _approve_model_egress(allow_external):
                finish_idle = self._begin_local_model_activity(provider)
                try:
                    result = provider.complete(plan.messages, **provider_options)
                finally:
                    idle_memory_trim = finish_idle()
            check_cancelled()
            metadata = {
                **result.metadata,
                **(
                    {"idle_memory_trim": idle_memory_trim}
                    if idle_memory_trim is not None
                    else {}
                ),
                "routing_policy": self.routing_policy,
                "fallback_policy": self.fallback_policy,
            }
        except Exception as exc:
            # Cancellation is a request outcome, not a provider failure to
            # recover by replaying the prompt against a fallback backend.
            if isinstance(
                exc, (InterruptedError, ExecutionCancelled, _ModelStreamCancelled)
            ):
                raise
            if provider.id == "olmoe-direct":
                raise
            if provider.id == "qwen35-dense-direct":
                raise
            if response_format is not None:
                # The offline fallback cannot enforce Ollama's JSON/schema
                # contract; a provider failure must not publish plain text.
                raise
            if provider.id == "openvino-direct" and isinstance(
                exc, (ProviderConfigurationError, ProviderAdmissionError)
            ):
                raise
            if provider.id == "openvino-direct" and (
                temperature is not None
                or top_p is not None
                or top_k is not None
                or stop_strings
            ):
                raise
            if (
                max_output_tokens is not None
                or any(
                    value is not None
                    for value in (temperature, seed, stop_token_ids, top_p, top_k)
                )
                or stop_strings
            ):
                # The offline provider cannot honor explicit generation controls.
                raise
            check_cancelled()
            fallback = self.select_fallback(provider.id)
            if fallback is None:
                raise
            fallback_used = True
            check_cancelled()
            with self.inference.activate(plan):
                finish_idle = self._begin_local_model_activity(fallback)
                try:
                    result = fallback.complete(plan.messages, model=None)
                finally:
                    idle_memory_trim = finish_idle()
            check_cancelled()
            metadata = {
                **result.metadata,
                **(
                    {"idle_memory_trim": idle_memory_trim}
                    if idle_memory_trim is not None
                    else {}
                ),
                "fallback_from": provider.id,
                "fallback_error": failure_detail(exc),
                "routing_policy": self.routing_policy,
                "fallback_policy": self.fallback_policy,
            }
        latency_ms = (time.perf_counter() - started) * 1000
        metadata = {
            **metadata,
            "cache_hit": False,
            "latency_ms": round(latency_ms, 3),
            "inference": plan.metadata(),
        }
        if not fallback_used and cacheable_request:
            self.inference.put(
                plan.cache_key,
                provider=result.provider,
                model=result.model,
                content=result.content,
                metadata=metadata,
            )
        self.inference.record(
            plan,
            provider=result.provider,
            model=result.model,
            latency_ms=latency_ms,
            first_token_ms=latency_ms,
            cache_hit=False,
        )
        return ModelResult(result.provider, result.model, result.content, metadata)

    def complete_vision(
        self,
        messages: list[dict[str, str]],
        image: bytes,
        *,
        media_type: str = "image/png",
        provider_id: str = "auto",
        model: str | None = None,
        allow_external: bool = False,
        max_output_tokens: int | None = None,
        cancelled=None,
        temperature: float | None = None,
        seed: int | None = None,
        stop_token_ids=None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> ModelResult:
        """Complete a request through a provider's native image protocol.

        Vision requests never fall back to a text provider because doing so
        would silently discard the image. External endpoints retain the same
        explicit approval boundary as text completion.
        """

        if type(image) is not bytes or not image or len(image) > 256 * 1024**2:
            raise ValueError(
                "Vision completion requires bounded non-empty image bytes."
            )
        if type(media_type) is not str or not media_type.startswith("image/"):
            raise ValueError("Vision completion media_type must be an image MIME type.")
        if max_output_tokens is not None and (
            type(max_output_tokens) is not int or max_output_tokens <= 0
        ):
            raise ValueError(
                "Vision completion requires a positive output token limit."
            )
        if cancelled is not None and not callable(cancelled):
            raise ValueError("vision cancellation must be callable")
        if cancelled is not None and cancelled():
            raise ExecutionCancelled("vision completion request cancelled")
        provider = self._select_vision_provider(
            provider_id, allow_external=allow_external, model=model
        )
        controls = self.validate_generation_options(
            provider=provider,
            temperature=temperature,
            seed=seed,
            stop_token_ids=stop_token_ids,
            top_p=top_p,
            top_k=top_k,
        )
        temperature, seed, stop_token_ids, top_p, top_k = (
            controls["temperature"],
            controls["seed"],
            controls["stop_token_ids"],
            controls["top_p"],
            controls["top_k"],
        )
        selected_model = self._effective_provider_model(
            provider, provider_id=provider_id, model=model
        )
        if isinstance(provider, OllamaProvider):
            with _approve_model_egress(allow_external):
                selected_model = provider.resolve_vision_model(selected_model)
        started = time.perf_counter()
        idle_memory_trim = None
        try:
            with _approve_model_egress(allow_external):
                finish_idle = self._begin_local_model_activity(provider)
                try:
                    result = provider.complete_vision(
                        messages,
                        image,
                        media_type=media_type,
                        model=selected_model,
                        max_output_tokens=max_output_tokens,
                        **(
                            {
                                "cancelled": cancelled,
                                "temperature": temperature,
                                "seed": seed,
                                "stop_token_ids": stop_token_ids,
                                "top_p": top_p,
                                "top_k": top_k,
                            }
                            if provider.id == "qwen35-dense-direct"
                            else (
                                {"cancelled": cancelled}
                                if provider.id == "ollama"
                                else {}
                            )
                        ),
                    )
                finally:
                    idle_memory_trim = finish_idle()
        except ProviderUnavailableError:
            raise
        except (
            ExecutionCancelled,
            InterruptedError,
            ProviderConfigurationError,
            ProviderAdmissionError,
            ValueError,
        ):
            raise
        except Exception as exc:
            raise ProviderUnavailableError(
                f"Vision completion failed through provider '{provider.id}' using model "
                f"'{selected_model or provider.default_model}': {exc}"
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000
        return ModelResult(
            provider=result.provider,
            model=result.model,
            content=result.content,
            metadata={
                **result.metadata,
                **(
                    {"idle_memory_trim": idle_memory_trim}
                    if idle_memory_trim is not None
                    else {}
                ),
                "provider": result.provider,
                "model": result.model,
                "modality": "vision",
                "latency_ms": round(latency_ms, 3),
                "routing_policy": self.routing_policy,
                "external_approved": bool(allow_external and not provider.local),
            },
        )

    def stream_complete_vision(
        self,
        messages: list[dict[str, str]],
        image: bytes,
        *,
        media_type: str = "image/png",
        provider_id: str = "auto",
        model: str | None = None,
        allow_external: bool = False,
        max_output_tokens: int | None = None,
        cancelled=None,
        temperature: float | None = None,
        seed: int | None = None,
        stop_token_ids=None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> Iterator[StreamChunk]:
        """Route image streams through the admitted image-aware provider."""
        if cancelled is not None and not callable(cancelled):
            raise ValueError("stream cancellation must be callable")

        def check_cancelled() -> None:
            if cancelled is not None and cancelled():
                raise ExecutionCancelled("vision stream request cancelled")

        check_cancelled()
        if type(image) is not bytes or not image or len(image) > 256 * 1024**2:
            raise ValueError("Vision streaming requires bounded non-empty image bytes.")
        if type(media_type) is not str or not media_type.startswith("image/"):
            raise ValueError("Vision streaming requires an image MIME type.")
        if max_output_tokens is not None and (
            type(max_output_tokens) is not int or max_output_tokens <= 0
        ):
            raise ValueError("Vision streaming requires a positive output token limit.")
        provider = self._select_vision_provider(
            provider_id, allow_external=allow_external, model=model
        )
        controls = self.validate_generation_options(
            provider=provider,
            temperature=temperature,
            seed=seed,
            stop_token_ids=stop_token_ids,
            top_p=top_p,
            top_k=top_k,
        )
        temperature, seed, stop_token_ids, top_p, top_k = (
            controls["temperature"],
            controls["seed"],
            controls["stop_token_ids"],
            controls["top_p"],
            controls["top_k"],
        )
        selected_model = self._effective_provider_model(
            provider, provider_id=provider_id, model=model
        )
        if isinstance(provider, OllamaProvider):
            with _approve_model_egress(allow_external):
                selected_model = provider.resolve_vision_model(selected_model)
        stream = getattr(provider, "stream_complete_vision", None)
        started = time.perf_counter()
        if not callable(stream):
            result = self.complete_vision(
                messages,
                image,
                media_type=media_type,
                provider_id=provider.id,
                model=selected_model,
                allow_external=allow_external,
                max_output_tokens=max_output_tokens,
                cancelled=cancelled,
                temperature=temperature,
                seed=seed,
                stop_token_ids=stop_token_ids,
                top_p=top_p,
                top_k=top_k,
            )
            metadata = {**result.metadata, "streaming_mode": "buffered-vision"}
            for part in chunk_text(result.content):
                check_cancelled()
                yield StreamChunk(result.provider, result.model, part, False, metadata)
            check_cancelled()
            yield StreamChunk(result.provider, result.model, "", True, metadata)
            return
        iterator = None
        first_token_ms = None
        primary = None
        terminal_seen = False
        finish_idle = self._begin_local_model_activity(provider)
        try:
            check_cancelled()
            stream_options = dict(
                media_type=media_type,
                model=selected_model,
                max_output_tokens=max_output_tokens,
            )
            if provider.id in {
                "native-publisher",
                "ollama",
                "openai-compatible",
                "qwen35-dense-direct",
            }:
                stream_options["cancelled"] = cancelled
            if provider.id == "qwen35-dense-direct":
                stream_options.update(
                    temperature=temperature,
                    seed=seed,
                    stop_token_ids=stop_token_ids,
                    top_p=top_p,
                    top_k=top_k,
                )
            iterator = _closing_provider_stream(
                _EgressScopedStream(
                    lambda: stream(messages, image, **stream_options), allow_external
                )
            )
            for chunk in iterator:
                check_cancelled()
                terminal_seen = _validate_stream_chunk(
                    chunk, provider_id=provider.id, terminal_seen=terminal_seen
                )
                if chunk.content and first_token_ms is None:
                    first_token_ms = (time.perf_counter() - started) * 1000
                metadata = {
                    **chunk.metadata,
                    "modality": "vision",
                    "routing_policy": self.routing_policy,
                    "external_approved": bool(allow_external and not provider.local),
                    "streaming_mode": "native-vision",
                }
                if terminal_seen:
                    metadata.update(
                        latency_ms=round((time.perf_counter() - started) * 1000, 3),
                        first_token_ms=None
                        if first_token_ms is None
                        else round(first_token_ms, 3),
                    )
                yield StreamChunk(
                    chunk.provider, chunk.model, chunk.content, chunk.done, metadata
                )
                if terminal_seen:
                    return
            raise ProviderUnavailableError(
                "Vision stream ended without a completion event."
            )
        except ProviderUnavailableError as exc:
            primary = exc
            raise
        except ExecutionCancelled as exc:
            primary = exc
            raise
        except Exception as exc:
            primary = ProviderUnavailableError(
                f"Vision streaming failed through provider '{provider.id}': {exc}"
            )
            raise primary from exc
        except BaseException as exc:
            primary = exc
            raise
        finally:
            try:
                _release_stream(iterator, primary, "vision provider iterator")
            finally:
                finish_idle()

    def _select_vision_provider(
        self, provider_id: str, *, allow_external: bool, model: str | None = None
    ) -> ModelProvider:
        if provider_id == "auto":
            ollama = self.providers["ollama"]
            if ollama.available():
                return ollama
            native = self.providers.get("native-publisher")
            if (
                native is not None
                and native.available()
                and callable(getattr(native, "supports_vision", None))
                and native.supports_vision()
            ):
                return native
            dense = self.providers.get("qwen35-dense-direct")
            if (
                dense is not None
                and dense.available()
                and callable(getattr(dense, "supports_vision", None))
                and dense.supports_vision()
                and model in (None, dense.default_model)
            ):
                return dense
            external = self.providers["openai-compatible"]
            if allow_external and external.available():
                return external
            raise ProviderUnavailableError(
                "No vision provider is available. Configure native publisher vision, start Ollama with a vision-capable model, or configure an "
                "OpenAI-compatible vision endpoint and pass allow_external=true."
            )
        provider = self.select_provider(provider_id, allow_external=allow_external)
        if provider.id == "native-publisher":
            if not provider.supports_vision():
                raise ProviderUnavailableError(
                    "Native publisher vision requires an image placeholder and vision configuration."
                )
            return provider
        if provider.id == "qwen35-dense-direct" and not provider.supports_vision():
            raise ProviderUnavailableError(
                "Qwen3.5 vision requires the compatible local Transformers vision implementation."
            )
        if provider.id not in {"ollama", "openai-compatible", "qwen35-dense-direct"}:
            raise ProviderUnavailableError(
                f"Provider '{provider.id}' does not support native vision completion. "
                "Select 'ollama' or a configured 'openai-compatible' vision provider."
            )
        return provider

    def stream_complete(
        self,
        messages: list[dict[str, str]],
        *,
        provider_id: str = "local",
        model: str | None = None,
        allow_external: bool = False,
        max_output_tokens: int | None = None,
        cancelled=None,
        temperature: float | None = None,
        stop_token_ids=None,
        seed: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_strings=None,
    ) -> Iterator[StreamChunk]:
        if cancelled is not None and not callable(cancelled):
            raise ValueError("stream cancellation must be callable")

        def check_cancelled() -> None:
            if cancelled is not None and cancelled():
                raise ExecutionCancelled("stream request cancelled")

        check_cancelled()
        provider = self.select_provider(provider_id, allow_external=allow_external)
        controls = self.validate_generation_options(
            provider=provider,
            temperature=temperature,
            seed=seed,
            stop_token_ids=stop_token_ids,
            top_p=top_p,
            top_k=top_k,
            stop_strings=stop_strings,
        )
        temperature, seed, stop_token_ids, top_p, top_k, stop_strings = (
            controls["temperature"],
            controls["seed"],
            controls["stop_token_ids"],
            controls["top_p"],
            controls["top_k"],
            controls["stop_strings"],
        )
        selected_model = self._effective_provider_model(
            provider, provider_id=provider_id, model=model
        )
        cache_identity = getattr(provider, "cache_identity", None)
        plan = self.inference.plan(
            messages,
            provider_id=provider.id,
            model=selected_model,
            allow_external=allow_external,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            cache_identity=cache_identity() if callable(cache_identity) else None,
        )
        started = time.perf_counter()
        cacheable_request = not any(
            value is not None
            for value in (
                temperature,
                stop_token_ids,
                seed,
                top_p,
                top_k,
                stop_strings if stop_strings else None,
            )
        )
        if (
            provider.id in {"openvino-direct", "qwen35-dense-direct"}
            and float(plan.options.get("temperature", 0.0)) > 0
        ):
            cacheable_request = False
        cached = self.inference.get(plan.cache_key) if cacheable_request else None
        if cached is not None:
            first_token_ms: float | None = None
            metadata = {
                **cached.metadata,
                "cache_hit": True,
                "inference": plan.metadata(),
                "routing_policy": self.routing_policy,
                "fallback_policy": self.fallback_policy,
            }
            for part in chunk_text(cached.content):
                check_cancelled()
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - started) * 1000
                yield StreamChunk(cached.provider, cached.model, part, False, metadata)
            check_cancelled()
            latency_ms = (time.perf_counter() - started) * 1000
            self.inference.record(
                plan,
                provider=cached.provider,
                model=cached.model,
                latency_ms=latency_ms,
                first_token_ms=first_token_ms or latency_ms,
                cache_hit=True,
            )
            yield StreamChunk(cached.provider, cached.model, "", True, metadata)
            return
        parts: list[str] = []
        first_token_ms: float | None = None
        final_provider = provider.id
        final_model = selected_model or provider.default_model
        final_metadata: dict[str, Any] = {}
        fallback_used = False
        stream_started = False
        terminal_seen = False
        terminal_chunk = None
        try:
            check_cancelled()
            provider_options = {"model": selected_model}
            if isinstance(provider, (OllamaProvider, LlamaCppProvider)):
                provider_options["max_output_tokens"] = plan.options["num_predict"]
            if provider.id == "olmoe-direct":
                provider_options["max_output_tokens"] = plan.options["num_predict"]
                provider_options["temperature"] = (
                    0.0 if temperature is None else temperature
                )
                if stop_token_ids is not None:
                    provider_options["stop_token_ids"] = stop_token_ids
                if seed is not None:
                    provider_options["seed"] = seed
                if top_p is not None:
                    provider_options["top_p"] = top_p
                if top_k is not None:
                    provider_options["top_k"] = top_k
                if stop_strings:
                    provider_options["stop_strings"] = stop_strings
            if provider.id == "openvino-direct":
                provider_options.update(
                    temperature=temperature, top_p=top_p, top_k=top_k
                )
                if stop_strings:
                    provider_options["stop_strings"] = stop_strings
            if provider.id in {
                "native-publisher",
                "openvino-direct",
                "olmoe-direct",
                "qwen3moe-direct",
                "qwen35-dense-direct",
            }:
                provider_options["cancelled"] = cancelled
            if provider.id == "qwen3moe-direct":
                provider_options["max_output_tokens"] = max_output_tokens
            if cancelled is not None and isinstance(
                provider, (OpenAICompatibleProvider, OllamaProvider, LlamaCppProvider)
            ):
                provider_options["cancelled"] = cancelled
            if isinstance(provider, OpenAICompatibleProvider):
                provider_options["max_output_tokens"] = plan.options["num_predict"]
            if provider.id == "qwen35-dense-direct":
                provider_options.update(
                    max_output_tokens=plan.options["num_predict"],
                    temperature=temperature,
                    seed=seed,
                    stop_token_ids=stop_token_ids,
                    top_p=top_p,
                    top_k=top_k,
                )
                if stop_strings:
                    provider_options["stop_strings"] = stop_strings
            stream = _closing_provider_stream(
                _EgressScopedStream(
                    lambda: provider.stream_complete(plan.messages, **provider_options),
                    allow_external,
                )
            )
            finish_idle = self._begin_local_model_activity(provider)
            try:
                for chunk in self.inference.iterate(plan, stream):
                    check_cancelled()
                    terminal_seen = _validate_stream_chunk(
                        chunk, provider_id=provider.id, terminal_seen=terminal_seen
                    )
                    if chunk.content:
                        parts.append(chunk.content)
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - started) * 1000
                    final_provider = chunk.provider
                    final_model = chunk.model
                    final_metadata = {
                        **chunk.metadata,
                        "cache_hit": False,
                        "inference": plan.metadata(),
                        "routing_policy": self.routing_policy,
                        "fallback_policy": self.fallback_policy,
                    }
                    # Once any event is visible to the caller, replaying the
                    # whole prompt through a fallback would splice two
                    # providers' output into one response. Fail the stream
                    # instead of publishing a mixed/duplicated completion.
                    event = StreamChunk(
                        chunk.provider,
                        chunk.model,
                        chunk.content,
                        chunk.done,
                        final_metadata,
                    )
                    if chunk.done:
                        terminal_chunk = event
                    else:
                        stream_started = True
                        yield event
                if not terminal_seen:
                    raise ProviderUnavailableError(
                        f"Provider '{provider.id}' stream ended without a terminal event"
                    )
            finally:
                try:
                    stream.close()
                finally:
                    finish_idle()
        except ExecutionCancelled:
            raise
        except Exception as exc:
            # Cancellation wins over provider recovery. Starting fallback
            # after the client has gone away would create fresh work with no
            # consumer and could publish a second provider's output later.
            check_cancelled()
            if provider.id in {"olmoe-direct", "qwen35-dense-direct"}:
                raise
            if provider.id == "openvino-direct" and isinstance(
                exc, (ProviderConfigurationError, ProviderAdmissionError)
            ):
                raise
            if provider.id == "openvino-direct" and (
                temperature is not None
                or top_p is not None
                or top_k is not None
                or stop_strings
            ):
                raise
            if (
                max_output_tokens is not None
                or any(
                    value is not None
                    for value in (temperature, seed, stop_token_ids, top_p, top_k)
                )
                or stop_strings
            ):
                raise
            fallback = self.select_fallback(provider.id)
            if fallback is None or stream_started:
                raise
            fallback_used = True
            parts = []
            terminal_seen = False
            stream = _closing_provider_stream(
                fallback.stream_complete(plan.messages, model=None)
            )
            finish_idle = self._begin_local_model_activity(fallback)
            try:
                for chunk in self.inference.iterate(plan, stream):
                    check_cancelled()
                    terminal_seen = _validate_stream_chunk(
                        chunk, provider_id=fallback.id, terminal_seen=terminal_seen
                    )
                    if chunk.content:
                        parts.append(chunk.content)
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - started) * 1000
                    final_provider = chunk.provider
                    final_model = chunk.model
                    final_metadata = {
                        **chunk.metadata,
                        "fallback_from": provider.id,
                        "fallback_error": failure_detail(exc),
                        "cache_hit": False,
                        "inference": plan.metadata(),
                        "routing_policy": self.routing_policy,
                        "fallback_policy": self.fallback_policy,
                    }
                    event = StreamChunk(
                        chunk.provider,
                        chunk.model,
                        chunk.content,
                        chunk.done,
                        final_metadata,
                    )
                    if chunk.done:
                        terminal_chunk = event
                    else:
                        yield event
                if not terminal_seen:
                    raise ProviderUnavailableError(
                        f"Fallback provider '{fallback.id}' stream ended without a terminal event"
                    )
            finally:
                try:
                    stream.close()
                finally:
                    finish_idle()
        latency_ms = (time.perf_counter() - started) * 1000
        final_metadata = {**final_metadata, "latency_ms": round(latency_ms, 3)}
        if parts and not fallback_used and cacheable_request:
            self.inference.put(
                plan.cache_key,
                provider=final_provider,
                model=final_model,
                content="".join(parts),
                metadata=final_metadata,
            )
        self.inference.record(
            plan,
            provider=final_provider,
            model=final_model,
            latency_ms=latency_ms,
            first_token_ms=first_token_ms,
            cache_hit=False,
        )
        if terminal_chunk is not None:
            check_cancelled()
            yield terminal_chunk

    def embed(
        self,
        texts: list[str],
        *,
        provider_id: str = "local",
        model: str | None = None,
        allow_external: bool = False,
    ) -> EmbeddingResult:
        if isinstance(texts, (str, bytes, bytearray)):
            raise ValueError("Embedding inputs must be a collection of text strings.")
        try:
            request_texts = tuple(texts)
        except TypeError as exc:
            raise ValueError(
                "Embedding inputs must be a collection of text strings."
            ) from exc
        if not request_texts:
            raise ValueError("At least one text input is required.")
        if any(type(text) is not str for text in request_texts):
            raise ValueError("Embedding inputs must contain only text strings.")
        provider = self.select_provider(provider_id, allow_external=allow_external)
        cache_identity = getattr(provider, "cache_identity", None)
        cache_identity = cache_identity() if callable(cache_identity) else None
        cache_model = (
            model
            or getattr(provider, "default_embedding_model", None)
            or getattr(provider, "default_model", None)
        )
        cache_key = self.inference.embedding_key(
            list(request_texts),
            provider_id=provider.id,
            model=cache_model,
            allow_external=allow_external,
            cache_identity=cache_identity,
        )
        cached = self.inference.get_embedding(cache_key)
        if cached is not None:
            return EmbeddingResult(
                cached.provider,
                cached.model,
                [list(vector) for vector in cached.embeddings],
                cached.dimensions,
                {
                    **cached.metadata,
                    "cache_hit": True,
                    "inference": {
                        "engine": "openagent-adaptive-cpu-v1",
                        "operation": "embedding",
                        "batch_size": len(request_texts),
                        "input_characters": sum(len(text) for text in request_texts),
                    },
                },
            )
        started = time.perf_counter()
        fallback_used = False
        try:
            with _approve_model_egress(allow_external):
                result = _validate_embedding_result(
                    provider.embed(list(request_texts), model=model),
                    expected_vectors=len(request_texts),
                    expected_provider=provider.id,
                )
            metadata = dict(result.metadata)
        except Exception as exc:
            fallback = self.select_fallback(provider.id)
            if fallback is None:
                raise
            fallback_used = True
            result = _validate_embedding_result(
                fallback.embed(list(request_texts), model=None),
                expected_vectors=len(request_texts),
                expected_provider=fallback.id,
            )
            metadata = {
                **result.metadata,
                "fallback_from": provider.id,
                "fallback_error": failure_detail(exc),
            }
        latency_ms = (time.perf_counter() - started) * 1000
        metadata = {
            **metadata,
            # Vectors from different providers/models/dimensions are not
            # comparable; callers must not mix them in one collection.
            "embedding_space": f"{result.provider}:{result.model}:{result.dimensions}",
            "fallback_used": fallback_used,
            "cache_hit": False,
            "latency_ms": round(latency_ms, 3),
            "inference": {
                "engine": "openagent-adaptive-cpu-v1",
                "operation": "embedding",
                "batch_size": len(request_texts),
                "input_characters": sum(len(text) for text in request_texts),
                "value_preserving_cache": True,
            },
            "routing_policy": self.routing_policy,
            "fallback_policy": self.fallback_policy,
        }
        if not fallback_used:
            self.inference.put_embedding(
                cache_key,
                provider=result.provider,
                model=result.model,
                embeddings=result.embeddings,
                dimensions=result.dimensions,
                metadata=metadata,
            )
        return EmbeddingResult(
            result.provider,
            result.model,
            result.embeddings,
            result.dimensions,
            metadata,
        )

    def inference_status(self) -> dict[str, Any]:
        return self.inference.status()

    def benchmark_inference_engine(self, *, iterations: int = 100) -> dict[str, Any]:
        return self.inference.benchmark(iterations=iterations)

    def clear_inference_cache(self) -> dict[str, Any]:
        return self.inference.clear()

    def close(self) -> None:
        """Release resident local model owners before their worker is stopped."""
        failures: list[BaseException] = []

        def attempt(cleanup) -> None:
            try:
                cleanup()
            except BaseException as exc:
                failures.append(exc)

        ollama = self.providers.get("ollama")
        if isinstance(ollama, OllamaProvider):
            attempt(ollama.unload_models)
        olmoe = self.providers.get("olmoe-direct")
        if isinstance(olmoe, OlmoeDirectProvider):
            attempt(olmoe._admission.close)
        if isinstance(olmoe, OlmoeDirectProvider):
            attempt(olmoe.close)
        qwen3moe = self.providers.get("qwen3moe-direct")
        if isinstance(qwen3moe, Qwen3MoeDirectProvider):
            attempt(qwen3moe.close)
        direct = self.providers.get("openvino-direct")
        if isinstance(direct, OpenVINODirectProvider):
            attempt(direct._admission.close)
        client = getattr(direct, "client", None)
        close = getattr(client, "close", None)
        if callable(close):
            attempt(close)
        for provider_id in ("qwen35-dense-direct", "hf-moe-direct", "native-publisher"):
            provider_close = getattr(self.providers.get(provider_id), "close", None)
            if callable(provider_close):
                attempt(provider_close)
        if failures:
            primary = failures[0]
            for cleanup in failures[1:]:
                try:
                    primary.add_note(
                        "additional model gateway cleanup failed: "
                        + failure_summary(cleanup)
                    )
                except BaseException:
                    pass
            raise primary

    def warmup(
        self, *, provider_id: str = "auto", model: str | None = None
    ) -> dict[str, Any]:
        provider = self.select_provider(provider_id, allow_external=False)
        selected_model = self._effective_provider_model(
            provider, provider_id=provider_id, model=model
        )
        if not provider.local:
            raise ProviderConfigurationError(
                "Inference warmup is restricted to local providers."
            )
        messages = [
            {"role": "system", "content": "This is a local runtime warmup."},
            {"role": "user", "content": "Reply only READY."},
        ]
        plan = self.inference.plan(
            messages,
            provider_id=provider.id,
            model=selected_model,
            allow_external=False,
        )
        started = time.perf_counter()
        finish_idle = self._begin_local_model_activity(provider)
        try:
            with self.inference.activate(plan):
                result = provider.complete(plan.messages, model=selected_model)
        finally:
            idle_memory_trim = finish_idle()
        latency_ms = (time.perf_counter() - started) * 1000
        metadata = {
            **result.metadata,
            **(
                {"idle_memory_trim": idle_memory_trim}
                if idle_memory_trim is not None
                else {}
            ),
            "warmup": True,
            "inference": plan.metadata(),
        }
        self.inference.put(
            plan.cache_key,
            provider=result.provider,
            model=result.model,
            content=result.content,
            metadata=metadata,
        )
        self.inference.record(
            plan,
            provider=result.provider,
            model=result.model,
            latency_ms=latency_ms,
            first_token_ms=latency_ms,
            cache_hit=False,
        )
        return {
            "status": "ready",
            "provider": result.provider,
            "model": result.model,
            "latency_ms": round(latency_ms, 3),
            "target_first_token_ms": plan.target_first_token_ms,
            "within_target": latency_ms <= plan.target_first_token_ms,
            "privacy_boundary": "Warmup contacted only the selected local model provider.",
        }

    @staticmethod
    def _effective_provider_model(
        provider: ModelProvider,
        *,
        provider_id: str,
        model: str | None,
    ) -> str | None:
        """Preserve the real model identity when Auto selects a direct graph."""

        if provider_id == "auto" and provider.id in {
            "openvino-direct",
            "olmoe-direct",
            "hf-moe-direct",
            "qwen35-dense-direct",
        }:
            requested = str(model or "").strip()
            return requested if requested == provider.default_model else None
        return model

    def validate_generation_options(
        self,
        *,
        provider_id: str = "local",
        allow_external: bool = False,
        provider: ModelProvider | None = None,
        temperature: float | None = None,
        stop_token_ids=None,
        seed: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        stop_strings=None,
    ) -> dict[str, Any]:
        """Validate request controls before callers persist or dispatch work."""
        selected = provider or self.select_provider(
            provider_id, allow_external=allow_external
        )
        if stop_strings is not None:
            stop_strings = _olmoe_stop_strings(stop_strings)
            if stop_strings and selected.id not in {"olmoe-direct", "openvino-direct"}:
                raise ValueError(
                    "stop_strings are currently supported only by local CPU OLMoE and OpenVINO providers"
                )
        if top_p is not None or top_k is not None:
            if selected.id not in {
                "olmoe-direct",
                "qwen35-dense-direct",
                "openvino-direct",
            }:
                raise ValueError(
                    "top_p and top_k controls require a supported local CPU provider"
                )
        if selected.id == "olmoe-direct":
            if (top_p is not None or top_k is not None) and (
                temperature is None or temperature == 0
            ):
                raise ValueError(
                    "OLMoE top_p/top_k sampling requires an explicit positive temperature"
                )
            if top_p is not None and (
                isinstance(top_p, bool)
                or not isinstance(top_p, (int, float))
                or not math.isfinite(top_p)
                or not 0 < top_p <= 1
            ):
                raise ValueError("OLMoE top_p must be finite and in (0, 1]")
            if top_k is not None and (type(top_k) is not int or top_k < 0):
                raise ValueError("OLMoE top_k must be a nonnegative integer")
            vocab_size = (
                selected.generation_vocab_size() if type(top_k) is int else None
            )
            if vocab_size is not None and top_k > vocab_size:
                raise ValueError("OLMoE top_k exceeds the configured vocabulary")
        elif selected.id == "qwen35-dense-direct":
            if (top_p is not None or top_k is not None) and (
                temperature is None or temperature == 0
            ):
                raise ValueError(
                    "Qwen3.5 top_p/top_k sampling requires an explicit positive temperature"
                )
            if top_p is not None and (
                isinstance(top_p, bool)
                or not isinstance(top_p, (int, float))
                or not math.isfinite(top_p)
                or not 0 < top_p <= 1
            ):
                raise ValueError("Qwen3.5 top_p must be finite and in (0, 1]")
            if top_k is not None and (type(top_k) is not int or top_k < 0):
                raise ValueError("Qwen3.5 top_k must be a nonnegative integer")
            vocab_size = (
                selected.generation_vocab_size() if type(top_k) is int else None
            )
            if vocab_size is not None and top_k > vocab_size:
                raise ValueError("Qwen3.5 top_k exceeds the configured vocabulary")
        elif selected.id == "openvino-direct":
            if (top_p is not None or top_k is not None) and (
                temperature is None or temperature == 0
            ):
                raise ValueError(
                    "OpenVINO top_p/top_k sampling requires an explicit positive temperature"
                )
            if top_p is not None and (
                isinstance(top_p, bool)
                or not isinstance(top_p, (int, float))
                or not math.isfinite(top_p)
                or not 0.01 <= top_p <= 1
            ):
                raise ValueError("OpenVINO top_p must be finite and in [0.01, 1]")
            if top_k is not None and (type(top_k) is not int or not 0 <= top_k <= 1000):
                raise ValueError("OpenVINO top_k must be an integer in [0, 1000]")
        if selected.id == "qwen3moe-direct" and temperature not in (None, 0):
            raise ValueError(
                "Qwen3-MoE Direct decodes greedily; omit temperature or set it to 0"
            )
        if stop_token_ids is not None and selected.id not in {
            "olmoe-direct",
            "qwen35-dense-direct",
        }:
            raise ValueError(
                "stop_token_ids are currently supported only by local direct CPU providers"
            )
        if selected.id == "olmoe-direct":
            if temperature is not None and (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature)
                or temperature < 0
            ):
                raise ValueError(
                    "OLMoE temperature must be a finite nonnegative number"
                )
            if stop_token_ids is not None:
                stop_token_ids = _olmoe_stop_token_ids(stop_token_ids)
            validate_u64_seed(seed)
        elif selected.id == "qwen35-dense-direct":
            if temperature is not None and (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature)
                or temperature < 0
                or temperature > 4
            ):
                raise ValueError(
                    "Qwen3.5 temperature must be finite and between zero and four"
                )
            if stop_token_ids is not None:
                stop_token_ids = _olmoe_stop_token_ids(stop_token_ids)
            if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
                raise ValueError("Qwen3.5 seed must be an unsigned 64-bit integer")
        elif selected.id == "openvino-direct":
            if temperature is not None and (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature)
                or temperature < 0
                or temperature > 4
                or 0 < temperature < 0.01
            ):
                raise ValueError("OpenVINO temperature must be zero or in [0.01, 4]")
            if seed is not None:
                raise ValueError(
                    "seeded generation is not supported by the OpenVINO CPU worker"
                )
        elif seed is not None:
            raise ValueError("seed is currently supported only by olmoe-direct")
        return {
            "temperature": temperature,
            "stop_token_ids": stop_token_ids,
            "seed": seed,
            "top_p": top_p,
            "top_k": top_k,
            "stop_strings": stop_strings or (),
        }

    def select_provider(
        self, provider_id: str, *, allow_external: bool = False
    ) -> ModelProvider:
        if provider_id == "auto":
            for candidate_id in self.route_order(allow_external=allow_external):
                provider = self.providers[candidate_id]
                with _approve_model_egress(allow_external):
                    available = provider.available()
                if available:
                    return provider
            return self.providers["local"]

        provider = self.providers.get(provider_id)
        if provider is None:
            known = ", ".join(["auto", *sorted(self.providers)])
            raise ValueError(
                f"Unknown model provider '{provider_id}'. Known providers: {known}"
            )
        if not provider.local and not allow_external:
            raise ProviderConfigurationError(
                f"Provider '{provider_id}' crosses the local data boundary. "
                "Pass allow_external=true to use it."
            )
        return provider

    def route_order(self, *, allow_external: bool) -> list[str]:
        policies = self.policies()["routes"]
        configured = policies.get(self.routing_policy, policies["local-first"])
        if allow_external:
            return list(configured)
        return [
            provider_id
            for provider_id in configured
            if self.providers[provider_id].local
        ]

    def select_fallback(self, failed_provider_id: str) -> ModelProvider | None:
        if self.fallback_policy == "none":
            return None
        fallback = self.providers.get("local")
        if fallback and fallback.id != failed_provider_id:
            return fallback
        return None


class Qwen3MoeDirectProvider(BaseProvider):
    """Run Qwen3-MoE with layerwise dense weights and leased disk experts.

    Opt-in: nothing routes here implicitly. The provider is used when a run or
    chat asks for it by id, and it is only available when a GGUF file is set.
    """

    id = "qwen3moe-direct"
    label = "Qwen3-MoE Direct"
    local = True
    network = False
    default_model = "qwen3-coder-30b-a3b"
    privacy_warning = "Runs the configured Qwen3-MoE GGUF entirely on this machine."

    def __init__(self) -> None:
        self.gguf_path = os.environ.get("OPENAGENT_QWEN3MOE_GGUF", "").strip()
        self.cache_gb = _olmoe_environment_float(
            "OPENAGENT_QWEN3MOE_EXPERT_CACHE_GB", 1.0, minimum=0.25, maximum=8.0
        )
        self.context_tokens = env_int_clamped(
            "OPENAGENT_QWEN3MOE_CONTEXT", 2048, minimum=16, maximum=8192
        )
        self.max_output_tokens = env_int_clamped(
            "OPENAGENT_QWEN3MOE_MAX_OUTPUT", 256, minimum=1, maximum=4096
        )
        self.io_mode = (
            os.environ.get("OPENAGENT_QWEN3MOE_IO_MODE", "mmap").strip().lower()
        )
        if self.io_mode not in {"buffered", "mmap", "direct", "uring"}:
            self.io_mode = "mmap"
        self.weight_storage = (
            os.environ.get("OPENAGENT_QWEN3MOE_WEIGHT_STORAGE", "file-backed")
            .strip()
            .lower()
        )
        self._configuration_error = (
            "OPENAGENT_QWEN3MOE_WEIGHT_STORAGE must be file-backed"
            if self.weight_storage != "file-backed"
            else ""
        )
        self._decoder: Any = None
        self._tokenizer: Any = None
        self._lock = threading.RLock()
        # Generation lease (cross-thread releasable); _lock only guards state.
        self._generation_lock = threading.Lock()
        self._close_epoch = 0
        self.close_notes: list[str] = []

    def available(self) -> bool:
        if self._configuration_error or self.weight_storage != "file-backed":
            return False
        path = Path(self.gguf_path) if self.gguf_path else None
        if path is None or path.is_symlink() or not path.is_file():
            return False
        try:
            from .adaptive_engine.residency.nvme_storage import require_nvme_path

            require_nvme_path(path)
            return True
        except (OSError, RuntimeError, ValueError):
            return False

    def close(self) -> None:
        def close_decoder() -> None:
            decoder = self._decoder
            self._decoder = None
            self._tokenizer = None
            if decoder is not None:
                decoder.close()

        _close_after_generation(self, close_decoder)

    def _load(self):
        if self._configuration_error or self.weight_storage != "file-backed":
            raise ProviderConfigurationError(
                self._configuration_error
                or "Qwen3-MoE serving requires file-backed weights"
            )
        if self._decoder is None:
            from .adaptive_engine.families.qwen3moe.qwen3moe_decoder import (
                ByteLevelBPE,
                Qwen3MoeDecoder,
            )

            self._decoder = Qwen3MoeDecoder(
                self.gguf_path,
                context=self.context_tokens,
                expert_cache_bytes=int(self.cache_gb * (1 << 30)),
                io_mode=self.io_mode,
                weight_storage=self.weight_storage,
            )
            self._tokenizer = ByteLevelBPE(self._decoder.gguf)
        return self._decoder, self._tokenizer

    def stream_complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        cancelled=None,
        max_output_tokens: int | None = None,
    ) -> Iterator[StreamChunk]:
        """Yield text as tokens are produced. Emits only whole UTF-8 characters."""
        if not self.available():
            raise ProviderUnavailableError(
                "Set OPENAGENT_QWEN3MOE_GGUF to a Qwen3-MoE GGUF file to use the Qwen3-MoE direct provider."
            )
        from .adaptive_engine.families.qwen3moe.qwen3moe_decoder import chat_prompt

        started = time.perf_counter()
        name = model or self.default_model
        with self._generation_lock:
            cancelled = _generation_cancel(self, cancelled)
            with self._lock:
                decoder, tokenizer = self._load()
            prompt_ids = tokenizer.encode(chat_prompt(messages))
            budget = min(
                self.max_output_tokens,
                _clamped_output_limit(max_output_tokens),
                decoder.context - len(prompt_ids),
            )
            if budget <= 0:
                raise ProviderUnavailableError(
                    "The prompt does not fit the Qwen3-MoE context window."
                )
            produced: list[int] = []
            emitted = ""
            text_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            first_ms: float | None = None
            for token in decoder.generate_iter(
                prompt_ids, max_new_tokens=budget, cancelled=cancelled
            ):
                if first_ms is None:
                    first_ms = round((time.perf_counter() - started) * 1000, 3)
                produced.append(token)
                delta = text_decoder.decode(tokenizer.decode_bytes([token]))
                emitted += delta
                if delta:
                    yield StreamChunk(self.id, name, delta, False, {})
            tail = text_decoder.decode(b"", final=True)
            if tail:
                emitted += tail
                yield StreamChunk(self.id, name, tail, False, {})
        was_cancelled = bool(cancelled is not None and cancelled())
        if not was_cancelled and not emitted.strip():
            raise ProviderUnavailableError(
                "Qwen3-MoE completed without producing text."
            )
        yield StreamChunk(
            self.id,
            name,
            "",
            True,
            {
                "network": False,
                "offline": True,
                "engine": "openagent-qwen3moe-streaming",
                "weight_storage": decoder.weight_storage,
                "dense_weight_policy": "one-active-layer"
                if decoder.weight_storage == "file-backed"
                else "resident",
                "expert_io_mode": decoder.store.io_mode,
                "expert_cache_resident_bytes": decoder.store.status()["resident_bytes"],
                "checkpoint_bytes": decoder.gguf.size,
                "storage_tier": "nvme",
                "prompt_tokens": len(prompt_ids),
                "output_tokens": len(produced),
                "first_token_ms": first_ms,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "cancelled": was_cancelled,
            },
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        cancelled=None,
        max_output_tokens: int | None = None,
    ) -> ModelResult:
        parts: list[str] = []
        final: StreamChunk | None = None
        for chunk in self.stream_complete(
            messages,
            model=model,
            cancelled=cancelled,
            max_output_tokens=max_output_tokens,
        ):
            if chunk.done:
                final = chunk
            else:
                parts.append(chunk.content)
        if final is None:
            raise ProviderUnavailableError(
                "Qwen3-MoE stream ended without a completion event."
            )
        if final.metadata.get("cancelled"):
            raise ExecutionCancelled("Qwen3-MoE generation was cancelled")
        return ModelResult(self.id, final.model, "".join(parts), dict(final.metadata))


def _olmoe_prompt(messages: list[dict[str, str]]) -> str:
    """Render OLMoE-Instruct's user/assistant turn structure."""
    parts = ["|||IP_ADDRESS|||"]
    rendered: list[tuple[str, str]] = []
    for message in messages:
        role = message.get("role")
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"unsupported OLMoE message role: {role}")
        rendered.append((str(role), content))
    if not rendered or rendered[-1][0] != "user":
        raise ValueError("OLMoE completion requires a final user message")
    previous = ""
    for role, content in rendered:
        if role == "system":
            if previous:
                raise ValueError(
                    "OLMoE system messages must precede conversation turns"
                )
            parts.append(f"<|system|>\n{content}\n")
        elif role == "user":
            if previous not in {"", "system", "assistant"}:
                raise ValueError("OLMoE user and assistant messages must alternate")
            parts.append(f"<|user|>\n{content}\n")
        else:
            if previous != "user":
                raise ValueError("OLMoE user and assistant messages must alternate")
            parts.append(f"<|assistant|>\n{content}|||IP_ADDRESS|||\n")
        previous = role
    parts.append("<|assistant|>\n")
    return "".join(parts)


def _olmoe_storage_roots(value: str) -> dict[str, Path]:
    if not value.strip():
        return {}
    try:
        payload = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("OPENAGENT_OLMOE_STORAGE_ROOTS must be a JSON object") from exc
    if not isinstance(payload, dict):
        raise ValueError("OPENAGENT_OLMOE_STORAGE_ROOTS must be a JSON object")
    roots: dict[str, Path] = {}
    for name, raw_path in payload.items():
        if not isinstance(name, str) or not name or "/" in name or "\\" in name:
            raise ValueError("OLMoE storage root names must be simple identifiers")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("OLMoE storage root paths must be non-empty strings")
        roots[name] = Path(raw_path).expanduser().resolve(strict=True)
        if not roots[name].is_dir():
            raise ValueError(f"OLMoE storage root is not a directory: {roots[name]}")
    return roots


def _olmoe_positive_budget(value: str, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer byte budget") from exc
    if parsed <= 0 or parsed > 2**63 - 1:
        raise ValueError(f"{name} must be a positive integer byte budget")
    return parsed


def _olmoe_stop_token_ids(value) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError("stop_token_ids must be an iterable of nonnegative token IDs")
    try:
        values = tuple(islice(iter(value), 257))
    except TypeError as exc:
        raise ValueError(
            "stop_token_ids must be an iterable of nonnegative token IDs"
        ) from exc
    if len(values) > 256:
        raise ValueError("stop_token_ids must contain at most 256 token IDs")
    if any(type(token_id) is not int or token_id < 0 for token_id in values):
        raise ValueError("stop_token_ids must contain nonnegative integer token IDs")
    return values


def _olmoe_stop_strings(value) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError("stop_strings must be a bounded iterable of nonempty strings")
    try:
        values = tuple(islice(iter(value), 33))
    except TypeError as exc:
        raise ValueError(
            "stop_strings must be a bounded iterable of nonempty strings"
        ) from exc
    if len(values) > 32 or any(
        type(item) is not str or not item or "\x00" in item for item in values
    ):
        raise ValueError(
            "stop_strings must contain at most 32 nonempty strings of at most 256 UTF-8 bytes"
        )
    try:
        if any(len(item.encode("utf-8", errors="strict")) > 256 for item in values):
            raise ValueError(
                "stop_strings must contain at most 32 nonempty strings of at most 256 UTF-8 bytes"
            )
    except UnicodeEncodeError as exc:
        raise ValueError("stop_strings must contain valid Unicode strings") from exc
    if len(set(values)) != len(values):
        raise ValueError("stop_strings must not contain duplicates")
    return values


def _trim_at_stop_string(text: str, stop_strings: tuple[str, ...]) -> str:
    positions = [
        position for stop in stop_strings if (position := text.find(stop)) >= 0
    ]
    return text[: min(positions)] if positions else text


class _StopStringFilter:
    """Hold possible stop prefixes so streamed chunks never expose them."""

    def __init__(self, stop_strings: tuple[str, ...]) -> None:
        self.stop_strings = stop_strings
        self.pending = ""

    def push(self, text: str) -> tuple[str, bool]:
        if not self.stop_strings:
            return text, False
        self.pending += text
        matches = [(self.pending.find(stop), stop) for stop in self.stop_strings]
        matches = [(position, stop) for position, stop in matches if position >= 0]
        if matches:
            position, _ = min(matches, key=lambda item: item[0])
            safe = self.pending[:position]
            self.pending = ""
            return safe, True
        held = 0
        maximum = min(len(self.pending), max(map(len, self.stop_strings)) - 1)
        for length in range(1, maximum + 1):
            suffix = self.pending[-length:]
            if any(stop.startswith(suffix) for stop in self.stop_strings):
                held = length
        if held:
            safe, self.pending = self.pending[:-held], self.pending[-held:]
        else:
            safe, self.pending = self.pending, ""
        return safe, False

    def finish(self) -> str:
        pending, self.pending = self.pending, ""
        return pending


def _olmoe_safetensors(root: Path) -> tuple[tuple[Path, ...], int]:
    """Inventory all ordinary checkpoint shards, including nested shard layouts."""
    resolved_root = Path(root).resolve(strict=True)
    shards = []
    total = 0
    for candidate in resolved_root.rglob("*.safetensors"):
        if candidate.is_symlink():
            raise ValueError("OLMoE checkpoint shards must not be symbolic links")
        resolved = candidate.resolve(strict=True)
        if not is_within(resolved, resolved_root):
            raise ValueError("OLMoE checkpoint shard escapes its admitted directory")
        if not resolved.is_file():
            raise ValueError("OLMoE checkpoint shard is not a regular file")
        total += resolved.stat().st_size
        shards.append(resolved)
    if not shards:
        raise ValueError("OLMoE checkpoint has no SafeTensors shards")
    return tuple(sorted(shards)), total


def _olmoe_nonempty_path(value: str, name: str) -> Path:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a non-empty path")
    return Path(value).expanduser().resolve(strict=True)


def chunk_text(text: str, *, size: int = 80) -> Iterator[str]:
    if not text:
        return
    for start in range(0, len(text), size):
        yield text[start : start + size]


def provider_request_options(messages: list[dict[str, str]]) -> dict[str, Any]:
    active = active_runtime_options()
    if active is not None:
        return active
    task = infer_task(messages)
    return model_request_options(
        task=task,
        prompt_tokens=estimate_messages_tokens(messages),
        low_latency=True,
    )


def chat_completion_content(response: dict[str, Any]) -> str:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ProviderUnavailableError(
            "Provider response contained no completion choices."
        )
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ProviderUnavailableError(
            "Provider response choice has no message object."
        )
    content = message.get("content")
    if isinstance(content, str) and content:
        return content
    # "content": null is legal only for tool-call messages.
    if message.get("tool_calls") and content in (None, ""):
        return ""
    raise ProviderUnavailableError("Provider returned an empty completion message.")


def delta_content(item: dict[str, Any]) -> str:
    choices = item.get("choices") if isinstance(item, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else None
    delta = first.get("delta") if isinstance(first, dict) else None
    content = delta.get("content") if isinstance(delta, dict) else None
    return content if isinstance(content, str) else ""


def _openai_embedding_vectors(data: Any) -> list[list[float]]:
    """Return OpenAI-style embedding vectors in input order (the one parser).

    Providers may answer out of order but label every item with its input
    ``index``; vectors are re-ordered by it so they stay aligned with the texts.
    """
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ProviderUnavailableError(
            "Embedding provider returned malformed data items."
        )
    indexes = [item.get("index") for item in data]
    if any(index is not None for index in indexes):
        if any(type(index) is not int for index in indexes) or sorted(indexes) != list(
            range(len(data))
        ):
            raise ProviderUnavailableError(
                "Embedding provider returned inconsistent item indexes."
            )
        data = sorted(data, key=lambda item: item["index"])
    vectors: list[list[float]] = []
    for item in data:
        raw = item.get("embedding", [])
        if not isinstance(raw, list):
            raise ProviderUnavailableError(
                "Embedding provider returned a malformed embedding."
            )
        try:
            vectors.append([float(value) for value in raw])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ProviderUnavailableError(
                "Embedding provider returned a nonnumeric vector value."
            ) from exc
    return vectors


def local_http_available(url: str, *, timeout: float = 0.35) -> bool:
    try:
        response = EgressClient().fetch(
            url,
            approved=_external_approval.get(),
            allow_loopback=True,
            purpose="model provider availability",
            timeout_seconds=timeout,
            max_response_bytes=1024 * 1024,
            max_redirects=0,
            headers={"Accept": "application/json"},
        )
        return 200 <= response.status < 300
    except Exception:
        return False


def model_name_matches(requested: str, available: str) -> bool:
    left = normalize_model_name(requested).lower()
    right = normalize_model_name(available).lower()
    if not left or not right:
        return False
    return (
        left == right
        or f"{left}:latest" == right
        or left == right.removesuffix(":latest")
    )


def preferred_ollama_models() -> list[str]:
    return [
        CPU_MODEL_STACK["chat"],
        CPU_MODEL_STACK["speed"],
        CPU_MODEL_STACK["code"],
        CPU_MODEL_STACK["research"],
        CPU_MODEL_STACK["extraction"],
        CPU_MODEL_STACK["low_code"],
        CPU_MODEL_STACK["high_research"],
    ]


def normalize_model_name(model_name: str | None) -> str:
    value = str(model_name or "").strip()
    aliases = {
        "phi4-mini:3.8b-instruct-q4_k_m": "phi4-mini",
        "qwen2.5-coder:3b-instruct-q4_k_m": "qwen2.5-coder:3b",
        "gemma3:2b-it-q4_k_m": "gemma3:2b",
        "deepseek-coder:1.3b-instruct-q4_k_m": "deepseek-coder:1.3b",
        "llama3.2:3b-instruct-q4_k_m": "llama3.2:3b",
        "qwen2.5:7b-instruct-q4_k_m": "qwen2.5:7b",
    }
    lower = value.lower()
    if lower.endswith(":latest"):
        lower_without_latest = lower.removesuffix(":latest")
        return aliases.get(lower_without_latest, value.removesuffix(":latest"))
    return aliases.get(lower, value)


def get_json(url: str, *, timeout_seconds: float) -> dict[str, Any]:
    response = EgressClient().fetch(
        url,
        approved=_external_approval.get(),
        allow_loopback=True,
        purpose="model provider discovery",
        timeout_seconds=timeout_seconds,
        max_response_bytes=4 * MIB,
        max_redirects=0,
        headers={"Accept": "application/json"},
    )
    _require_model_http_success(response.status)
    return _json_object(json.loads(response.body.decode("utf-8")))


def _json_object(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProviderUnavailableError(
            f"Model provider returned a JSON {type(value).__name__}, not an object."
        )
    return value


def _provider_record(value: Any) -> dict[str, Any]:
    """An OpenAI-compatible error record must not end in a successful reply."""
    item = _json_object(value)
    if item.get("error"):
        raise ProviderUnavailableError(
            "Model provider reported an error during the stream."
        )
    return item


def _require_model_http_success(status: int) -> None:
    if not 200 <= status < 300:
        raise ProviderUnavailableError(f"Model provider returned HTTP {status}.")


class _ModelStreamCancelled(Exception):
    pass


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str],
    timeout_seconds: float | None = None,
    cancelled=None,
) -> dict[str, Any]:
    request_timeout = (
        model_timeout_seconds() if timeout_seconds is None else timeout_seconds
    )
    response = EgressClient().fetch(
        url,
        approved=_external_approval.get(),
        allow_loopback=True,
        purpose="model provider completion",
        method="POST",
        body=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        timeout_seconds=request_timeout,
        max_timeout_seconds=request_timeout,
        cancelled=cancelled,
        max_response_bytes=MODEL_RESPONSE_MAX_BYTES,
        max_redirects=0,
    )
    _require_model_http_success(response.status)
    return _json_object(json.loads(response.body.decode("utf-8")))


def _stream_model_lines(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str],
    cancelled=None,
) -> Iterator[str]:
    if cancelled is not None and not callable(cancelled):
        raise ValueError("model stream cancellation must be callable")
    events: Queue[tuple[str | None, BaseException | None]] = Queue(maxsize=64)
    stream_cancelled = threading.Event()
    request_cancelled = threading.Event()
    approved = _external_approval.get()
    # The worker thread starts with an empty context, so the request-local
    # timeout override must be read here, on the caller's thread.
    request_timeout = model_timeout_seconds()

    def publish(line: str | None, error: BaseException | None = None) -> None:
        while not stream_cancelled.is_set():
            try:
                events.put((line, error), timeout=0.1)
                return
            except Full:
                continue
        raise _ModelStreamCancelled()

    def fetch_lines() -> None:
        try:
            response = EgressClient().fetch(
                url,
                approved=approved,
                allow_loopback=True,
                purpose="model provider streaming",
                method="POST",
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", **headers},
                timeout_seconds=request_timeout,
                max_timeout_seconds=request_timeout,
                max_response_bytes=MODEL_RESPONSE_MAX_BYTES,
                max_redirects=0,
                on_line=lambda line: publish(line),
                # The caller's predicate is polled only by the consumer thread
                # below. Egress may read this event from both its socket reader
                # and cancellation watcher, so never hand it an arbitrary
                # caller callback.
                cancelled=request_cancelled.is_set,
            )
            _require_model_http_success(response.status)
        except _ModelStreamCancelled:
            return
        except InterruptedError as exc:
            if request_cancelled.is_set():
                try:
                    publish(None, ExecutionCancelled("model provider stream cancelled"))
                except _ModelStreamCancelled:
                    pass
            elif not stream_cancelled.is_set():
                try:
                    publish(None, exc)
                except _ModelStreamCancelled:
                    pass
        except Exception as exc:
            if not stream_cancelled.is_set():
                try:
                    publish(None, exc)
                except _ModelStreamCancelled:
                    pass
        finally:
            if not stream_cancelled.is_set():
                try:
                    publish(None)
                except _ModelStreamCancelled:
                    pass

    threading.Thread(
        target=fetch_lines, daemon=True, name="model-provider-stream"
    ).start()
    try:
        while True:
            try:
                line, error = events.get(timeout=0.1)
            except Empty:
                if cancelled is not None:
                    try:
                        if cancelled():
                            request_cancelled.set()
                            stream_cancelled.set()
                            raise ExecutionCancelled("model provider stream cancelled")
                    except ExecutionCancelled:
                        raise
                    except BaseException as exc:
                        request_cancelled.set()
                        stream_cancelled.set()
                        raise ExecutionCancelled(
                            "model stream cancellation callback failed"
                        ) from exc
                continue
            if error is not None:
                raise error
            if line is None:
                break
            yield line
    finally:
        request_cancelled.set()
        stream_cancelled.set()


def stream_json_lines(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str],
    cancelled=None,
) -> Iterator[dict[str, Any]]:
    for line in _closing_provider_stream(
        _stream_model_lines(
            url,
            payload,
            headers=headers,
            cancelled=cancelled,
        )
    ):
        raw = line.strip()
        if raw:
            yield _json_object(json.loads(raw))


def stream_sse_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str],
    cancelled=None,
) -> Iterator[dict[str, Any]]:
    done_seen = False
    bare_terminal_seen = False
    for line in _closing_provider_stream(
        _stream_model_lines(
            url,
            payload,
            headers=headers,
            cancelled=cancelled,
        )
    ):
        raw = line.strip()
        if not raw:
            continue
        if raw.startswith(":") or raw.startswith(("event:", "id:", "retry:")):
            # SSE comments and control fields do not carry model payload.
            continue
        if raw.startswith("data:"):
            data = raw[5:].lstrip()
            if data == "[DONE]":
                done_seen = True
                yield {"done": True}
                break
            yield _provider_record(json.loads(data))
        else:
            # Some local OpenAI-compatible servers emit bare JSONL records.
            # Keep that supported when they provide their own done record.
            item = _provider_record(json.loads(raw))
            bare_terminal_seen = bare_terminal_seen or (
                isinstance(item, dict) and item.get("done") is True
            )
            yield item
    if not done_seen and not bare_terminal_seen:
        raise ProviderUnavailableError(
            "OpenAI-compatible stream ended without a [DONE] marker or bare-JSON done record"
        )


def model_timeout_seconds() -> float:
    override = _model_timeout_override.get()
    if override is not None:
        return override
    try:
        return max(
            5.0,
            min(900.0, float(os.environ.get("OPENAGENT_MODEL_TIMEOUT_SECONDS", "35"))),
        )
    except ValueError:
        return 35.0


def vision_model_timeout_seconds() -> float:
    try:
        configured = float(os.environ.get("OPENAGENT_VISION_TIMEOUT_SECONDS", "180"))
    except ValueError:
        configured = 180.0
    return max(model_timeout_seconds(), min(900.0, max(30.0, configured)))


def runtime_settings_snapshot() -> dict[str, Any]:
    from .adaptive_engine.residency.nvme_residency import idle_trim_delay_seconds

    return {
        "ollama_url": os.environ.get("OPENAGENT_OLLAMA_URL", "http://127.0.0.1:11434"),
        "ollama_model": normalize_model_name(
            os.environ.get("OPENAGENT_OLLAMA_MODEL", CPU_MODEL_STACK["chat"])
        ),
        "llamacpp_url": os.environ.get(
            "OPENAGENT_LLAMACPP_URL", "http://127.0.0.1:8080"
        ),
        "llamacpp_model": normalize_model_name(
            os.environ.get("OPENAGENT_LLAMACPP_MODEL", CPU_MODEL_STACK["chat"])
        ),
        "chat_model": normalize_model_name(
            os.environ.get("OPENAGENT_SMOOTH_CHAT_MODEL", CPU_MODEL_STACK["chat"])
        ),
        "code_model": normalize_model_name(
            os.environ.get("OPENAGENT_SMOOTH_CODE_MODEL", CPU_MODEL_STACK["code"])
        ),
        "research_model": normalize_model_name(
            os.environ.get(
                "OPENAGENT_SMOOTH_RESEARCH_MODEL", CPU_MODEL_STACK["research"]
            )
        ),
        "voice_model": os.environ.get(
            "OPENAGENT_SMOOTH_VOICE_ENGINE", CPU_MODEL_STACK["voice"]
        ),
        "speed_model": os.environ.get(
            "OPENAGENT_SMOOTH_SPEED_MODEL", CPU_MODEL_STACK["speed"]
        ),
        "low_resource_code_model": os.environ.get(
            "OPENAGENT_SMOOTH_LOW_CODE_MODEL", CPU_MODEL_STACK["low_code"]
        ),
        "extraction_model": os.environ.get(
            "OPENAGENT_SMOOTH_EXTRACTION_MODEL", CPU_MODEL_STACK["extraction"]
        ),
        "high_context_research_model": os.environ.get(
            "OPENAGENT_SMOOTH_HIGH_RESEARCH_MODEL", CPU_MODEL_STACK["high_research"]
        ),
        "quantization_mode": os.environ.get("OPENAGENT_QUANTIZATION_MODE", "auto"),
        "target_ram_gb": os.environ.get("OPENAGENT_TOTAL_RAM_GB", ""),
        "model_timeout_seconds": model_timeout_seconds(),
        "model_idle_trim_seconds": idle_trim_delay_seconds(),
        "openvino_model_dir": os.environ.get("OPENAGENT_OPENVINO_MODEL_DIR", ""),
        "openvino_device": "CPU",
        "openvino_model_id": os.environ.get(
            "OPENAGENT_OPENVINO_MODEL_ID", "openagent-direct-chat"
        ),
        "olmoe_model_dir": os.environ.get("OPENAGENT_OLMOE_MODEL_DIR", ""),
        "olmoe_manifest": os.environ.get("OPENAGENT_OLMOE_MANIFEST", ""),
        "olmoe_native_library": os.environ.get("OPENAGENT_OLMOE_NATIVE_LIBRARY", ""),
        "olmoe_expert_cache_gb": str(
            _olmoe_environment_float(
                "OPENAGENT_OLMOE_EXPERT_CACHE_GB", 3.0, minimum=0.25, maximum=8.0
            )
        ),
        "olmoe_context": str(
            env_int_clamped("OPENAGENT_OLMOE_CONTEXT", 4096, minimum=1, maximum=32768)
        ),
        "olmoe_native_max_resident_bytes": str(
            _olmoe_environment_budget(
                "OPENAGENT_OLMOE_NATIVE_MAX_RESIDENT_BYTES", 8 * 1024**3, 8 * 1024**3
            )
        ),
        "olmoe_native_max_edge_resident_bytes": str(
            _olmoe_environment_budget(
                "OPENAGENT_OLMOE_NATIVE_MAX_EDGE_RESIDENT_BYTES",
                2 * 1024**3,
                2 * 1024**3,
            )
        ),
        "olmoe_native_max_transfer_bytes": str(
            _olmoe_environment_budget(
                "OPENAGENT_OLMOE_NATIVE_MAX_TRANSFER_BYTES", 1024**3, 1024**3
            )
        ),
        "olmoe_native_max_staging_bytes": str(
            _olmoe_environment_budget(
                "OPENAGENT_OLMOE_NATIVE_MAX_STAGING_BYTES", 2 * 1024**3, 2 * 1024**3
            )
        ),
        "olmoe_native_max_conversion_bytes": str(
            _olmoe_environment_budget(
                "OPENAGENT_OLMOE_NATIVE_MAX_CONVERSION_BYTES", 2 * 1024**3, 2 * 1024**3
            )
        ),
        "olmoe_weight_storage": os.environ.get(
            "OPENAGENT_OLMOE_WEIGHT_STORAGE", "file-backed"
        ),
        "olmoe_io_mode": os.environ.get("OPENAGENT_OLMOE_IO_MODE", "direct"),
        "olmoe_prefetch_workers": str(
            env_int_clamped(
                "OPENAGENT_OLMOE_PREFETCH_WORKERS", 2, minimum=1, maximum=16
            )
        ),
        "olmoe_prefetch_depth": str(
            max(
                env_int_clamped(
                    "OPENAGENT_OLMOE_PREFETCH_WORKERS", 2, minimum=1, maximum=16
                ),
                env_int_clamped(
                    "OPENAGENT_OLMOE_PREFETCH_DEPTH", 8, minimum=1, maximum=1024
                ),
            )
        ),
        "olmoe_storage_roots": os.environ.get("OPENAGENT_OLMOE_STORAGE_ROOTS", ""),
        "qwen3moe_gguf": os.environ.get("OPENAGENT_QWEN3MOE_GGUF", ""),
        "qwen3moe_expert_cache_gb": str(
            _olmoe_environment_float(
                "OPENAGENT_QWEN3MOE_EXPERT_CACHE_GB", 1.0, minimum=0.25, maximum=8.0
            )
        ),
        "qwen3moe_context": str(
            env_int_clamped(
                "OPENAGENT_QWEN3MOE_CONTEXT", 2048, minimum=16, maximum=8192
            )
        ),
        "qwen3moe_io_mode": os.environ.get("OPENAGENT_QWEN3MOE_IO_MODE", "mmap"),
        "qwen3moe_weight_storage": os.environ.get(
            "OPENAGENT_QWEN3MOE_WEIGHT_STORAGE", "file-backed"
        ),
        "privacy_boundary": "Runtime settings update only the local OpenAgent process environment.",
    }
