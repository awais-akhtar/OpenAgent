"""HTTP route helpers for the local OpenAgent server.

The stdlib server remains the runtime entrypoint, but domain route modules can
now own URL contracts incrementally. This lets server.py become a facade without
forcing a framework migration or breaking existing desktop/web URLs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from importlib import import_module
from typing import Any, Mapping
from urllib.parse import unquote

from .request_parsing import (
    as_float as as_float,
    as_int as as_int,
    choice as choice,
    decode_audio_base64 as decode_audio_base64,
    finite_float as finite_float,
    strict_int as strict_int,
)


def parse_bool(value: object, default: bool) -> bool:
    """Read a request flag: missing keeps the default; strings accept 1/true/yes/on."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    # A list or object is not an answer, and must never switch an approval flag on.
    return bool(value) if isinstance(value, (int, float)) else default


def first_query_value(params: Mapping[str, list[str]], key: str) -> str:
    """Return the first query value, or an empty string when it is absent."""
    values = params.get(key) or []
    return values[0] if values else ""


def decoded_path_identifier(path: str, prefix: str, suffix: str = "") -> str | None:
    """Decode one route's identifier between its known prefix and action suffix.

    Route handlers retain any domain-specific checks (for example, whether an
    identifier may contain a slash) after using this shared URL decoding step.
    """
    if not path.startswith(prefix):
        return None
    remainder = path.removeprefix(prefix)
    if suffix:
        if not remainder.endswith(suffix):
            return None
        remainder = remainder.removesuffix(suffix)
    return unquote(remainder)


def optional_query_value(params: Mapping[str, list[str]], key: str) -> str | None:
    """Return the first non-empty query value, or None when it is absent."""
    values = params.get(key) or ()
    value = values[0] if values else None
    return value or None


@dataclass(frozen=True)
class JsonRouteResult:
    """A JSON payload plus status code returned by a route module."""

    payload: dict[str, Any]
    status: HTTPStatus = HTTPStatus.OK
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BinaryRouteResult:
    """A protected binary download with a server-selected safe filename."""

    body: bytes
    content_type: str
    filename: str
    status: HTTPStatus = HTTPStatus.OK


@dataclass(frozen=True)
class StreamRouteResult:
    """An event iterator returned by a streaming domain route."""

    events: Any
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ServerSentEvent:
    """A protocol-specific SSE frame; generic chat events remain JSON encoded."""

    data: Any
    event: str | None = None
    raw_data: bool = False
    terminal: bool = False
    # The SSE ``id:`` field, so a client can resume after the last event it saw.
    id: str | None = None
    # A non-empty comment is sent as a ``: text`` line with no data (keepalive).
    comment: str = ""


DOMAIN_ROUTE_MODULES: tuple[str, ...] = (
    "health_routes",
    "core_routes",
    "integrations_routes",
    "chat_routes",
    "agents_routes",
    "workflows_routes",
    "knowledge_routes",
    "semantic_routes",
    "media_routes",
    "local_ai_routes",
    "enterprise_routes",
    "developer_routes",
    "legacy_attribution_routes",
    "security_routes",
    "calendar_routes",
    "communication_routes",
    "assistant_routes",
    "personal_os_routes",
    "production_routes",
    "twin_routes",
    "fact_provenance_routes",
    "vault_routes",
    "scraper_routes",
    "research_routes",
    "finetune_routes",
    "workspace_routes",
    "auth_routes",
    "document_routes",
    "draft_routes",
    "worker_routes",
    "vector_routes",
    "advanced_rag_routes",
    "inference_routes",
    "ultra_model_routes",
    "adaptive_engine_routes",
    "contacts_routes",
    "backup_routes",
    "model_cookbook_routes",
    "document_processing_routes",
    "image_studio_routes",
    "scheduler_routes",
    "terminal_routes",
    "mcp_runtime_routes",
    "tool_runtime_routes",
    "compute_routes",
    "agent_bridge_routes",
    "skill_routes",
    "conversation_routes",
    "identity_routes",
    "science_routes",
    "codebase_routes",
    "voice_routes",
    "advanced_routes",
    "model_serve_routes",
    "voice_conversation_routes",
)


def route_contracts() -> list[dict[str, Any]]:
    """Return the declared HTTP contract for every domain route module."""

    contracts: list[dict[str, Any]] = []
    for module_name in DOMAIN_ROUTE_MODULES:
        module = import_module(f"{__name__}.{module_name}")
        contracts.append(module.contract())
    return contracts
