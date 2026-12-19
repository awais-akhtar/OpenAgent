"""Chat, conversation, artifact, and streaming HTTP handlers."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

from ..domain.chat.chat import ChatService
from ..domain.chat.chat_artifacts import ChatArtifactService
from ..model_gateway import ProviderConfigurationError
from ..infrastructure.persistence.storage import OpenAgentStore
from . import JsonRouteResult, StreamRouteResult, decoded_path_identifier
from .request_parsing import bad_request, finite_float, strict_int
from ._contracts import route_contract

ROUTE_GROUP = "chat"
ROUTES = (
    ("GET", "/api/conversations"),
    ("GET", "/api/messages"),
    ("GET", "/api/conversation/messages"),
    ("GET", "/api/chat/search"),
    ("GET", "/api/chat/export"),
    ("GET", "/api/chat/replay"),
    ("POST", "/api/chat"),
    ("POST", "/api/chat/stream"),
    ("POST", "/api/chat/branch"),
    ("POST", "/api/chat/import"),
    ("POST", "/api/chat/artifact"),
    ("POST", "/api/chat/research-record"),
    ("GET", "/api/chat/attachments/{id}/source"),
)


def _sampling_options(payload: dict[str, Any]) -> dict[str, Any]:
    """The sampling controls a chat request carries, type- and range-checked; ValueError is a 400.

    A null value means "not set". The providers add their own narrower limits after this check.
    """
    options: dict[str, Any] = {}
    if payload.get("temperature") is not None:
        options["temperature"] = finite_float(payload["temperature"], "temperature")
        if not 0 <= options["temperature"] <= 4:
            raise ValueError("temperature must be between 0 and 4.")
    if payload.get("top_p") is not None:
        options["top_p"] = finite_float(payload["top_p"], "top_p")
        if not 0 < options["top_p"] <= 1:
            raise ValueError("top_p must be greater than 0 and at most 1.")
    if payload.get("top_k") is not None:
        options["top_k"] = strict_int(payload["top_k"], "top_k")
        if options["top_k"] < 0:
            raise ValueError("top_k must not be negative.")
    if payload.get("seed") is not None:
        options["seed"] = strict_int(payload["seed"], "seed")
        if not 0 <= options["seed"] < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer.")
    if payload.get("max_output_tokens") is not None:
        options["max_output_tokens"] = strict_int(
            payload["max_output_tokens"], "max_output_tokens"
        )
        if options["max_output_tokens"] <= 0:
            raise ValueError("max_output_tokens must be a positive integer.")
    for name in ("stop_token_ids", "stop_strings"):
        if payload.get(name) is not None:
            if not isinstance(payload[name], list):
                raise ValueError(f"{name} must be a list.")
            options[name] = payload[name]
    return options


def contract() -> dict[str, object]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class ChatRouteDependencies:
    store: OpenAgentStore
    chat: ChatService
    artifacts: ChatArtifactService
    first: Any
    parse_bool: Any
    parse_int: Any
    read_json: Any
    cancelled: Any = None
    auth_scope_owner: Any = None


def handle_get(
    path: str, query: str, deps: ChatRouteDependencies
) -> JsonRouteResult | None:
    params = parse_qs(query)
    owner = deps.auth_scope_owner() if callable(deps.auth_scope_owner) else ""
    owner = owner or "local"
    if path.startswith("/api/chat/attachments/") and path.endswith("/source"):
        asset_id = (
            decoded_path_identifier(path, "/api/chat/attachments/", "/source") or ""
        )
        if not asset_id:
            return JsonRouteResult(
                {"error": "attachment ID is required."}, HTTPStatus.BAD_REQUEST
            )
        try:
            source = deps.chat.read_code_attachment(
                asset_id,
                project=deps.first(params, "project") or "default",
                owner=owner,
            )
            return JsonRouteResult({"source": source})
        except ValueError as exc:
            return bad_request(exc)
    if path == "/api/conversations":
        return JsonRouteResult(
            {
                "conversations": deps.store.list_conversations(
                    project=deps.first(params, "project") or "default",
                    owner=owner,
                    limit=deps.parse_int(deps.first(params, "limit"), default=50),
                )
            }
        )
    if path in {"/api/messages", "/api/conversation/messages"}:
        conversation_id = deps.first(params, "conversation_id")
        if not conversation_id:
            return JsonRouteResult(
                {"error": "conversation_id is required."}, HTTPStatus.BAD_REQUEST
            )
        return JsonRouteResult(
            {
                "messages": deps.store.list_chat_messages(
                    conversation_id,
                    project=deps.first(params, "project") or "default",
                    owner=owner,
                )
            }
        )
    if path == "/api/chat/search":
        return JsonRouteResult(
            {
                "results": deps.chat.search(
                    deps.first(params, "q") or "",
                    project=deps.first(params, "project") or "default",
                    owner=owner,
                    limit=deps.parse_int(deps.first(params, "limit"), default=50),
                )
            }
        )
    if path in {"/api/chat/export", "/api/chat/replay"}:
        conversation_id = deps.first(params, "conversation_id")
        if not conversation_id:
            return JsonRouteResult(
                {"error": "conversation_id is required."}, HTTPStatus.BAD_REQUEST
            )
        try:
            if path.endswith("/export"):
                value = deps.chat.export_conversation(
                    conversation_id,
                    project=deps.first(params, "project") or "default",
                    owner=owner,
                    write_file=deps.parse_bool(
                        deps.first(params, "write_file"), default=True
                    ),
                )
                return JsonRouteResult({"export": value})
            return JsonRouteResult(
                {
                    "replay": deps.chat.replay(
                        conversation_id,
                        project=deps.first(params, "project") or "default",
                        owner=owner,
                    )
                }
            )
        except ValueError as exc:
            return bad_request(exc)
    return None


def handle_post(
    path: str, deps: ChatRouteDependencies
) -> JsonRouteResult | StreamRouteResult | None:
    if path not in {route_path for method, route_path in ROUTES if method == "POST"}:
        return None
    payload = deps.read_json()
    try:
        if path in {"/api/chat", "/api/chat/stream"}:
            content = str(payload.get("message", "")).strip()
            if not content:
                return JsonRouteResult(
                    {"error": "A message is required."}, HTTPStatus.BAD_REQUEST
                )
            arguments = {
                "conversation_id": str(payload.get("conversation_id") or "").strip()
                or None,
                "project": str(payload.get("project", "default")).strip() or "default",
                "provider": str(payload.get("provider", "local")).strip() or "local",
                "model": str(payload.get("model", "")).strip() or None,
                "allow_external": deps.parse_bool(
                    payload.get("allow_external"), default=False
                ),
                "attachments": payload.get("attachments")
                if isinstance(payload.get("attachments"), list)
                else [],
                "owner": (
                    deps.auth_scope_owner() if callable(deps.auth_scope_owner) else ""
                )
                or "local",
            }
            arguments.update(_sampling_options(payload))
            if path.endswith("/stream"):
                return StreamRouteResult(
                    deps.chat.stream(content, cancelled=deps.cancelled, **arguments)
                )
            if deps.cancelled is not None:
                arguments["cancelled"] = deps.cancelled
            return JsonRouteResult(
                deps.chat.send(content, **arguments), HTTPStatus.CREATED
            )
        if path == "/api/chat/artifact":
            artifact = deps.artifacts.render(
                title=str(payload.get("title", "OpenAgent document")),
                content=str(payload.get("content", "")),
                file_format=str(payload.get("format", "pdf")),
                project=str(payload.get("project", "default")) or "default",
                owner=(
                    deps.auth_scope_owner() if callable(deps.auth_scope_owner) else ""
                )
                or "local",
            )
            return JsonRouteResult({"artifact": artifact}, HTTPStatus.CREATED)
        if path == "/api/chat/research-record":
            result = deps.chat.record_research(
                str(payload.get("query", "")),
                str(payload.get("report", "")),
                conversation_id=str(payload.get("conversation_id", "")).strip() or None,
                project=str(payload.get("project", "default")).strip() or "default",
                sources=payload.get("sources")
                if isinstance(payload.get("sources"), list)
                else [],
                research_session_id=str(payload.get("research_session_id", "")).strip(),
                owner=(
                    deps.auth_scope_owner() if callable(deps.auth_scope_owner) else ""
                )
                or "local",
            )
            return JsonRouteResult(result, HTTPStatus.CREATED)
        if path == "/api/chat/branch":
            branch = deps.chat.branch(
                str(payload.get("conversation_id", "")).strip(),
                at_message_id=str(payload.get("at_message_id", "")).strip(),
                title=str(payload.get("title", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
                owner=(
                    deps.auth_scope_owner() if callable(deps.auth_scope_owner) else ""
                )
                or "local",
            )
            return JsonRouteResult({"branch": branch}, HTTPStatus.CREATED)
        imported = deps.chat.import_conversation(
            payload.get("conversation_export")
            if isinstance(payload.get("conversation_export"), dict)
            else payload,
            project=str(payload.get("project", "default")).strip() or "default",
            owner=(deps.auth_scope_owner() if callable(deps.auth_scope_owner) else "")
            or "local",
        )
        return JsonRouteResult({"imported": imported}, HTTPStatus.CREATED)
    except (ProviderConfigurationError, ValueError) as exc:
        return bad_request(exc)
