"""Conversation organization lifecycle routes."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

from ..domain.chat.conversation_organization import ConversationOrganization
from . import JsonRouteResult, decoded_path_identifier, strict_int
from .request_parsing import bad_request, not_found
from ._contracts import route_contract

ROUTE_GROUP = "conversation-organization"
ROUTES = (
    ("GET", "/api/conversations/organized"),
    ("GET", "/api/conversations/folders"),
    ("GET", "/api/conversations/{id}/branches"),
    ("GET", "/api/conversations/{id}/compactions"),
    ("POST", "/api/conversations/bulk"),
    ("POST", "/api/conversations/folders"),
    ("POST", "/api/conversations/{id}/compact"),
    ("PATCH", "/api/conversations/{id}"),
    ("DELETE", "/api/conversations/{id}"),
)


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class ConversationRouteDependencies:
    organization: ConversationOrganization
    first: Any
    parse_bool: Any
    parse_int: Any
    query_owner: Any
    payload_owner: Any
    read_json: Any
    owner_scope: Any = None


def _owner(deps: ConversationRouteDependencies, *, params=None, payload=None) -> str:
    if callable(deps.owner_scope):
        value = deps.owner_scope()
    elif payload is not None:
        value = deps.payload_owner(payload)
    elif params is not None:
        value = deps.query_owner(params)
    else:
        value = ""
    return str(value or "local").strip() or "local"


def handle_get(
    path: str, query: str, deps: ConversationRouteDependencies
) -> JsonRouteResult | None:
    if not path.startswith("/api/conversations"):
        return None
    params = parse_qs(query)
    project = deps.first(params, "project") or "default"
    owner = _owner(deps, params=params)
    try:
        if path == "/api/conversations/organized":
            return JsonRouteResult(
                {
                    "conversations": deps.organization.list(
                        project=project,
                        owner=owner,
                        include_archived=deps.parse_bool(
                            deps.first(params, "include_archived"), default=False
                        ),
                        archived_only=deps.parse_bool(
                            deps.first(params, "archived_only"), default=False
                        ),
                        folder=deps.first(params, "folder") or "",
                        sort=deps.first(params, "sort") or "pinned",
                        query=deps.first(params, "q") or "",
                        limit=deps.parse_int(deps.first(params, "limit"), default=100),
                    )
                }
            )
        if path == "/api/conversations/folders":
            return JsonRouteResult(
                {"folders": deps.organization.folders(project=project, owner=owner)}
            )
        suffix = (decoded_path_identifier(path, "/api/conversations/") or "").strip("/")
        if suffix.endswith("/branches"):
            return JsonRouteResult(
                deps.organization.branch_graph(
                    suffix.removesuffix("/branches").strip("/"),
                    project=project,
                    owner=owner,
                )
            )
        if suffix.endswith("/compactions"):
            return JsonRouteResult(
                {
                    "compactions": deps.organization.compactions(
                        suffix.removesuffix("/compactions").strip("/"),
                        project=project,
                        owner=owner,
                    )
                }
            )
    except KeyError:
        return not_found("Conversation not found.")
    return None


def handle_post(
    path: str, deps: ConversationRouteDependencies
) -> JsonRouteResult | None:
    compact_id = decoded_path_identifier(path, "/api/conversations/", "/compact")
    if (
        path not in {"/api/conversations/bulk", "/api/conversations/folders"}
        and compact_id is None
    ):
        return None
    payload = deps.read_json()
    owner = _owner(deps, payload=payload)
    project = str(payload.get("project", "default")).strip() or "default"
    try:
        if path == "/api/conversations/bulk":
            ids = payload.get("conversation_ids")
            return JsonRouteResult(
                deps.organization.bulk(
                    [str(item) for item in ids] if isinstance(ids, list) else [],
                    action=str(payload.get("action", "")),
                    folder=str(payload.get("folder", "")),
                    project=project,
                    owner=owner,
                )
            )
        if path == "/api/conversations/folders":
            return JsonRouteResult(
                {
                    "folder": deps.organization.create_folder(
                        str(payload.get("name", "")),
                        project=project,
                        owner=owner,
                        color=str(payload.get("color", "")),
                    )
                },
                HTTPStatus.CREATED,
            )
        if compact_id is not None:
            return JsonRouteResult(
                {
                    "compaction": deps.organization.compact(
                        compact_id.strip("/"),
                        project=project,
                        owner=owner,
                        preserve=strict_int(payload.get("preserve", 8), "preserve"),
                        mode=str(payload.get("mode", "manual")),
                    )
                },
                HTTPStatus.CREATED,
            )
    except KeyError:
        return not_found("Conversation not found.")
    except (ValueError, TypeError) as exc:
        return bad_request(exc)
    return None


def handle_patch(
    path: str, deps: ConversationRouteDependencies
) -> JsonRouteResult | None:
    if not path.startswith("/api/conversations/"):
        return None
    payload = deps.read_json()
    try:
        return JsonRouteResult(
            {
                "conversation": deps.organization.update(
                    (decoded_path_identifier(path, "/api/conversations/") or "").strip(
                        "/"
                    ),
                    patch=payload,
                    project=str(payload.get("project", "default")).strip() or "default",
                    owner=_owner(deps, payload=payload),
                )
            }
        )
    except KeyError:
        return not_found("Conversation not found.")
    except (ValueError, TypeError) as exc:
        return bad_request(exc)


def handle_delete(
    path: str, deps: ConversationRouteDependencies, query: str = ""
) -> JsonRouteResult | None:
    if not path.startswith("/api/conversations/"):
        return None
    conversation_id = (
        decoded_path_identifier(path, "/api/conversations/") or ""
    ).strip("/")
    params = parse_qs(query)
    try:
        return JsonRouteResult(
            deps.organization.bulk(
                [conversation_id],
                action="delete",
                project=deps.first(params, "project") or "default",
                owner=_owner(deps, params=params),
            )
        )
    except KeyError:
        return not_found("Conversation not found.")
