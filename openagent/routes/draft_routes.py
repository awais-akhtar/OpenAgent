"""Editor draft route contracts and handlers."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs

from . import JsonRouteResult, decoded_path_identifier
from .request_parsing import bad_request, not_found, strict_int
from ._contracts import route_contract

ROUTE_GROUP = "draft"
ROUTES = (
    ("GET", "/api/editor-drafts"),
    ("POST", "/api/editor-drafts"),
    ("GET", "/api/editor-drafts/{draft_id}"),
    ("PUT", "/api/editor-drafts/{draft_id}"),
    ("DELETE", "/api/editor-drafts/{draft_id}"),
)


def contract() -> dict[str, object]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class DraftRouteDependencies:
    documents: Any
    read_json: Callable[[], dict[str, Any]]
    auth_scope_owner: Callable[[], str]
    document_write_owner: Callable[[dict[str, Any]], str]


def _draft_id(path: str) -> str | None:
    draft_id = decoded_path_identifier(path, "/api/editor-drafts/")
    return draft_id.strip() if draft_id is not None else None


def _project_of(value: object) -> str:
    """The project a caller names for an existing draft; empty when it names none."""
    return str(value or "").strip()


def handle_get(
    path: str, query: str, deps: DraftRouteDependencies
) -> JsonRouteResult | None:
    if path == "/api/editor-drafts":
        params = parse_qs(query)
        project = params.get("project", [None])[0] or "default"
        doc_id = params.get("doc_id", [None])[0] or ""
        return JsonRouteResult(
            {
                "drafts": deps.documents.list_drafts(
                    project=project,
                    doc_id=doc_id,
                    owner=deps.auth_scope_owner(),
                )
            }
        )
    draft_id = _draft_id(path)
    if draft_id is None:
        return None
    try:
        return JsonRouteResult(
            {
                "draft": deps.documents.get_draft(
                    draft_id,
                    owner=deps.auth_scope_owner(),
                    project=_project_of(parse_qs(query).get("project", [""])[0]),
                )
            }
        )
    except KeyError as exc:
        return not_found(exc)


def handle_post(path: str, deps: DraftRouteDependencies) -> JsonRouteResult | None:
    if path != "/api/editor-drafts":
        return None
    payload = deps.read_json()
    doc_id = str(payload.get("doc_id", "")).strip()
    try:
        base_version = strict_int(payload.get("base_version", 0), "base_version")
    except (OverflowError, TypeError, ValueError):
        return bad_request("base_version must be an integer.")
    try:
        result = deps.documents.create_draft(
            doc_id,
            str(payload.get("content", "")),
            base_version=base_version,
            project=str(payload.get("project", "default")).strip() or "default",
            owner=deps.document_write_owner(payload),
            scope_owner=deps.auth_scope_owner(),
        )
    except KeyError as exc:
        return not_found(exc)
    return JsonRouteResult(result, HTTPStatus.CREATED)


def handle_put(path: str, deps: DraftRouteDependencies) -> JsonRouteResult | None:
    draft_id = _draft_id(path)
    if draft_id is None:
        return None
    payload = deps.read_json()
    try:
        base_version = (
            strict_int(payload["base_version"], "base_version")
            if "base_version" in payload
            else None
        )
    except (OverflowError, TypeError, ValueError):
        return bad_request("base_version must be an integer.")
    try:
        result = deps.documents.update_draft(
            draft_id,
            str(payload.get("content", "")),
            base_version=base_version,
            owner=deps.auth_scope_owner(),
            project=_project_of(payload.get("project")),
        )
    except KeyError as exc:
        return not_found(exc)
    return JsonRouteResult({"draft": result})


def handle_delete(path: str, deps: DraftRouteDependencies) -> JsonRouteResult | None:
    draft_id = _draft_id(path)
    if draft_id is None:
        return None
    try:
        # DELETE carries no query here; a body may name the project (read_json caches, empty when absent).
        result = deps.documents.delete_draft(
            draft_id,
            owner=deps.auth_scope_owner(),
            project=_project_of(deps.read_json().get("project")),
        )
    except KeyError as exc:
        return not_found(exc)
    return JsonRouteResult(result)
