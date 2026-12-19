"""Document lifecycle route contracts and handlers."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs, unquote

from ..domain.documents.documents import DocumentError, DocumentManager
from . import JsonRouteResult, decoded_path_identifier
from .request_parsing import bad_request, conflict, not_found
from ._contracts import route_contract

ROUTE_GROUP = "document"
ROUTES = (
    ("POST", "/api/document"),
    ("GET", "/api/documents/library"),
    ("GET", "/api/document/{doc_id}"),
    ("PUT", "/api/document/{doc_id}"),
    ("PATCH", "/api/document/{doc_id}"),
    ("POST", "/api/document/{doc_id}/archive"),
    ("DELETE", "/api/document/{doc_id}"),
    ("GET", "/api/document/{doc_id}/versions"),
    ("GET", "/api/document/{doc_id}/version/{num}"),
    ("POST", "/api/document/{doc_id}/restore/{num}"),
)


def contract() -> dict[str, object]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class DocumentRouteDependencies:
    documents: DocumentManager
    read_json: Callable[[], dict[str, Any]]
    auth_scope_owner: Callable[[], str]
    document_write_owner: Callable[[dict[str, Any]], str]
    first: Callable[[dict[str, list[str]], str], str | None]
    parse_int: Callable[..., int]
    parse_bool: Callable[..., bool]


def _document_id(path: str) -> str | None:
    document_id = decoded_path_identifier(path, "/api/document/")
    return document_id.strip() if document_id is not None else None


def handle_get(
    path: str, query: str, deps: DocumentRouteDependencies
) -> JsonRouteResult | None:
    params = parse_qs(query, keep_blank_values=True)
    has_project = "project" in params
    requested_project = str(params["project"][0]).strip() if has_project else None
    if has_project and requested_project == "":
        return JsonRouteResult(
            {"error": "project must not be empty"}, HTTPStatus.BAD_REQUEST
        )
    if path == "/api/documents/library":
        return JsonRouteResult(
            deps.documents.list_library(
                project=requested_project or "default",
                query=deps.first(params, "q") or "",
                tag=deps.first(params, "tag") or "",
                folder=deps.first(params, "folder") or "",
                status=deps.first(params, "status") or "",
                owner=deps.auth_scope_owner(),
                limit=deps.parse_int(deps.first(params, "limit"), default=50),
            )
        )
    doc_id = _document_id(path)
    if doc_id is None:
        return None
    try:
        if path.endswith("/versions"):
            doc_id = _document_id(path.removesuffix("/versions"))
            return JsonRouteResult(
                {
                    "versions": deps.documents.list_versions(
                        doc_id, owner=deps.auth_scope_owner(), project=requested_project
                    )
                }
            )
        if "/version/" in path:
            raw_id, _, version_text = path.removeprefix("/api/document/").partition(
                "/version/"
            )
            try:
                version_number = int(version_text)
            except ValueError:
                return bad_request("invalid version number")
            return JsonRouteResult(
                {
                    "version": deps.documents.get_version(
                        unquote(raw_id).strip(),
                        version_number,
                        owner=deps.auth_scope_owner(),
                        project=requested_project,
                    )
                }
            )
        if doc_id:
            return JsonRouteResult(
                {
                    "document": deps.documents.get_document(
                        doc_id, owner=deps.auth_scope_owner(), project=requested_project
                    )
                }
            )
    except KeyError as exc:
        return not_found(exc)
    return None


def handle_post(
    path: str, deps: DocumentRouteDependencies, query: str = ""
) -> JsonRouteResult | None:
    if path == "/api/document":
        payload = deps.read_json()
        try:
            result = deps.documents.create_document(
                str(payload.get("title", "")),
                str(payload.get("content", "")),
                project=str(payload.get("project", "default")).strip() or "default",
                owner=deps.document_write_owner(payload),
                doc_format=str(payload.get("format", "markdown")).strip() or "markdown",
                tags=[str(t) for t in payload.get("tags", [])]
                if isinstance(payload.get("tags"), list)
                else None,
                folder=str(payload.get("folder", "")),
            )
        except ValueError as exc:
            return bad_request(exc)
        return JsonRouteResult({"document": result}, HTTPStatus.CREATED)
    if not path.startswith("/api/document/"):
        return None
    params = parse_qs(query, keep_blank_values=True)
    has_project = "project" in params
    requested_project = str(params["project"][0]).strip() if has_project else None
    if has_project and requested_project == "":
        return JsonRouteResult(
            {"error": "project must not be empty"}, HTTPStatus.BAD_REQUEST
        )
    try:
        if path.endswith("/archive"):
            doc_id = _document_id(path.removesuffix("/archive"))
            payload = deps.read_json()
            archived = deps.parse_bool(payload.get("archived"), default=True)
            body_project = (
                str(payload["project"]).strip() if "project" in payload else None
            )
            if body_project == "":
                return JsonRouteResult(
                    {"error": "project must not be empty"}, HTTPStatus.BAD_REQUEST
                )
            project = (
                requested_project if requested_project is not None else body_project
            )
            return JsonRouteResult(
                deps.documents.archive_document(
                    doc_id, archived, owner=deps.auth_scope_owner(), project=project
                )
            )
        if "/restore/" in path:
            raw_id, _, version_text = path.removeprefix("/api/document/").partition(
                "/restore/"
            )
            try:
                version_number = int(version_text)
            except ValueError:
                return bad_request("invalid version number")
            return JsonRouteResult(
                deps.documents.restore_version(
                    unquote(raw_id).strip(),
                    version_number,
                    owner=deps.auth_scope_owner(),
                    project=requested_project,
                )
            )
    except KeyError as exc:
        return not_found(exc)
    return None


def handle_put(path: str, deps: DocumentRouteDependencies) -> JsonRouteResult | None:
    doc_id = _document_id(path)
    if doc_id is None:
        return None
    payload = deps.read_json()
    project = str(payload["project"]).strip() if "project" in payload else None
    if project == "":
        return JsonRouteResult(
            {"error": "project must not be empty"}, HTTPStatus.BAD_REQUEST
        )
    for field in ("title", "content"):
        if field in payload and not isinstance(payload[field], str):
            return JsonRouteResult(
                {"error": f"{field} must be a string"}, HTTPStatus.BAD_REQUEST
            )
    try:
        if_version = int(payload["if_version"]) if "if_version" in payload else None
    except (ValueError, TypeError, OverflowError):
        return bad_request("invalid version number")
    try:
        result = deps.documents.update_document(
            doc_id,
            title=payload["title"] if "title" in payload else None,
            content=payload["content"] if "content" in payload else None,
            if_version=if_version,
            owner=deps.auth_scope_owner(),
            project=project,
        )
    except KeyError as exc:
        return not_found(exc)
    except DocumentError as exc:
        return conflict(exc)
    except (ValueError, TypeError) as exc:
        return JsonRouteResult(
            {"error": str(exc) or "invalid document update"}, HTTPStatus.BAD_REQUEST
        )
    return JsonRouteResult({"document": result})


def handle_patch(path: str, deps: DocumentRouteDependencies) -> JsonRouteResult | None:
    doc_id = _document_id(path)
    if doc_id is None:
        return None
    payload = deps.read_json()
    project = str(payload["project"]).strip() if "project" in payload else None
    if project == "":
        return JsonRouteResult(
            {"error": "project must not be empty"}, HTTPStatus.BAD_REQUEST
        )
    try:
        result = deps.documents.patch_document(
            doc_id,
            tags=[str(t) for t in payload["tags"]]
            if isinstance(payload.get("tags"), list)
            else None,
            folder=payload["folder"] if "folder" in payload else None,
            title=payload["title"] if "title" in payload else None,
            owner=deps.auth_scope_owner(),
            project=project,
        )
    except KeyError as exc:
        return not_found(exc)
    except (ValueError, TypeError) as exc:
        return JsonRouteResult(
            {"error": str(exc) or "invalid document update"}, HTTPStatus.BAD_REQUEST
        )
    return JsonRouteResult({"document": result})


def handle_delete(
    path: str, deps: DocumentRouteDependencies, query: str = ""
) -> JsonRouteResult | None:
    doc_id = _document_id(path)
    if doc_id is None:
        return None
    params = parse_qs(query, keep_blank_values=True)
    has_project = "project" in params
    project = str(params["project"][0]).strip() if has_project else None
    if has_project and project == "":
        return JsonRouteResult(
            {"error": "project must not be empty"}, HTTPStatus.BAD_REQUEST
        )
    try:
        return JsonRouteResult(
            deps.documents.delete_document(
                doc_id, owner=deps.auth_scope_owner(), project=project
            )
        )
    except KeyError as exc:
        return not_found(exc)
