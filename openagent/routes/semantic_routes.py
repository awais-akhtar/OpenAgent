"""Semantic memory route contracts and handlers."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs, unquote

from ..domain.assistant.semantic_memory import SemanticMemoryManager
from . import (
    JsonRouteResult,
    optional_query_value as _first,
    as_int as _parse_int,
    finite_float,
)
from .request_parsing import bad_request, not_found
from ._account_space import body_in_space, query_in_space
from ._contracts import route_contract

ROUTE_GROUP = "semantic"
ROUTES = (
    ("GET", "/api/semantic/status"),
    ("GET", "/api/semantic/memories"),
    ("POST", "/api/semantic/memories"),
    ("GET", "/api/semantic/collections"),
    ("POST", "/api/semantic/collections"),
    ("POST", "/api/semantic/collections/{collection_name}/rename"),
    ("POST", "/api/semantic/collections/{collection_name}/archive"),
    ("DELETE", "/api/semantic/collections/{collection_name}"),
    ("GET", "/api/semantic/graph-analytics"),
    ("POST", "/api/semantic/consolidate"),
    ("POST", "/api/semantic/vectors"),
    ("POST", "/api/semantic/vector-search"),
    ("POST", "/api/semantic/rerank"),
)


def contract() -> dict[str, object]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class SemanticRouteDependencies:
    semantic_memory: SemanticMemoryManager
    read_json: Any
    # The signed-in account when accounts are enforced; empty in single-user mode.
    scope_owner: Callable[[], str] = lambda: ""


def _handle_get(
    path: str, query: str, deps: SemanticRouteDependencies
) -> JsonRouteResult | None:
    if path == "/api/semantic/status":
        params = parse_qs(query)
        project = _first(params, "project") or "default"
        return JsonRouteResult(deps.semantic_memory.status(project=project))
    if path == "/api/semantic/memories":
        params = parse_qs(query)
        project = _first(params, "project") or "default"
        search_query = _first(params, "q") or ""
        memory_type = _first(params, "memory_type") or ""
        limit = _parse_int(_first(params, "limit"), default=50)
        memories = (
            deps.semantic_memory.search_memories(
                search_query, project=project, limit=limit
            )
            if search_query
            else deps.semantic_memory.list_memories(
                project=project, memory_type=memory_type, limit=limit
            )
        )
        return JsonRouteResult({"memories": memories})
    if path == "/api/semantic/collections":
        params = parse_qs(query)
        project = _first(params, "project") or "default"
        include_archived = _first(params, "include_archived") in {"1", "true", "yes"}
        return JsonRouteResult(
            {
                "collections": deps.semantic_memory.collections(
                    project=project, include_archived=include_archived
                )
            }
        )
    if path == "/api/semantic/graph-analytics":
        params = parse_qs(query)
        project = _first(params, "project") or "default"
        return JsonRouteResult(deps.semantic_memory.graph_analytics(project=project))
    return None


def _owns_post(path: str) -> bool:
    collection_action = path.startswith("/api/semantic/collections/") and path.endswith(
        ("/rename", "/archive")
    )
    return collection_action or path in {
        "/api/semantic/memories",
        "/api/semantic/consolidate",
        "/api/semantic/collections",
        "/api/semantic/vectors",
        "/api/semantic/vector-search",
        "/api/semantic/rerank",
    }


def _handle_post(path: str, deps: SemanticRouteDependencies) -> JsonRouteResult | None:
    if path == "/api/semantic/memories":
        payload = deps.read_json()
        try:
            memory = deps.semantic_memory.add_memory(
                title=str(payload.get("title", "")).strip(),
                content=str(payload.get("content", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
                memory_type=str(payload.get("memory_type", "semantic")).strip()
                or "semantic",
                profile_id=str(payload.get("profile_id", "")).strip(),
                tags=[str(item) for item in payload.get("tags", [])]
                if isinstance(payload.get("tags"), list)
                else [],
                source=str(payload.get("source", "manual")).strip() or "manual",
                confidence=finite_float(
                    payload.get("confidence", 1.0) or 1.0,
                    "confidence",
                    message="confidence must contain finite numbers.",
                ),
                metadata=payload.get("metadata")
                if isinstance(payload.get("metadata"), dict)
                else {},
            )
        except (TypeError, ValueError) as exc:
            return bad_request(exc)
        return JsonRouteResult({"memory": memory}, HTTPStatus.CREATED)
    if path == "/api/semantic/consolidate":
        payload = deps.read_json()
        result = deps.semantic_memory.consolidate(
            project=str(payload.get("project", "default")).strip() or "default",
            limit=_parse_int(str(payload.get("limit", "100")), default=100),
        )
        return JsonRouteResult(result, HTTPStatus.CREATED)
    if path == "/api/semantic/collections":
        payload = deps.read_json()
        collection = deps.semantic_memory.create_collection(
            str(payload.get("name", "default")).strip() or "default",
            project=str(payload.get("project", "default")).strip() or "default",
            dimensions=_parse_int(str(payload.get("dimensions", "64")), default=64),
            metadata=payload.get("metadata")
            if isinstance(payload.get("metadata"), dict)
            else {},
        )
        return JsonRouteResult({"collection": collection}, HTTPStatus.CREATED)
    rename_prefix = "/api/semantic/collections/"
    rename_suffix = "/rename"
    if path.startswith(rename_prefix) and path.endswith(rename_suffix):
        payload = deps.read_json()
        name = unquote(
            path.removeprefix(rename_prefix).removesuffix(rename_suffix)
        ).strip()
        if not name or "/" in name:
            return JsonRouteResult(
                {"error": "Collection name is required."}, HTTPStatus.BAD_REQUEST
            )
        try:
            collection = deps.semantic_memory.rename_collection(
                name,
                new_name=str(payload.get("new_name", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
            )
        except KeyError:
            return not_found("Collection not found.")
        except ValueError as exc:
            return bad_request(exc)
        return JsonRouteResult({"collection": collection})
    archive_suffix = "/archive"
    if path.startswith(rename_prefix) and path.endswith(archive_suffix):
        payload = deps.read_json()
        name = unquote(
            path.removeprefix(rename_prefix).removesuffix(archive_suffix)
        ).strip()
        if not name or "/" in name:
            return JsonRouteResult(
                {"error": "Collection name is required."}, HTTPStatus.BAD_REQUEST
            )
        archived = payload.get("archived")
        if not isinstance(archived, bool):
            return JsonRouteResult(
                {"error": "archived must be a boolean."}, HTTPStatus.BAD_REQUEST
            )
        try:
            collection = deps.semantic_memory.set_collection_archived(
                name,
                archived=archived,
                project=str(payload.get("project", "default")).strip() or "default",
            )
        except KeyError:
            return not_found("Collection not found.")
        except ValueError as exc:
            return bad_request(exc)
        return JsonRouteResult({"collection": collection})
    if path == "/api/semantic/vectors":
        payload = deps.read_json()
        vector = payload.get("vector")
        try:
            record = deps.semantic_memory.upsert_vector_record(
                str(payload.get("collection_id", "")).strip(),
                content=str(payload.get("content", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
                external_id=str(payload.get("external_id", "")).strip(),
                vector=[
                    finite_float(
                        item, "vector", message="vector must contain finite numbers."
                    )
                    for item in vector
                ]
                if isinstance(vector, list)
                else None,
                metadata=payload.get("metadata")
                if isinstance(payload.get("metadata"), dict)
                else {},
            )
        except (TypeError, ValueError) as exc:
            return bad_request(exc)
        return JsonRouteResult({"record": record}, HTTPStatus.CREATED)
    if path == "/api/semantic/vector-search":
        payload = deps.read_json()
        try:
            results = deps.semantic_memory.vector_search(
                str(payload.get("collection_id", "")).strip(),
                str(payload.get("query", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
                limit=_parse_int(str(payload.get("limit", "10")), default=10),
            )
        except ValueError as exc:
            return bad_request(exc)
        return JsonRouteResult({"results": results})
    if path == "/api/semantic/rerank":
        payload = deps.read_json()
        candidates = payload.get("candidates", [])
        if not isinstance(candidates, list):
            return JsonRouteResult(
                {"error": "candidates must be a list."}, HTTPStatus.BAD_REQUEST
            )
        result = deps.semantic_memory.rerank(
            str(payload.get("query", "")).strip(),
            [item for item in candidates if isinstance(item, dict)],
            project=str(payload.get("project", "default")).strip() or "default",
            limit=_parse_int(str(payload.get("limit", "10")), default=10),
        )
        return JsonRouteResult(result, HTTPStatus.CREATED)
    return None


def _handle_delete(
    path: str, query: str, deps: SemanticRouteDependencies
) -> JsonRouteResult | None:
    prefix = "/api/semantic/collections/"
    if not path.startswith(prefix):
        return None
    name = unquote(path.removeprefix(prefix)).strip().strip("/")
    if not name or "/" in name:
        return JsonRouteResult(
            {"error": "Collection name is required."}, HTTPStatus.BAD_REQUEST
        )
    project = _first(parse_qs(query), "project") or "default"
    try:
        return JsonRouteResult(
            deps.semantic_memory.delete_collection(name, project=project)
        )
    except KeyError:
        return not_found("Collection not found.")
    except ValueError as exc:
        return bad_request(exc)


# Each account keeps its own semantic memory; see ``_account_space``.
handle_get = query_in_space(_handle_get)
handle_post = body_in_space(_handle_post, _owns_post)
handle_delete = query_in_space(_handle_delete)
