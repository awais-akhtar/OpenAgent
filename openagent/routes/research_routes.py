"""Research engine and lifecycle HTTP route handlers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import parse_qs

from . import JsonRouteResult
from ._contracts import route_contract


ROUTE_GROUP = "research"
ROUTES = (
    ("GET", "/api/research/status"),
    ("GET", "/api/research/sessions"),
    ("GET", "/api/research/sessions/{id}"),
    ("GET", "/api/research/sessions/{id}/report"),
    ("GET", "/api/research/sessions/{id}/checkpoints"),
    ("GET", "/api/research/sessions/{id}/source-graph"),
    ("GET", "/api/research/sessions/{id}/source-notes"),
    ("GET", "/api/research/sessions/{id}/stream"),
    ("POST", "/api/research/run"),
    ("POST", "/api/research/sessions"),
    ("POST", "/api/research/sessions/{id}/cancel"),
    ("POST", "/api/research/sessions/{id}/retry"),
    ("POST", "/api/research/sessions/{id}/branch"),
    ("POST", "/api/research/sessions/{id}/archive"),
    ("POST", "/api/research/sessions/{id}/delete"),
    ("POST", "/api/research/sessions/{id}/source-notes/{source_id}"),
)


def contract() -> dict[str, object]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class ResearchRouteDependencies:
    research_engine: Any
    research_lifecycle: Any
    auth_scope_owner: Callable[[], str]
    first: Callable
    parse_int: Callable
    parse_bool: Callable


def handle_get(
    path: str, query: str, deps: ResearchRouteDependencies
) -> JsonRouteResult | None:
    if not path.startswith("/api/research/"):
        return None

    params = parse_qs(query)
    first = deps.first

    if path == "/api/research/status":
        status = deps.research_engine.status(
            project=first(params, "project") or "default"
        )
        # The aggregate count is built from project events, which have no
        # account owner column. Do not disclose another account's activity
        # count when several authenticated users share a project name.
        if deps.auth_scope_owner():
            status.pop("recent_research_count", None)
        return JsonRouteResult(status)

    if path == "/api/research/sessions":
        sessions = deps.research_lifecycle.list(
            project=first(params, "project") or "default",
            owner=deps.auth_scope_owner() or None,
            include_archived=deps.parse_bool(
                first(params, "include_archived"), default=False
            ),
            status=first(params, "status") or "",
            limit=deps.parse_int(first(params, "limit"), default=100),
        )
        return JsonRouteResult({"sessions": sessions})

    # Per-session GETs (/id, /id/report, /id/stream, /id/checkpoints, etc.)
    # are all handled inline in runtime.py with proper owner scoping and SSE
    # support; return None here so the inline handler runs.
    return None
