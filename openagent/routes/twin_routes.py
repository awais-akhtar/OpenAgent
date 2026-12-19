"""Digital twin HTTP routes."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs, unquote

from . import JsonRouteResult
from .request_parsing import bad_request
from ._account_space import body_in_space, owns_post_routes, query_in_space
from ._contracts import route_contract


ROUTE_GROUP = "twin"
ROUTES = (
    ("GET", "/api/twin/status"),
    ("GET", "/api/twin/profile"),
    ("GET", "/api/twin/patterns"),
    ("GET", "/api/twin/suggestions"),
    ("GET", "/api/twin/sources"),
    ("GET", "/api/twin/goals"),
    ("GET", "/api/twin/preferences/{key}/sources"),
    ("POST", "/api/twin/profile"),
    ("POST", "/api/twin/interaction"),
    ("POST", "/api/twin/predict"),
    ("POST", "/api/twin/goals"),
    ("POST", "/api/twin/consolidate"),
)


def contract() -> dict[str, object]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class TwinRouteDependencies:
    twin: Any
    first: Callable[..., str | None]
    read_json: Callable[[], dict[str, Any]]
    # The signed-in account when accounts are enforced; empty in single-user mode.
    scope_owner: Callable[[], str] = lambda: ""


def _handle_get(
    path: str, query: str, deps: TwinRouteDependencies
) -> JsonRouteResult | None:
    sources_prefix, sources_suffix = "/api/twin/preferences/", "/sources"
    if path.startswith(sources_prefix) and path.endswith(sources_suffix):
        params = parse_qs(query)
        project = deps.first(params, "project") or "default"
        key = unquote(path[len(sources_prefix) : -len(sources_suffix)]).strip("/")
        if not key or "/" in key:
            return JsonRouteResult(
                {"error": "preference key is required."}, HTTPStatus.BAD_REQUEST
            )
        try:
            limit = int(deps.first(params, "limit") or "50")
        except (TypeError, ValueError):
            limit = 50
        found = deps.twin.preference_sources(key, project=project, limit=limit)
        if found is None:
            return JsonRouteResult(
                {"error": "Preference not found."}, HTTPStatus.NOT_FOUND
            )
        return JsonRouteResult(found)
    if path not in {route for method, route in ROUTES if method == "GET"}:
        return None
    params = parse_qs(query)
    project = deps.first(params, "project") or "default"
    if path == "/api/twin/status":
        return JsonRouteResult(deps.twin.status(project=project))
    if path == "/api/twin/profile":
        return JsonRouteResult(deps.twin.get_profile(project=project))
    if path == "/api/twin/patterns":
        return JsonRouteResult(deps.twin.analyse_patterns(project=project))
    if path == "/api/twin/suggestions":
        return JsonRouteResult(
            {"suggestions": deps.twin.generate_proactive_suggestions(project=project)}
        )
    if path == "/api/twin/sources":
        limit = deps.first(params, "limit") or "100"
        try:
            bounded_limit = max(1, min(int(limit), 500))
        except (TypeError, ValueError):
            bounded_limit = 100
        return JsonRouteResult(
            {"sources": deps.twin.list_sources(project=project, limit=bounded_limit)}
        )
    return JsonRouteResult({"goals": deps.twin.list_goals(project=project)})


_owns_post = owns_post_routes(ROUTES)


def _handle_post(path: str, deps: TwinRouteDependencies) -> JsonRouteResult | None:
    payload = deps.read_json()
    project = str(payload.get("project", "default")).strip() or "default"
    if path == "/api/twin/profile":
        updates = {key: value for key, value in payload.items() if key != "project"}
        return JsonRouteResult(deps.twin.update_profile(updates, project=project))
    if path == "/api/twin/interaction":
        result = deps.twin.record_interaction(
            str(payload.get("kind", "chat")),
            str(payload.get("content", "")),
            project=project,
            context=payload.get("context")
            if isinstance(payload.get("context"), dict)
            else None,
        )
        return JsonRouteResult(result, HTTPStatus.CREATED)
    if path == "/api/twin/predict":
        return JsonRouteResult(
            deps.twin.predict_intent(
                str(payload.get("context", "")).strip(),
                project=project,
            )
        )
    if path == "/api/twin/goals":
        title = str(payload.get("title", "")).strip()
        # A goal with no title is a row nobody can act on, and an empty body
        # used to create one.
        if not title:
            return JsonRouteResult(
                {"error": "title is required."}, HTTPStatus.BAD_REQUEST
            )
        try:
            goal = deps.twin.create_goal(
                title,
                project=project,
                description=str(payload.get("description", "")),
                target_date=str(payload.get("target_date", "")),
            )
        except ValueError as exc:
            return bad_request(exc)
        return JsonRouteResult({"goal": goal}, HTTPStatus.CREATED)
    return JsonRouteResult(deps.twin.consolidate_memory(project=project))


# Each account has its own twin; see ``_account_space``.
handle_get = query_in_space(_handle_get)
handle_post = body_in_space(_handle_post, _owns_post)
