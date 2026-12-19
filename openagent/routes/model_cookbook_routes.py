"""Model cookbook and safe serve route contracts."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs, unquote

from ..domain.models.model_cookbook import ModelCookbook
from . import (
    JsonRouteResult,
    as_float as _parse_float,
    decoded_path_identifier,
    first_query_value as _first,
    parse_bool,
)
from .request_parsing import bad_request, not_found, strict_int
from ._account_space import body_in_space, query_in_space
from ._contracts import route_contract


ROUTE_GROUP = "model_cookbook"
ROUTES = (
    ("GET", "/api/model-cookbook/hosts"),
    ("GET", "/api/model-cookbook/sessions"),
    ("POST", "/api/model-cookbook/hosts"),
    ("GET", "/api/model-cookbook/cached"),
    ("POST", "/api/model-cookbook/serve"),
    ("POST", "/api/model-cookbook/adopt"),
    ("POST", "/api/model-cookbook/stop/{id}"),
    ("GET", "/api/model-cookbook/logs/{id}"),
    ("GET", "/api/model-cookbook/hardware-fit"),
    ("GET", "/api/model-cookbook/certifications"),
    ("POST", "/api/model-cookbook/certify"),
    ("POST", "/api/model-cookbook/certifications/{id}/revoke"),
)


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class ModelCookbookRouteDependencies:
    cookbook: ModelCookbook
    read_json: Any
    scope_owner: Any = lambda: ""


def _payload_project(payload: Any) -> str | None:
    """The caller's project when it states one; scoping is enforced only then."""
    value = str(payload.get("project", "")).strip() if isinstance(payload, dict) else ""
    return value or None


def _handle_get(
    path: str, query: str, deps: ModelCookbookRouteDependencies
) -> JsonRouteResult | None:
    params = parse_qs(query)
    project = _first(params, "project") or "default"
    if path == "/api/model-cookbook/hosts":
        return JsonRouteResult({"hosts": deps.cookbook.hosts(project=project)})
    if path == "/api/model-cookbook/sessions":
        try:
            limit = int(_first(params, "limit") or 100)
        except ValueError:
            return bad_request("limit must be an integer.")
        return JsonRouteResult(
            {"sessions": deps.cookbook.sessions(project=project, limit=limit)}
        )
    if path == "/api/model-cookbook/cached":
        # A read must not write: scan live and return, without persisting rows.
        try:
            return JsonRouteResult(
                {
                    "files": deps.cookbook.cached_files(
                        project=project,
                        root=_first(params, "root") or "",
                        persist=False,
                    )
                }
            )
        except ValueError as exc:
            return bad_request(exc)
    if path == "/api/model-cookbook/hardware-fit":
        return JsonRouteResult(
            deps.cookbook.hardware_fit(
                project=project,
                model_ref=_first(params, "model_ref") or "local-model",
                parameter_count_b=_parse_float(
                    _first(params, "parameter_count_b"), 3.0
                ),
            )
        )
    if path == "/api/model-cookbook/certifications":
        return JsonRouteResult(
            {"certifications": deps.cookbook.certifications(project=project)}
        )
    session_id = decoded_path_identifier(path, "/api/model-cookbook/logs/")
    if session_id is not None and session_id and "/" not in session_id:
        try:
            return JsonRouteResult(
                {"logs": deps.cookbook.logs(session_id, project=project)}
            )
        except KeyError as exc:
            return not_found(exc)
    if session_id is not None:
        return bad_request("session id must be a non-empty path segment.")
    return None


def _handle_post(
    path: str, deps: ModelCookbookRouteDependencies
) -> JsonRouteResult | None:
    if not path.startswith("/api/model-cookbook/"):
        return None
    payload = deps.read_json()
    try:
        if path == "/api/model-cookbook/hosts":
            host = deps.cookbook.add_host(
                label=str(payload.get("label", "Local host")).strip() or "Local host",
                project=str(payload.get("project", "default")).strip() or "default",
                host_type=str(payload.get("host_type", "local")).strip() or "local",
                address=str(payload.get("address", "127.0.0.1")).strip() or "127.0.0.1",
                config=payload.get("config")
                if isinstance(payload.get("config"), dict)
                else {},
            )
            return JsonRouteResult({"host": host}, HTTPStatus.CREATED)
        if path == "/api/model-cookbook/serve":
            session = deps.cookbook.serve(
                project=str(payload.get("project", "default")).strip() or "default",
                host_id=str(payload.get("host_id", "")).strip(),
                model_ref=str(payload.get("model_ref", "")).strip(),
                runner=str(payload.get("runner", "")).strip(),
                args=[str(item) for item in payload.get("args", [])]
                if isinstance(payload.get("args"), list)
                else [],
                allow_process=parse_bool(payload.get("allow_process"), default=False),
            )
            return JsonRouteResult({"session": session}, HTTPStatus.CREATED)
        if path == "/api/model-cookbook/adopt":
            session = deps.cookbook.adopt(
                project=str(payload.get("project", "default")).strip() or "default",
                host_id=str(payload.get("host_id", "")).strip(),
                model_ref=str(payload.get("model_ref", "")).strip(),
                runner=str(payload.get("runner", "")).strip(),
                pid=strict_int(payload.get("pid") or 0, "pid"),
                command=[str(item) for item in payload.get("command", [])]
                if isinstance(payload.get("command"), list)
                else None,
            )
            return JsonRouteResult({"session": session}, HTTPStatus.CREATED)
        if path == "/api/model-cookbook/certify":
            certification = deps.cookbook.certify_endpoint(
                endpoint=str(payload.get("endpoint", "")),
                project=str(payload.get("project", "default")).strip() or "default",
                model_ref=str(payload.get("model_ref", "")).strip(),
                allow_external=parse_bool(payload.get("allow_external"), default=False),
                api_key=str(payload.get("api_key", "")),
                completion_probe=parse_bool(
                    payload.get("completion_probe"), default=True
                ),
            )
            return JsonRouteResult({"certification": certification}, HTTPStatus.CREATED)
        if path.startswith("/api/model-cookbook/certifications/") and path.endswith(
            "/revoke"
        ):
            certification_id = unquote(
                path.removeprefix("/api/model-cookbook/certifications/").removesuffix(
                    "/revoke"
                )
            ).strip("/")
            return JsonRouteResult(
                {
                    "certification": deps.cookbook.revoke_certification(
                        certification_id, project=_payload_project(payload)
                    )
                }
            )
        if path.startswith("/api/model-cookbook/stop/"):
            session_id = unquote(path.removeprefix("/api/model-cookbook/stop/")).strip()
            return JsonRouteResult(
                {
                    "session": deps.cookbook.stop(
                        session_id, project=_payload_project(payload)
                    )
                }
            )
    except (ValueError, KeyError) as exc:
        return bad_request(exc)
    return None


def _owns_post(path: str) -> bool:
    return path.startswith("/api/model-cookbook/")


# The project is always derived from the authenticated account space, so the
# engine-side project check applies even when the caller names no project.
handle_get = query_in_space(_handle_get)
handle_post = body_in_space(_handle_post, _owns_post)
