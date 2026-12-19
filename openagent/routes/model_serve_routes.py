"""Routes for G20 (Model Serve) and G22 (Ultra Model) with real model downloads."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
import re
from typing import Any, Callable
from urllib.parse import parse_qs

from ..domain.models.model_serve_manager import ModelServeManager
from ..domain.models.ultra_model_service import UltraModelService
from . import JsonRouteResult, decoded_path_identifier, first_query_value as _first
from .request_parsing import bad_request, public_error_text, strict_int
from ._contracts import route_contract


ROUTE_GROUP = "model_serve"
ROUTES = (
    # G20: Model Serve Routes
    ("POST", "/api/model-serve/plans"),
    ("POST", "/api/model-serve/sessions/{id}/start"),
    ("POST", "/api/model-serve/sessions/{id}/stop"),
    ("GET", "/api/model-serve/sessions/{id}"),
    ("GET", "/api/model-serve/sessions"),
    # G22: Ultra Model Routes
    ("GET", "/api/ultra-models/models"),
    ("POST", "/api/ultra-models/models/{id}/download"),
    ("POST", "/api/ultra-models/sessions"),
    ("POST", "/api/ultra-models/sessions/{id}/launch"),
    ("POST", "/api/ultra-models/sessions/{id}/stop"),
    ("POST", "/api/ultra-models/sessions/{id}/reload"),
    ("GET", "/api/ultra-models/sessions/{id}"),
    ("GET", "/api/ultra-models/sessions"),
    ("GET", "/api/ultra-models/readiness"),
    ("GET", "/api/ultra-models/models/{id}/calibrate"),
)


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class ModelServeRouteDependencies:
    serve_manager: ModelServeManager
    ultra_model_service: UltraModelService
    read_json: Any
    query_owner: Callable[[dict[str, list[str]]], str]
    auth_scope_owner: Callable[[dict[str, object]], str]


def _serve_status(error: str) -> HTTPStatus:
    """Pick the status a serving refusal deserves.

    A session of another owner or project is answered exactly like an unknown
    one (404, same body): a distinct 403 would confirm that the id exists. The download refusal keeps 400: the request is
    well-formed and the caller may make it once the model is downloaded, which
    is what `requires_download` tells them.
    """
    if "not found" in error and "Model file not found" not in error:
        return HTTPStatus.NOT_FOUND
    return HTTPStatus.BAD_REQUEST


def handle_get(
    path: str, query: str, deps: ModelServeRouteDependencies
) -> JsonRouteResult | None:
    """Handle GET requests for model serve endpoints."""
    params = parse_qs(query)
    project = _first(params, "project") or "default"
    owner = deps.query_owner(params) or "local"

    # G20 routes
    if path == "/api/model-serve/sessions":
        sessions = deps.serve_manager.list_sessions(project=project, owner=owner)
        return JsonRouteResult({"sessions": sessions})

    if path.startswith("/api/model-serve/sessions/"):
        session_id = (
            decoded_path_identifier(path, "/api/model-serve/sessions/") or ""
        ).strip("/")
        # `endswith("")` stood here, which is true for every path, so a read of
        # a sub-path such as .../{id}/start was answered as a lookup of the id
        # "{id}/start" instead of falling through as an unknown route.
        if not session_id or "/" in session_id:
            return None
        session = deps.serve_manager.get_session(
            session_id, project=project, owner=owner
        )
        if not session:
            return JsonRouteResult(
                {"error": f"Session {session_id} not found"}, HTTPStatus.NOT_FOUND
            )
        return JsonRouteResult(session)

    # G22 routes
    if path == "/api/ultra-models/models":
        models = deps.ultra_model_service.get_available_models(
            project=project, owner=owner
        )
        return JsonRouteResult({"models": models})

    if path == "/api/ultra-models/sessions":
        sessions = deps.ultra_model_service.list_sessions(project=project, owner=owner)
        return JsonRouteResult({"sessions": sessions})

    if path == "/api/ultra-models/readiness":
        status = deps.ultra_model_service.get_readiness_status(
            project=project, owner=owner
        )
        return JsonRouteResult(status)

    if path.startswith("/api/ultra-models/sessions/"):
        session_id = (
            decoded_path_identifier(path, "/api/ultra-models/sessions/") or ""
        ).strip("/")
        if not session_id or "/" in session_id:
            return None
        session = deps.ultra_model_service.get_session(
            session_id, project=project, owner=owner
        )
        if not session:
            return JsonRouteResult(
                {"error": f"Session {session_id} not found"}, HTTPStatus.NOT_FOUND
            )
        return JsonRouteResult(session)

    if path.startswith("/api/ultra-models/models/") and path.endswith("/calibrate"):
        model_id = (
            decoded_path_identifier(path, "/api/ultra-models/models/", "/calibrate")
            or ""
        ).strip()
        calibration = deps.ultra_model_service.calibrate_for_hardware(
            model_id, project=project, owner=owner
        )
        if "error" in calibration:
            return JsonRouteResult(calibration, HTTPStatus.NOT_FOUND)
        return JsonRouteResult(calibration)

    return None


def handle_post(path: str, deps: ModelServeRouteDependencies) -> JsonRouteResult | None:
    """Handle POST requests for model serve endpoints."""
    if not path.startswith(("/api/model-serve/", "/api/ultra-models/")):
        return None

    payload = deps.read_json()
    project = str(payload.get("project", "")).strip() or "default"
    owner = deps.auth_scope_owner(payload)

    # G20: Model Serve routes
    if path == "/api/model-serve/plans":
        model_id = str(payload.get("model_id", "")).strip()
        model_path = str(payload.get("model_path", "")).strip()
        if not model_id or not model_path:
            return JsonRouteResult(
                {"error": "model_id and model_path required"}, HTTPStatus.BAD_REQUEST
            )

        # host and port are echoed into the plan's launch command line, so only a
        # plain host name/address and a real TCP port may reach it.
        host = str(payload.get("host", "127.0.0.1")).strip()
        try:
            port = strict_int(payload.get("port", 8000), "port")
        except ValueError:
            return bad_request("port must be an integer.")
        if (
            not re.fullmatch(r"[A-Za-z0-9.\-:\[\]]{1,253}", host)
            or not 1 <= port <= 65535
        ):
            return JsonRouteResult(
                {
                    "error": "host must be a plain host name or address and port 1-65535."
                },
                HTTPStatus.BAD_REQUEST,
            )

        try:
            plan = deps.serve_manager.create_serve_plan(
                model_id=model_id,
                model_path=model_path,
                host=host,
                port=port,
                project=project,
                owner=owner,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if "loopback" in str(exc):
                return JsonRouteResult({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            # An OSError names the resolved path, which shows the server's own folders.
            reason = public_error_text(
                exc,
                "the model file could not be opened.",
                keep=(ValueError, RuntimeError),
            )
            return bad_request(f"Model is not admitted from NVMe: {reason}")
        return JsonRouteResult(plan, HTTPStatus.CREATED)

    if path.startswith("/api/model-serve/sessions/") and path.endswith("/start"):
        session_id = (
            decoded_path_identifier(path, "/api/model-serve/sessions/", "/start") or ""
        ).strip()
        result = deps.serve_manager.start_serve(
            session_id, project=project, owner=owner
        )
        if "error" in result:
            return JsonRouteResult(result, _serve_status(str(result["error"])))
        return JsonRouteResult(result)

    if path.startswith("/api/model-serve/sessions/") and path.endswith("/stop"):
        session_id = (
            decoded_path_identifier(path, "/api/model-serve/sessions/", "/stop") or ""
        ).strip()
        result = deps.serve_manager.stop_serve(session_id, project=project, owner=owner)
        if "error" in result:
            return JsonRouteResult(result, _serve_status(str(result["error"])))
        return JsonRouteResult(result)

    # G22: Ultra Model routes
    if path.startswith("/api/ultra-models/models/") and path.endswith("/download"):
        model_id = (
            decoded_path_identifier(path, "/api/ultra-models/models/", "/download")
            or ""
        ).strip()
        result = deps.ultra_model_service.download_model(
            model_id, project=project, owner=owner
        )
        if "error" in result:
            return JsonRouteResult(result, _serve_status(str(result["error"])))
        return JsonRouteResult(result)

    if path == "/api/ultra-models/sessions":
        model_id = str(payload.get("model_id", "")).strip()
        if not model_id:
            return JsonRouteResult(
                {"error": "model_id required"}, HTTPStatus.BAD_REQUEST
            )

        result = deps.ultra_model_service.create_session(
            model_id=model_id,
            session_name=str(payload.get("name", "")).strip() or None,
            project=project,
            owner=owner,
        )
        if "error" in result:
            return JsonRouteResult(result, _serve_status(str(result["error"])))
        return JsonRouteResult(result, HTTPStatus.CREATED)

    if path.startswith("/api/ultra-models/sessions/") and path.endswith("/launch"):
        session_id = (
            decoded_path_identifier(path, "/api/ultra-models/sessions/", "/launch")
            or ""
        ).strip()
        result = deps.ultra_model_service.launch_session(
            session_id, project=project, owner=owner
        )
        if "error" in result:
            return JsonRouteResult(result, _serve_status(str(result["error"])))
        return JsonRouteResult(result)

    if path.startswith("/api/ultra-models/sessions/") and path.endswith("/stop"):
        session_id = (
            decoded_path_identifier(path, "/api/ultra-models/sessions/", "/stop") or ""
        ).strip()
        result = deps.ultra_model_service.stop_session(
            session_id, project=project, owner=owner
        )
        if "error" in result:
            return JsonRouteResult(result, _serve_status(str(result["error"])))
        return JsonRouteResult(result)

    if path.startswith("/api/ultra-models/sessions/") and path.endswith("/reload"):
        session_id = (
            decoded_path_identifier(path, "/api/ultra-models/sessions/", "/reload")
            or ""
        ).strip()
        result = deps.ultra_model_service.reload_session(
            session_id, project=project, owner=owner
        )
        if "error" in result:
            return JsonRouteResult(result, _serve_status(str(result["error"])))
        return JsonRouteResult(result)

    return None
