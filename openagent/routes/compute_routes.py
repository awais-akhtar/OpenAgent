"""Capability and plan routes for the unified compute decision layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..domain.models.compute_router import ComputeRequest, ComputeRouter
from . import JsonRouteResult
from .request_parsing import bad_request, finite_float, strict_int
from ._contracts import route_contract


ROUTE_GROUP = "compute_router"
ROUTES = (("GET", "/api/compute/status"), ("POST", "/api/compute/plan"))


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class ComputeRouteDependencies:
    router: ComputeRouter
    read_json: Any


def handle_get(path: str, deps: ComputeRouteDependencies) -> JsonRouteResult | None:
    if path == "/api/compute/status":
        return JsonRouteResult(deps.router.status())
    return None


def handle_post(path: str, deps: ComputeRouteDependencies) -> JsonRouteResult | None:
    if path != "/api/compute/plan":
        return None
    payload = deps.read_json()
    try:
        request = ComputeRequest(
            task=str(payload.get("task", "chat")),
            model=str(payload.get("model", "")),
            allow_external=_as_bool(payload.get("allow_external"), False),
            target_latency_ms=strict_int(
                payload.get("target_latency_ms", 0), "target_latency_ms"
            ),
            memory_budget_gb=finite_float(
                payload.get("memory_budget_gb", 0), "memory_budget_gb"
            ),
            require_streaming=_as_bool(payload.get("require_streaming"), False),
        )
    except ValueError as exc:
        return bad_request(exc)
    return JsonRouteResult(deps.router.plan(request))


def _as_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError("Boolean compute options must be true or false.")
