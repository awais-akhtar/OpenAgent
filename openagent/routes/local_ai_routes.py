"""Local AI and model operations route contracts and handlers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from . import JsonRouteResult
from ._contracts import route_contract

ROUTE_GROUP = "local_ai"
ROUTES = (
    ("GET", "/api/models"),
    ("GET", "/api/model-policy"),
    ("GET", "/api/settings/runtime"),
    ("POST", "/api/settings/runtime"),
    ("POST", "/api/models/discover"),
    ("GET", "/api/local-ai/jobs"),
    ("POST", "/api/local-ai/jobs"),
    ("GET", "/api/local-ai/jobs/{id}"),
    ("POST", "/api/local-ai/jobs/cancel"),
    ("GET", "/api/local-ai/status"),
    ("GET", "/api/local-ai/setup/status"),
    ("GET", "/api/local-ai/smooth-runtime"),
    ("GET", "/api/local-ai/models"),
    ("GET", "/api/local-ai/benchmarks"),
    ("GET", "/api/local-ai/models/{id}/probe"),
    ("GET", "/api/local-ai/hardware"),
    ("GET", "/api/local-ai/adapters"),
    ("GET", "/api/local-ai/marketplace"),
    ("POST", "/api/local-ai/models/register"),
    ("POST", "/api/local-ai/models/download"),
    ("POST", "/api/local-ai/models/setup/job"),
    ("POST", "/api/local-ai/llamacpp/register"),
    ("POST", "/api/local-ai/models/auto-quantize"),
    ("POST", "/api/local-ai/models/delete"),
    ("POST", "/api/local-ai/models/{id}/dependencies"),
    ("POST", "/api/local-ai/models/{id}/tools"),
    ("POST", "/api/local-ai/benchmark"),
    ("POST", "/api/local-ai/cluster-plan"),
    ("POST", "/api/local-ai/models/quantize"),
    ("POST", "/api/local-ai/models/setup-chat"),
    ("POST", "/api/local-ai/ollama/pull"),
)


def contract() -> dict[str, object]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class LocalAiRouteDependencies:
    local_ai: Any  # LocalAIInfrastructure
    read_json: Callable[[], dict[str, Any]]
    ollama_url: str = "http://localhost:11434"


def handle_get(
    path: str, query: str, deps: LocalAiRouteDependencies
) -> JsonRouteResult | None:
    """Serve setup status; other GET routes are owned by runtime.py."""
    if path == "/api/local-ai/setup/status":
        return JsonRouteResult(deps.local_ai.model_tool_status())
    return None
