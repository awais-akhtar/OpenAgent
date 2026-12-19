"""MCP runtime route contracts."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

from ..domain.developer.mcp_runtime import MCPRuntime
from . import JsonRouteResult, decoded_path_identifier
from .request_parsing import (
    bad_request,
    error_result,
    finite_float,
    not_found,
    object_list,
)
from ._contracts import route_contract


ROUTE_GROUP = "mcp_runtime"
ROUTES = (
    ("GET", "/api/mcp/servers"),
    ("GET", "/api/mcp/tools"),
    ("GET", "/api/mcp/permissions"),
    ("POST", "/api/mcp/servers"),
    ("POST", "/api/mcp/servers/{id}/reconnect"),
    ("POST", "/api/mcp/tools/{id}/invoke"),
    ("PATCH", "/api/mcp/tools/{id}"),
)


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


def _identifier(path: str, prefix: str, suffix: str = "") -> str | None:
    value = decoded_path_identifier(path, prefix, suffix)
    return value if value and "/" not in value else None


@dataclass(frozen=True)
class MCPRuntimeRouteDependencies:
    runtime: MCPRuntime
    first: Any
    parse_bool: Any
    parse_int: Any
    query_owner: Any
    payload_owner: Any
    read_json: Any


def handle_get(
    path: str, query: str, deps: MCPRuntimeRouteDependencies
) -> JsonRouteResult | None:
    if not path.startswith("/api/mcp"):
        return None
    params = parse_qs(query)
    project = deps.first(params, "project") or "default"
    owner = deps.query_owner(params)
    if path == "/api/mcp/servers":
        return JsonRouteResult(
            {
                "servers": deps.runtime.list_servers(
                    project=project,
                    owner=owner,
                    limit=deps.parse_int(deps.first(params, "limit"), default=100),
                )
            }
        )
    if path == "/api/mcp/tools":
        enabled_raw = deps.first(params, "enabled")
        enabled = (
            None if enabled_raw is None else deps.parse_bool(enabled_raw, default=True)
        )
        return JsonRouteResult(
            {"tools": deps.runtime.tools(project=project, owner=owner, enabled=enabled)}
        )
    if path == "/api/mcp/permissions":
        return JsonRouteResult(
            {
                "permissions": deps.runtime.permissions(
                    project=project,
                    owner=owner,
                    limit=deps.parse_int(deps.first(params, "limit"), default=100),
                )
            }
        )
    return None


def handle_post(path: str, deps: MCPRuntimeRouteDependencies) -> JsonRouteResult | None:
    server_id = _identifier(path, "/api/mcp/servers/", "/reconnect")
    tool_id = _identifier(path, "/api/mcp/tools/", "/invoke")
    if path != "/api/mcp/servers" and server_id is None and tool_id is None:
        return None
    payload = deps.read_json()
    owner = deps.payload_owner(payload)
    project = str(payload.get("project", "default")).strip() or "default"
    try:
        if path == "/api/mcp/servers":
            server = deps.runtime.register_server(
                name=str(payload.get("name", "")).strip(),
                project=project,
                owner=owner,
                transport=str(payload.get("transport", "stdio")).strip() or "stdio",
                command=[str(item) for item in payload.get("command", [])]
                if isinstance(payload.get("command"), list)
                else [],
                endpoint=str(payload.get("endpoint", "")),
                tools=object_list(payload.get("tools"), "tools"),
                metadata=payload.get("metadata")
                if isinstance(payload.get("metadata"), dict)
                else {},
            )
            return JsonRouteResult({"server": server}, HTTPStatus.CREATED)
        if server_id is not None:
            return JsonRouteResult(
                {
                    "server": deps.runtime.reconnect(
                        server_id, project=project, owner=owner
                    )
                }
            )
        if tool_id is not None:
            result = deps.runtime.invoke_tool(
                tool_id,
                arguments=payload.get("arguments")
                if isinstance(payload.get("arguments"), dict)
                else {},
                project=project,
                owner=owner,
                approval_id=str(payload.get("approval_id", "")).strip(),
                timeout_seconds=finite_float(
                    payload.get("timeout_seconds", 30), "timeout_seconds"
                ),
                max_output_bytes=deps.parse_int(
                    payload.get("max_output_bytes"), default=100_000
                ),
            )
            return JsonRouteResult({"result": result})
    except KeyError as exc:
        return not_found(exc)
    except PermissionError as exc:
        return error_result(HTTPStatus.PRECONDITION_REQUIRED, exc)
    except ValueError as exc:
        return bad_request(exc)
    except (OSError, TimeoutError, RuntimeError) as exc:
        return error_result(
            HTTPStatus.BAD_GATEWAY, exc, fallback="The MCP server could not be reached."
        )
    return None


def handle_patch(
    path: str, deps: MCPRuntimeRouteDependencies
) -> JsonRouteResult | None:
    tool_id = _identifier(path, "/api/mcp/tools/")
    if tool_id is None:
        return None
    payload = deps.read_json()
    try:
        tool = deps.runtime.patch_tool(
            tool_id,
            project=str(payload.get("project", "default")).strip() or "default",
            owner=deps.payload_owner(payload),
            enabled=deps.parse_bool(payload.get("enabled"), default=True)
            if "enabled" in payload
            else None,
            approval_required=deps.parse_bool(
                payload.get("approval_required"), default=True
            )
            if "approval_required" in payload
            else None,
            reason=str(payload.get("reason", "")),
        )
        return JsonRouteResult({"tool": tool})
    except KeyError as exc:
        return not_found(exc)
