"""Workflow HTTP contracts and request handlers."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs, unquote

from ..domain.automation.workflows import WorkflowSafetyError
from . import JsonRouteResult, StreamRouteResult
from .request_parsing import bad_request, not_found
from ._account_space import body_in_space, in_space, query_in_space
from ._contracts import route_contract
from ._event_follow import follow_events

ROUTE_GROUP = "workflows"
# A run in any other state (completed, failed, skipped, planned) has no more events coming.
ACTIVE_RUN_STATUSES = frozenset({"running", "queued", "pending"})
ROUTES = (
    ("GET", "/api/workflows"),
    ("POST", "/api/workflows"),
    ("PUT", "/api/workflows/{id}"),
    ("DELETE", "/api/workflows/{id}"),
    ("GET", "/api/workflows/builder"),
    ("GET", "/api/workflows/visual"),
    ("POST", "/api/workflows/run"),
    ("POST", "/api/workflows/{id}/run"),
    ("POST", "/api/workflows/run-due"),
    ("POST", "/api/workflows/event"),
    ("GET", "/api/workflows/layout"),
    ("POST", "/api/workflows/layout"),
    ("GET", "/api/workflow-runs"),
    # Phase X2: Event stream contracts for workflow runs
    ("GET", "/api/workflows/runs/{id}/events"),
    ("GET", "/api/workflows/runs/{id}/events/stream"),
)


def contract() -> dict[str, object]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class WorkflowRouteDependencies:
    store: Any
    workflows: Any
    read_json: Callable[[], dict[str, Any]]
    first: Callable[[dict[str, list[str]], str], str | None]
    parse_int: Callable[..., int]
    parse_bool: Callable[..., bool]
    # The signed-in account when accounts are enforced; empty in single-user mode.
    scope_owner: Callable[[], str] = lambda: ""


def _foreign(workflow_id: str, deps: WorkflowRouteDependencies) -> bool:
    """Whether a signed-in account is naming a workflow outside its own space.

    Routes by id name no project; single-user mode keeps its existing behaviour.
    """
    owner = deps.scope_owner()
    if not owner:
        return False
    workflow = deps.store.get_workflow(workflow_id)
    return workflow is None or not in_space(workflow["project"], owner)


def _workflow_id(path: str) -> str | None:
    prefix = "/api/workflows/"
    if not path.startswith(prefix):
        return None
    suffix = path.removeprefix(prefix).strip("/")
    if (
        not suffix
        or "/" in suffix
        or suffix in {"builder", "visual", "layout", "run", "run-due", "event"}
    ):
        return None
    decoded = unquote(suffix)
    return decoded if "/" not in decoded and "\\" not in decoded else None


def _handle_get(
    path: str, query: str, deps: WorkflowRouteDependencies
) -> JsonRouteResult | None:
    params = parse_qs(query)

    # Phase X2: Workflow run event streams
    if path.startswith("/api/workflows/runs/") and (
        path.endswith("/events") or path.endswith("/events/stream")
    ):
        run_id = (
            path.removeprefix("/api/workflows/runs/")
            .replace("/events/stream", "")
            .replace("/events", "")
            .strip("/")
        )
        if not run_id or "/" in run_id:
            return JsonRouteResult(
                {"error": "run_id is required."}, HTTPStatus.BAD_REQUEST
            )

        after = (deps.first(params, "after") or "").strip()
        limit_raw = deps.first(params, "limit")
        try:
            limit = int(limit_raw) if limit_raw is not None else 100
        except (TypeError, ValueError):
            limit = 100

        # Stream endpoint: /api/workflows/runs/{id}/events/stream (SSE)
        if path.endswith("/events/stream"):
            try:
                project = deps.first(params, "project") or "default"
                # Raises KeyError (404) for an unknown run or one in another project.
                deps.store.get_workflow_run_status(run_id, project=project)

                def fetch(cursor: str, page_limit: int) -> list[dict[str, Any]]:
                    return deps.store.get_workflow_run_events(
                        run_id, after=cursor, limit=page_limit, project=project
                    )["events"]

                return StreamRouteResult(
                    follow_events(
                        subject={"run_id": run_id, "project": project},
                        cursor=after,
                        fetch=fetch,
                        status=lambda: deps.store.get_workflow_run_status(
                            run_id, project=project
                        ),
                        is_terminal=lambda state: state not in ACTIVE_RUN_STATUSES,
                    ),
                    {"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
                )
            except KeyError:
                return not_found("Workflow run not found.")

        # Non-stream endpoint: /api/workflows/runs/{id}/events (JSON)
        try:
            events = deps.store.get_workflow_run_events(
                run_id, after=after, limit=limit, project=deps.first(params, "project")
            )
            return JsonRouteResult(events)
        except KeyError:
            return not_found("Workflow run not found.")

    if path == "/api/workflows":
        records = deps.store.list_workflows(
            project=deps.first(params, "project"),
            limit=deps.parse_int(deps.first(params, "limit"), default=100),
        )
        return JsonRouteResult(
            {
                "workflows": [
                    {**workflow, "trigger": deps.workflows.get_trigger(workflow["id"])}
                    for workflow in records
                ]
            }
        )
    if path == "/api/workflows/builder":
        return JsonRouteResult(deps.workflows.builder_schema())
    if path == "/api/workflows/visual":
        workflow_id = deps.first(params, "workflow_id") or ""
        records = deps.store.list_workflows(
            project=deps.first(params, "project"), limit=200
        )
        workflow = next(
            (item for item in records if item.get("id") == workflow_id), None
        )
        if not workflow:
            return JsonRouteResult({"nodes": [], "edges": []})
        steps = workflow.get("steps") or []
        nodes = [
            {
                "id": "trigger",
                "label": workflow.get("trigger_type", "Manual trigger"),
                "x": 0,
                "y": 20,
            }
        ]
        nodes.extend(
            {
                "id": f"s{index}",
                "label": str(step.get("action", step.get("type", "step"))),
                "x": (index + 1) * 130,
                "y": 20,
            }
            for index, step in enumerate(steps)
        )
        edges = [
            {"source": nodes[index]["id"], "target": nodes[index + 1]["id"]}
            for index in range(len(nodes) - 1)
        ]
        return JsonRouteResult({"nodes": nodes, "edges": edges, "workflow": workflow})
    if path == "/api/workflows/layout":
        workflow_id = deps.first(params, "workflow_id")
        if not workflow_id:
            return JsonRouteResult(
                {"error": "workflow_id is required."}, HTTPStatus.BAD_REQUEST
            )
        if _foreign(workflow_id, deps):
            return JsonRouteResult(
                {"error": "Workflow not found."}, HTTPStatus.NOT_FOUND
            )
        return JsonRouteResult({"layout": deps.workflows.get_layout(workflow_id)})
    if path == "/api/workflow-runs":
        return JsonRouteResult(
            {
                "runs": deps.store.list_workflow_runs(
                    project=deps.first(params, "project"),
                    limit=deps.parse_int(deps.first(params, "limit"), default=100),
                )
            }
        )
    return None


def _owns_post(path: str) -> bool:
    static_paths = {
        route for method, route in ROUTES if method == "POST" and "{" not in route
    }
    if path in static_paths:
        return True
    return path.endswith("/run") and _workflow_id(path.removesuffix("/run")) is not None


def _handle_post(path: str, deps: WorkflowRouteDependencies) -> JsonRouteResult | None:
    payload = deps.read_json()
    if path == "/api/workflows":
        name = str(payload.get("name", "")).strip()
        steps = payload.get("steps", [])
        if not name:
            return JsonRouteResult(
                {"error": "A workflow name is required."}, HTTPStatus.BAD_REQUEST
            )
        if not isinstance(steps, list):
            return JsonRouteResult(
                {"error": "Workflow steps must be a list."}, HTTPStatus.BAD_REQUEST
            )
        try:
            workflow = deps.workflows.create(
                name=name,
                steps=[step for step in steps if isinstance(step, dict)],
                project=str(payload.get("project", "default")).strip() or "default",
                description=str(payload.get("description", "")),
                trigger_type=str(payload.get("trigger_type", "manual")),
                trigger=payload.get("trigger")
                if isinstance(payload.get("trigger"), dict)
                else {},
            )
        except ValueError as exc:
            return bad_request(exc)
        return JsonRouteResult({"workflow": workflow}, HTTPStatus.CREATED)
    if path == "/api/workflows/run" or (
        path.startswith("/api/workflows/") and path.endswith("/run")
    ):
        workflow_id = str(payload.get("workflow_id", "")).strip()
        if not workflow_id and path.endswith("/run"):
            parts = path.strip("/").split("/")
            if len(parts) == 4 and parts[:2] == ["api", "workflows"]:
                workflow_id = unquote(parts[2])
        if not workflow_id:
            return JsonRouteResult(
                {"error": "workflow_id is required."}, HTTPStatus.BAD_REQUEST
            )
        if _foreign(workflow_id, deps):
            return JsonRouteResult(
                {"error": f"Unknown workflow '{workflow_id}'."}, HTTPStatus.BAD_REQUEST
            )
        try:
            run = deps.workflows.run(
                workflow_id,
                allow_network=deps.parse_bool(
                    payload.get("allow_network"), default=False
                ),
                dry_run=deps.parse_bool(payload.get("dry_run"), default=False),
            )
        except (ValueError, WorkflowSafetyError) as exc:
            return bad_request(exc)
        return JsonRouteResult({"run": run}, HTTPStatus.CREATED)
    if path == "/api/workflows/run-due":
        runs = deps.workflows.run_due_schedules(
            allow_network=deps.parse_bool(payload.get("allow_network"), default=False),
            # An account runs only its own due schedules.
            project=payload["project"] if deps.scope_owner() else None,
        )
        return JsonRouteResult({"runs": runs}, HTTPStatus.CREATED)
    if path == "/api/workflows/event":
        event_name = str(payload.get("event_name", "")).strip()
        if not event_name:
            return JsonRouteResult(
                {"error": "event_name is required."}, HTTPStatus.BAD_REQUEST
            )
        try:
            result = deps.workflows.trigger_event(
                event_name,
                payload=payload.get("payload")
                if isinstance(payload.get("payload"), dict)
                else {},
                project=str(payload.get("project", "default")).strip() or "default",
                allow_network=deps.parse_bool(
                    payload.get("allow_network"), default=False
                ),
            )
        except (ValueError, WorkflowSafetyError) as exc:
            return bad_request(exc)
        return JsonRouteResult(result, HTTPStatus.CREATED)
    if path == "/api/workflows/layout":
        if _foreign(str(payload.get("workflow_id", "")).strip(), deps):
            return JsonRouteResult(
                {"error": "Workflow not found."}, HTTPStatus.BAD_REQUEST
            )
        try:
            layout = deps.workflows.save_layout(
                str(payload.get("workflow_id", "")).strip(),
                payload.get("layout")
                if isinstance(payload.get("layout"), dict)
                else {},
            )
        except ValueError as exc:
            return bad_request(exc)
        return JsonRouteResult({"layout": layout}, HTTPStatus.CREATED)
    return None


def handle_put(path: str, deps: WorkflowRouteDependencies) -> JsonRouteResult | None:
    workflow_id = _workflow_id(path)
    if workflow_id is None:
        return None
    if _foreign(workflow_id, deps):
        return JsonRouteResult({"error": "Workflow not found."}, HTTPStatus.NOT_FOUND)
    payload = deps.read_json()
    try:
        result = deps.workflows.update(
            workflow_id,
            name=str(payload["name"]) if "name" in payload else None,
            description=str(payload["description"])
            if "description" in payload
            else None,
            steps=payload["steps"] if isinstance(payload.get("steps"), list) else None,
            trigger_type=str(payload["trigger_type"])
            if "trigger_type" in payload
            else None,
            trigger=payload["trigger"]
            if isinstance(payload.get("trigger"), dict)
            else None,
            enabled=deps.parse_bool(payload.get("enabled"), default=False)
            if "enabled" in payload
            else None,
        )
    except KeyError:
        return not_found("Workflow not found.")
    except ValueError as exc:
        return bad_request(exc)
    return JsonRouteResult({"workflow": result})


def handle_delete(path: str, deps: WorkflowRouteDependencies) -> JsonRouteResult | None:
    workflow_id = _workflow_id(path)
    if workflow_id is None:
        return None
    if _foreign(workflow_id, deps):
        return JsonRouteResult({"error": "Workflow not found."}, HTTPStatus.NOT_FOUND)
    try:
        result = deps.workflows.delete(workflow_id)
    except KeyError:
        return not_found("Workflow not found.")
    return JsonRouteResult(result)


# Each account keeps its own workflows; see ``_account_space``.
handle_get = query_in_space(_handle_get)
handle_post = body_in_space(_handle_post, _owns_post)
