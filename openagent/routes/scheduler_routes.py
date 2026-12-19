"""Scheduler and notification route contracts."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs, unquote

from ..domain.automation.scheduler import Scheduler
from . import JsonRouteResult, choice
from .request_parsing import bad_request, not_found
from ._contracts import route_contract


ROUTE_GROUP = "scheduler"
ROUTES = (
    ("GET", "/api/tasks"),
    ("GET", "/api/tasks/notifications"),
    ("GET", "/api/tasks/{id}"),
    ("GET", "/api/tasks/{id}/runs"),
    ("GET", "/api/tasks/{id}/destinations"),
    ("GET", "/api/tasks/{id}/deliveries"),
    ("GET", "/api/scheduler/autonomous/status"),
    ("POST", "/api/tasks"),
    ("POST", "/api/tasks/parse"),
    ("POST", "/api/tasks/run-due"),
    ("POST", "/api/tasks/notifications"),
    ("POST", "/api/tasks/notifications/{id}/read"),
    ("POST", "/api/tasks/{id}/pause"),
    ("POST", "/api/tasks/{id}/resume"),
    ("POST", "/api/tasks/{id}/stop"),
    ("POST", "/api/tasks/{id}/revert"),
    ("POST", "/api/tasks/{id}/clear-cache"),
    ("POST", "/api/tasks/{id}/dependencies"),
    ("POST", "/api/tasks/{id}/webhook"),
    ("POST", "/api/tasks/{id}/destinations"),
    ("POST", "/api/tasks/{id}/delete"),
    ("POST", "/api/scheduler/autonomous/start"),
    ("POST", "/api/scheduler/autonomous/stop"),
    ("POST", "/api/scheduler/autonomous/execute-once"),
    ("PATCH", "/api/tasks/{id}"),
)


LOGGER = logging.getLogger(__name__)
MAX_RUN_DUE_LIMIT = 100


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class SchedulerRouteDependencies:
    scheduler: Scheduler
    autonomous_scheduler: Any
    first: Any
    parse_bool: Any
    parse_int: Any
    query_owner: Any
    payload_owner: Any
    read_json: Any


def handle_get(
    path: str, query: str, deps: SchedulerRouteDependencies
) -> JsonRouteResult | None:
    if path == "/api/scheduler/autonomous/status":
        status = deps.autonomous_scheduler.get_worker_status("default")
        return JsonRouteResult(status)

    if not path.startswith("/api/tasks"):
        return None
    params = parse_qs(query)
    project = deps.first(params, "project") or "default"
    owner = deps.query_owner(params) or "local"
    # A per-task lookup is checked against the project the caller names; with
    # none named it is unchanged (the owner check still applies).
    task_project = (deps.first(params, "project") or "").strip()
    if path == "/api/tasks":
        return JsonRouteResult(
            {
                "tasks": deps.scheduler.list_tasks(
                    project=project,
                    owner=owner,
                    status=deps.first(params, "status") or "",
                    limit=deps.parse_int(deps.first(params, "limit"), default=100),
                )
            }
        )
    if path == "/api/tasks/notifications":
        return JsonRouteResult(
            {
                "notifications": deps.scheduler.notifications(
                    project=project,
                    owner=owner,
                    unread_only=deps.parse_bool(
                        deps.first(params, "unread"), default=False
                    ),
                    limit=deps.parse_int(deps.first(params, "limit"), default=100),
                )
            }
        )
    if path.startswith("/api/tasks/"):
        suffix = unquote(path.removeprefix("/api/tasks/")).strip("/")
        if suffix.endswith("/runs"):
            task_id = suffix.removesuffix("/runs").strip("/")
            try:
                return JsonRouteResult(
                    {
                        "runs": deps.scheduler.run_history(
                            task_id,
                            owner=owner,
                            project=task_project,
                            limit=deps.parse_int(
                                deps.first(params, "limit"), default=100
                            ),
                        )
                    }
                )
            except KeyError as exc:
                return not_found(exc)
        if suffix.endswith("/destinations"):
            task_id = suffix.removesuffix("/destinations").strip("/")
            try:
                return JsonRouteResult(
                    {
                        "destinations": deps.scheduler.output_destinations(
                            task_id, owner=owner, project=task_project
                        )
                    }
                )
            except KeyError as exc:
                return not_found(exc)
        if suffix.endswith("/deliveries"):
            task_id = suffix.removesuffix("/deliveries").strip("/")
            try:
                return JsonRouteResult(
                    {
                        "deliveries": deps.scheduler.delivery_history(
                            task_id,
                            owner=owner,
                            project=task_project,
                            limit=deps.parse_int(
                                deps.first(params, "limit"), default=100
                            ),
                        )
                    }
                )
            except KeyError as exc:
                return not_found(exc)
        try:
            return JsonRouteResult(
                {
                    "task": deps.scheduler.get_task(
                        suffix, owner=owner, project=task_project
                    )
                }
            )
        except KeyError as exc:
            return not_found(exc)
    return None


_NOTIFICATION_LEVELS = frozenset({"info", "success", "warning", "error"})


def handle_post(path: str, deps: SchedulerRouteDependencies) -> JsonRouteResult | None:
    if path == "/api/scheduler/autonomous/start":
        try:
            result = deps.autonomous_scheduler.start_worker("default")
            return JsonRouteResult(result)
        except ValueError as exc:
            return bad_request(exc)

    if path == "/api/scheduler/autonomous/stop":
        result = deps.autonomous_scheduler.stop_worker("default")
        return JsonRouteResult(result)

    if path == "/api/scheduler/autonomous/execute-once":
        try:
            result = deps.autonomous_scheduler.execute_worker_once("default")
            return JsonRouteResult(result)
        except Exception:
            # The worker's own failure text can carry paths and internals; it is in the server log.
            LOGGER.exception("autonomous execute-once failed")
            return JsonRouteResult(
                {"error": "The autonomous scheduler could not run once."},
                HTTPStatus.BAD_REQUEST,
            )

    if not path.startswith("/api/tasks"):
        return None
    payload = deps.read_json()
    owner = deps.payload_owner(payload) or "local"
    project = str(payload.get("project", "default")).strip() or "default"
    task_project = str(payload.get("project") or "").strip()
    try:
        if path == "/api/tasks":
            task = deps.scheduler.create_task(
                title=str(payload.get("title", "")).strip(),
                project=project,
                owner=owner,
                task_type=str(payload.get("task_type", "reminder")).strip()
                or "reminder",
                schedule=payload.get("schedule")
                if isinstance(payload.get("schedule"), dict)
                else {},
                payload=payload.get("payload")
                if isinstance(payload.get("payload"), dict)
                else {},
            )
            return JsonRouteResult({"task": task}, HTTPStatus.CREATED)
        if path == "/api/tasks/parse":
            return JsonRouteResult(
                {
                    "task": deps.scheduler.create_from_text(
                        str(payload.get("text", "")), project=project, owner=owner
                    )
                },
                HTTPStatus.CREATED,
            )
        if path == "/api/tasks/run-due":
            return JsonRouteResult(
                deps.scheduler.run_due(
                    project=project,
                    owner=owner or "local",
                    limit=max(
                        1,
                        min(
                            deps.parse_int(str(payload.get("limit", "25")), default=25),
                            MAX_RUN_DUE_LIMIT,
                        ),
                    ),
                )
            )
        if path == "/api/tasks/notifications":
            body_text = str(payload.get("body", ""))
            # The title was defaulted and the body was not required, so an
            # empty body queued a notification reading "OpenAgent notification"
            # with nothing in it.
            if not body_text.strip():
                return JsonRouteResult(
                    {"error": "body is required."}, HTTPStatus.BAD_REQUEST
                )
            try:
                level = choice(
                    str(payload.get("level", "info")).strip() or "info",
                    _NOTIFICATION_LEVELS,
                    "level",
                    message="level must be info, success, warning or error.",
                )
            except ValueError as exc:
                return bad_request(exc)
            notification_task_id = str(payload.get("task_id", "")).strip()
            if notification_task_id:
                # A notification may only point at a task the caller owns (KeyError -> 404, same as an unknown id).
                deps.scheduler.get_task(
                    notification_task_id,
                    owner=owner or "local",
                    project=project,
                )
            notification = deps.scheduler.add_notification(
                title=str(payload.get("title", "")).strip() or "OpenAgent notification",
                body=body_text,
                project=project,
                owner=owner,
                task_id=notification_task_id,
                level=level,
            )
            return JsonRouteResult({"notification": notification}, HTTPStatus.CREATED)
        if path.startswith("/api/tasks/notifications/") and path.endswith("/read"):
            notification_id = unquote(
                path.removeprefix("/api/tasks/notifications/").removesuffix("/read")
            ).strip("/")
            return JsonRouteResult(
                {
                    "notification": deps.scheduler.mark_notification_read(
                        notification_id,
                        project=project,
                        owner=owner or "local",
                    )
                }
            )
        if path.startswith("/api/tasks/") and path.endswith("/pause"):
            task_id = unquote(
                path.removeprefix("/api/tasks/").removesuffix("/pause")
            ).strip("/")
            return JsonRouteResult(
                {
                    "task": deps.scheduler.pause(
                        task_id, owner=owner or "local", project=task_project
                    )
                }
            )
        if path.startswith("/api/tasks/") and path.endswith("/resume"):
            task_id = unquote(
                path.removeprefix("/api/tasks/").removesuffix("/resume")
            ).strip("/")
            return JsonRouteResult(
                {
                    "task": deps.scheduler.resume(
                        task_id, owner=owner or "local", project=task_project
                    )
                }
            )
        if path.startswith("/api/tasks/"):
            suffix = unquote(path.removeprefix("/api/tasks/")).strip("/")
            action = suffix.rsplit("/", 1)[-1] if "/" in suffix else ""
            task_id = suffix.rsplit("/", 1)[0] if action else suffix
            scope_owner = owner or "local"
            if action == "stop":
                return JsonRouteResult(
                    {
                        "task": deps.scheduler.stop(
                            task_id, owner=scope_owner, project=task_project
                        )
                    }
                )
            if action == "revert":
                return JsonRouteResult(
                    {
                        "task": deps.scheduler.revert(
                            task_id, owner=scope_owner, project=task_project
                        )
                    }
                )
            if action == "clear-cache":
                return JsonRouteResult(
                    deps.scheduler.clear_cache(
                        task_id, owner=scope_owner, project=task_project
                    )
                )
            if action == "dependencies":
                values = payload.get("dependency_ids")
                return JsonRouteResult(
                    deps.scheduler.set_dependencies(
                        task_id,
                        [str(item) for item in values]
                        if isinstance(values, list)
                        else [],
                        owner=scope_owner,
                        project=task_project,
                    )
                )
            if action == "webhook":
                return JsonRouteResult(
                    {
                        "webhook": deps.scheduler.create_webhook(
                            task_id,
                            str(payload.get("target_url", "")),
                            owner=scope_owner,
                            project=task_project,
                        )
                    },
                    HTTPStatus.CREATED,
                )
            if action == "destinations":
                destination = deps.scheduler.add_output_destination(
                    task_id,
                    str(payload.get("destination_type", "run_history")),
                    config=payload.get("config")
                    if isinstance(payload.get("config"), dict)
                    else {},
                    owner=scope_owner,
                    project=task_project,
                    allow_external=deps.parse_bool(
                        payload.get("allow_external"), default=False
                    ),
                )
                return JsonRouteResult({"destination": destination}, HTTPStatus.CREATED)
            if action == "delete":
                return JsonRouteResult(
                    deps.scheduler.delete(
                        task_id, owner=scope_owner, project=task_project
                    )
                )
    except KeyError as exc:
        return not_found(exc)
    except ValueError as exc:
        return bad_request(exc)
    return None


def handle_patch(path: str, deps: SchedulerRouteDependencies) -> JsonRouteResult | None:
    if not path.startswith("/api/tasks/"):
        return None
    payload = deps.read_json()
    owner = deps.payload_owner(payload, default="local") or "local"
    task_id = unquote(path.removeprefix("/api/tasks/")).strip("/")
    try:
        return JsonRouteResult(
            {
                "task": deps.scheduler.update_task(
                    task_id,
                    patch=payload,
                    owner=owner,
                    project=str(payload.get("project") or "").strip(),
                )
            }
        )
    except KeyError as exc:
        return not_found(exc)
    except ValueError as exc:
        return bad_request(exc)
