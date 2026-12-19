"""Autonomous codebase workspace API contracts."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

from ..codebase import CodebaseService
from ..codebase.sandbox import UntrustedFilesError
from ..model_gateway import ProviderConfigurationError, ProviderUnavailableError
from . import JsonRouteResult, decoded_path_identifier
from .request_parsing import (
    bad_request,
    conflict,
    error_result,
    key_error_text,
    not_found,
    optional_typed,
)
from ._contracts import route_contract


ROUTE_GROUP = "codebase"


ROUTES = (
    ("GET", "/api/codebase/run-admission"),
    ("GET", "/api/codebase/frameworks"),
    ("GET", "/api/codebase/projects"),
    ("GET", "/api/codebase/project-identities"),
    ("GET", "/api/codebase/projects/{id}"),
    ("GET", "/api/codebase/projects/{id}/tree"),
    ("GET", "/api/codebase/projects/{id}/file"),
    ("GET", "/api/codebase/projects/{id}/graph"),
    ("GET", "/api/codebase/runs"),
    ("GET", "/api/codebase/runs/{id}"),
    ("GET", "/api/codebase/goals"),
    ("GET", "/api/codebase/goals/{id}"),
    ("GET", "/api/codebase/runs/{id}/events"),
    ("GET", "/api/codebase/runs/{id}/events/stream"),
    ("POST", "/api/codebase/projects"),
    ("POST", "/api/codebase/projects/blank"),
    ("POST", "/api/codebase/folder-picker"),
    ("POST", "/api/codebase/preflight"),
    ("POST", "/api/codebase/projects/{id}/scan"),
    ("POST", "/api/codebase/projects/{id}/rebuild-workspace"),
    ("POST", "/api/codebase/projects/{id}/refresh-file"),
    ("POST", "/api/codebase/projects/{id}/ask"),
    ("POST", "/api/codebase/projects/{id}/propose-edit"),
    ("POST", "/api/codebase/projects/{id}/file"),
    ("POST", "/api/codebase/projects/{id}/paths"),
    ("POST", "/api/codebase/projects/{id}/tools"),
    ("GET", "/api/codebase/projects/{id}/preview"),
    ("GET", "/api/codebase/projects/{id}/preview/logs"),
    ("POST", "/api/codebase/projects/{id}/preview"),
    ("POST", "/api/codebase/projects/{id}/preview/stop"),
    ("POST", "/api/codebase/runs"),
    ("POST", "/api/codebase/goals"),
    ("POST", "/api/codebase/goals/{id}/update"),
    ("POST", "/api/codebase/runs/{id}/cancel"),
    ("POST", "/api/codebase/runs/{id}/resume"),
    ("POST", "/api/codebase/runs/{id}/tools"),
    ("POST", "/api/codebase/approvals/{id}/resolve"),
    ("POST", "/api/codebase/runs/{id}/snapshots/{snapshot_id}/restore"),
)


def _goal_shape(payload: dict[str, Any]) -> tuple[Any, ...]:
    """Validate the optional goal/run list and object fields, in the order the routes report them."""
    return (
        optional_typed(payload, "acceptance_criteria", list),
        optional_typed(payload, "constraints", dict),
        optional_typed(payload, "milestones", list),
        optional_typed(payload, "criterion_milestones", dict),
        optional_typed(payload, "role_models", dict),
    )


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class CodebaseRouteDependencies:
    codebase: CodebaseService
    first: Any
    parse_bool: Any
    parse_int: Any
    query_owner: Any
    payload_owner: Any
    read_json: Any


def handle_get(
    path: str, query: str, deps: CodebaseRouteDependencies
) -> JsonRouteResult | None:
    if not path.startswith("/api/codebase"):
        return None
    params = parse_qs(query)
    owner = deps.query_owner(params) or "local"
    try:
        if path == "/api/codebase/run-admission":
            return JsonRouteResult(
                deps.codebase.run_admission(
                    provider=str((params.get("provider") or ["auto"])[0]),
                    model=str((params.get("model") or [""])[0]),
                )
            )
        if path == "/api/codebase/frameworks":
            return JsonRouteResult({"frameworks": deps.codebase.framework_catalog()})
        if path == "/api/codebase/project-identities":
            # In auth-enforced mode query_owner is derived from the bearer
            # identity (and ignores a caller-supplied owner query parameter).
            # In local mode it follows the same local-owner contract as the
            # existing CodeQ project endpoints.
            return JsonRouteResult(deps.codebase.list_project_identities(owner=owner))
        if path == "/api/codebase/projects":
            return JsonRouteResult(
                {
                    "projects": deps.codebase.list_projects(
                        project=deps.first(params, "project") or "default", owner=owner
                    )
                }
            )
        if path == "/api/codebase/runs":
            return JsonRouteResult(
                {
                    "runs": deps.codebase.list_runs(
                        project=deps.first(params, "project") or "default",
                        owner=owner,
                        limit=deps.parse_int(deps.first(params, "limit"), default=50),
                    )
                }
            )
        if path == "/api/codebase/goals":
            return JsonRouteResult(
                {
                    "goals": deps.codebase.list_goals(
                        owner=owner,
                        codebase_project_id=deps.first(params, "codebase_project_id"),
                        limit=deps.parse_int(deps.first(params, "limit"), default=100),
                    )
                }
            )
        if path.startswith("/api/codebase/goals/"):
            goal_id = (
                decoded_path_identifier(path, "/api/codebase/goals/") or ""
            ).strip("/")
            if goal_id:
                return JsonRouteResult(
                    {"goal": deps.codebase.get_goal(goal_id, owner=owner)}
                )
        if path.startswith("/api/codebase/projects/"):
            remainder = (
                decoded_path_identifier(path, "/api/codebase/projects/") or ""
            ).strip("/")
            if remainder.endswith("/tree"):
                return JsonRouteResult(
                    deps.codebase.file_tree(
                        remainder.removesuffix("/tree"), owner=owner
                    )
                )
            if remainder.endswith("/file"):
                return JsonRouteResult(
                    {
                        "file": deps.codebase.read_file(
                            remainder.removesuffix("/file"),
                            deps.first(params, "path"),
                            owner=owner,
                        )
                    }
                )
            if remainder.endswith("/preview/logs"):
                return JsonRouteResult(
                    deps.codebase.preview_logs(
                        remainder.removesuffix("/preview/logs"),
                        owner=owner,
                        limit=deps.parse_int(
                            deps.first(params, "limit"), default=20_000
                        ),
                    )
                )
            if remainder.endswith("/preview"):
                return JsonRouteResult(
                    {
                        "preview": deps.codebase.preview_state(
                            remainder.removesuffix("/preview"), owner=owner
                        )
                    }
                )
            if remainder.endswith("/graph"):
                return JsonRouteResult(
                    deps.codebase.project_work_graph(
                        remainder.removesuffix("/graph"),
                        owner=owner,
                        limit=deps.parse_int(deps.first(params, "limit"), default=400),
                    )
                )
            return JsonRouteResult(
                {"project": deps.codebase.get_project(remainder, owner=owner)}
            )
        if path.startswith("/api/codebase/runs/"):
            remainder = (
                decoded_path_identifier(path, "/api/codebase/runs/") or ""
            ).strip("/")
            if remainder.endswith("/events/stream"):
                return None
            if remainder.endswith("/events"):
                run_id = remainder.removesuffix("/events")
                return JsonRouteResult(
                    {
                        "events": deps.codebase.events(
                            run_id,
                            owner=owner,
                            after=deps.parse_int(
                                deps.first(params, "after"), default=0
                            ),
                        )
                    }
                )
            return JsonRouteResult(
                {"run": deps.codebase.get_run(remainder, owner=owner)}
            )
    except (KeyError, FileNotFoundError) as exc:
        return not_found(key_error_text(exc))
    except (ValueError, OSError) as exc:
        return bad_request(exc, fallback="The codebase request could not be completed.")
    return None


def handle_post(path: str, deps: CodebaseRouteDependencies) -> JsonRouteResult | None:
    if not path.startswith("/api/codebase"):
        return None
    payload = deps.read_json()
    owner = deps.payload_owner(payload)
    try:
        if path == "/api/codebase/preflight":
            acceptance_criteria = payload.get("acceptance_criteria", [])
            if not isinstance(acceptance_criteria, list):
                raise ValueError("acceptance_criteria must be a list")
            return JsonRouteResult(
                {
                    "preflight": deps.codebase.framework_preflight(
                        str(payload.get("goal", "")).strip(),
                        codebase_project_id=str(
                            payload.get("codebase_project_id", "")
                        ).strip(),
                        owner=owner,
                        acceptance_criteria=tuple(
                            str(item).strip()
                            for item in acceptance_criteria
                            if str(item).strip()
                        ),
                    )
                }
            )
        if path == "/api/codebase/folder-picker":
            return JsonRouteResult({"path": deps.codebase.pick_source_folder()})
        if path == "/api/codebase/projects":
            project = deps.codebase.create_project(
                name=str(payload.get("name", "")).strip(),
                source_path=str(payload.get("source_path", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner,
                backend=str(payload.get("backend", "local")).strip() or "local",
            )
            return JsonRouteResult({"project": project}, HTTPStatus.CREATED)
        if path == "/api/codebase/projects/blank":
            project = deps.codebase.create_blank_project(
                name=str(payload.get("name", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner,
            )
            return JsonRouteResult({"project": project}, HTTPStatus.CREATED)
        if path == "/api/codebase/goals":
            criteria, constraints, milestones, criterion_milestones, role_models = (
                _goal_shape(payload)
            )
            goal = deps.codebase.create_goal(
                codebase_project_id=str(payload.get("codebase_project_id", "")).strip(),
                goal=str(payload.get("goal", "")),
                owner=owner,
                provider=str(payload.get("provider", "auto")),
                model=str(payload.get("model", "")),
                role_models=role_models,
                allow_external=deps.parse_bool(
                    payload.get("allow_external"), default=False
                ),
                acceptance_criteria=criteria,
                milestones=milestones,
                criterion_milestones=criterion_milestones,
                constraints=constraints,
            )
            return JsonRouteResult({"goal": goal}, HTTPStatus.CREATED)
        if path.startswith("/api/codebase/goals/") and path.endswith("/update"):
            goal_id = (
                decoded_path_identifier(path, "/api/codebase/goals/", "/update") or ""
            ).strip("/")
            if not goal_id:
                raise ValueError("goal id is required")
            criteria, constraints, milestones, criterion_milestones, role_models = (
                _goal_shape(payload)
            )
            goal = deps.codebase.update_goal(
                goal_id,
                owner=owner,
                goal=str(payload["goal"]) if "goal" in payload else None,
                provider=str(payload["provider"]) if "provider" in payload else None,
                model=str(payload["model"]) if "model" in payload else None,
                role_models=role_models,
                allow_external=deps.parse_bool(payload["allow_external"], default=False)
                if "allow_external" in payload
                else None,
                acceptance_criteria=criteria,
                milestones=milestones,
                criterion_milestones=criterion_milestones,
                constraints=constraints,
                expected_revision=deps.parse_int(
                    payload["expected_revision"], default=-1
                )
                if "expected_revision" in payload
                else None,
            )
            return JsonRouteResult({"goal": goal})
        if path == "/api/codebase/runs":
            criteria, constraints, milestones, criterion_milestones, role_models = (
                _goal_shape(payload)
            )
            run = deps.codebase.create_run(
                codebase_project_id=str(payload.get("codebase_project_id", "")).strip(),
                prompt=str(payload.get("prompt", "")).strip(),
                owner=owner,
                provider=str(payload["provider"]).strip()
                if "provider" in payload
                else None,
                model=str(payload["model"]).strip() if "model" in payload else None,
                role_models=role_models,
                allow_external=deps.parse_bool(payload["allow_external"], default=False)
                if "allow_external" in payload
                else None,
                max_iterations=deps.parse_int(
                    str(payload.get("max_iterations", "0")), default=0
                ),
                completion=payload.get("completion")
                if isinstance(payload.get("completion"), dict)
                else {},
                goal_id=str(payload.get("goal_id", "")).strip(),
                acceptance_criteria=criteria,
                milestones=milestones,
                criterion_milestones=criterion_milestones,
                constraints=constraints,
            )
            return JsonRouteResult({"run": run}, HTTPStatus.ACCEPTED)
        if path.startswith("/api/codebase/projects/") and path.endswith("/scan"):
            project_id = (
                decoded_path_identifier(path, "/api/codebase/projects/", "/scan") or ""
            ).strip("/")
            return JsonRouteResult(
                {
                    "project_map": deps.codebase.refresh_project_map(
                        project_id, owner=owner
                    )
                }
            )
        if path.startswith("/api/codebase/projects/") and path.endswith(
            "/rebuild-workspace"
        ):
            project_id = (
                decoded_path_identifier(
                    path, "/api/codebase/projects/", "/rebuild-workspace"
                )
                or ""
            ).strip("/")
            return JsonRouteResult(
                {"project": deps.codebase.rebuild_workspace(project_id, owner=owner)}
            )
        if path.startswith("/api/codebase/projects/") and path.endswith(
            "/refresh-file"
        ):
            project_id = (
                decoded_path_identifier(
                    path, "/api/codebase/projects/", "/refresh-file"
                )
                or ""
            ).strip("/")
            return JsonRouteResult(
                {
                    "refresh": deps.codebase.refresh_file_from_source(
                        project_id, str(payload.get("path", "")).strip(), owner=owner
                    )
                }
            )
        if path.startswith("/api/codebase/projects/") and path.endswith("/ask"):
            project_id = (
                decoded_path_identifier(path, "/api/codebase/projects/", "/ask") or ""
            ).strip("/")
            paths = payload.get("paths")
            if not isinstance(paths, list):
                raise ValueError("paths must be a list")
            attachments = payload.get("attachments", [])
            if not isinstance(attachments, list):
                raise ValueError("attachments must be a list")
            return JsonRouteResult(
                deps.codebase.ask_project(
                    project_id,
                    str(payload.get("question", "")),
                    paths=paths,
                    attachments=attachments,
                    owner=owner,
                )
            )
        if path.startswith("/api/codebase/projects/") and path.endswith(
            "/propose-edit"
        ):
            project_id = (
                decoded_path_identifier(
                    path, "/api/codebase/projects/", "/propose-edit"
                )
                or ""
            ).strip("/")
            return JsonRouteResult(
                deps.codebase.propose_file_edit(
                    project_id,
                    str(payload.get("path", "")).strip(),
                    str(payload.get("instruction", "")),
                    owner=owner,
                    expected_sha256=str(payload.get("expected_sha256", "")).strip(),
                )
            )
        if path.startswith("/api/codebase/projects/") and path.endswith("/file"):
            project_id = (
                decoded_path_identifier(path, "/api/codebase/projects/", "/file") or ""
            ).strip("/")
            return JsonRouteResult(
                {
                    "change": deps.codebase.write_file(
                        project_id,
                        str(payload.get("path", "")).strip(),
                        str(payload.get("content", "")),
                        owner=owner,
                        expected_sha256=str(payload.get("expected_sha256", "")).strip(),
                    )
                }
            )
        if path.startswith("/api/codebase/projects/") and path.endswith("/paths"):
            project_id = (
                decoded_path_identifier(path, "/api/codebase/projects/", "/paths") or ""
            ).strip("/")
            return JsonRouteResult(
                {
                    "change": deps.codebase.mutate_path(
                        project_id,
                        action=str(payload.get("action", "")).strip(),
                        path=str(payload.get("path", "")).strip(),
                        destination=str(payload.get("destination", "")).strip(),
                        owner=owner,
                    )
                }
            )
        if path.startswith("/api/codebase/projects/") and path.endswith(
            "/preview/stop"
        ):
            project_id = (
                decoded_path_identifier(
                    path, "/api/codebase/projects/", "/preview/stop"
                )
                or ""
            ).strip("/")
            return JsonRouteResult(
                {
                    "preview": deps.codebase.stop_preview(
                        project_id,
                        owner=owner,
                        reason=str(payload.get("reason", "user")).strip() or "user",
                    )
                }
            )
        if path.startswith("/api/codebase/projects/") and path.endswith("/preview"):
            project_id = (
                decoded_path_identifier(path, "/api/codebase/projects/", "/preview")
                or ""
            ).strip("/")
            return JsonRouteResult(
                {
                    "preview": deps.codebase.start_preview(
                        project_id,
                        payload.get("command"),
                        owner=owner,
                        approved=deps.parse_bool(
                            payload.get("approved"), default=False
                        ),
                        accept_untrusted_files=deps.parse_bool(
                            payload.get("accept_untrusted_files"), default=False
                        ),
                    )
                },
                HTTPStatus.CREATED,
            )
        if path.startswith("/api/codebase/projects/") and path.endswith("/tools"):
            project_id = (
                decoded_path_identifier(path, "/api/codebase/projects/", "/tools") or ""
            ).strip("/")
            return JsonRouteResult(
                deps.codebase.invoke_project_tool(
                    project_id,
                    str(payload.get("tool", "")).strip(),
                    payload.get("arguments")
                    if isinstance(payload.get("arguments"), dict)
                    else {},
                    owner=owner,
                    approved=deps.parse_bool(payload.get("approved"), default=False),
                )
            )
        if path.startswith("/api/codebase/approvals/") and path.endswith("/resolve"):
            approval_id = (
                decoded_path_identifier(path, "/api/codebase/approvals/", "/resolve")
                or ""
            ).strip("/")
            return JsonRouteResult(
                {
                    "approval": deps.codebase.resolve_approval(
                        approval_id,
                        approved=deps.parse_bool(
                            payload.get("approved"), default=False
                        ),
                        owner=owner,
                    )
                }
            )
        if path.startswith("/api/codebase/runs/"):
            remainder = (
                decoded_path_identifier(path, "/api/codebase/runs/") or ""
            ).strip("/")
            if remainder.endswith("/cancel"):
                return JsonRouteResult(
                    {
                        "run": deps.codebase.cancel_run(
                            remainder.removesuffix("/cancel"), owner=owner
                        )
                    }
                )
            if remainder.endswith("/resume"):
                return JsonRouteResult(
                    {
                        "run": deps.codebase.resume_run(
                            remainder.removesuffix("/resume"), owner=owner
                        )
                    },
                    HTTPStatus.ACCEPTED,
                )
            if remainder.endswith("/tools"):
                return JsonRouteResult(
                    {
                        "result": deps.codebase.invoke_tool(
                            remainder.removesuffix("/tools"),
                            str(payload.get("tool", "")).strip(),
                            payload.get("arguments")
                            if isinstance(payload.get("arguments"), dict)
                            else {},
                            owner=owner,
                            approved=deps.parse_bool(
                                payload.get("approved"), default=False
                            ),
                        )
                    }
                )
            marker = "/snapshots/"
            if marker in remainder and remainder.endswith("/restore"):
                run_id, snapshot_part = remainder.split(marker, 1)
                snapshot_id = snapshot_part.removesuffix("/restore").strip("/")
                return JsonRouteResult(
                    deps.codebase.restore_run_snapshot(run_id, snapshot_id, owner=owner)
                )
    except KeyError as exc:
        return not_found(key_error_text(exc))
    except (ProviderConfigurationError, ProviderUnavailableError) as exc:
        return error_result(HTTPStatus.SERVICE_UNAVAILABLE, exc)
    except UntrustedFilesError as exc:
        # The code tells a client to ask the owner and send accept_untrusted_files.
        return conflict(exc, code="untrusted_files")
    except (ValueError, PermissionError, OSError) as exc:
        return bad_request(exc, fallback="The codebase request could not be completed.")
    except Exception as exc:
        return error_result(
            HTTPStatus.INTERNAL_SERVER_ERROR, exc, fallback="CodeQ request failed."
        )
    return None
