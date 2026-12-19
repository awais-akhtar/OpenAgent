"""Skill editor, validation, packaging, and supply-chain routes."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs, unquote

from ..domain.developer.skill_ecosystem import SkillEcosystem
from . import JsonRouteResult, parse_bool
from .request_parsing import bad_request, not_found
from ._account_space import body_in_space, query_in_space
from ._contracts import route_contract

ROUTE_GROUP = "skills"
ROUTES = (
    ("GET", "/api/skills"),
    ("GET", "/api/skills/{id}"),
    ("GET", "/api/skills/{id}/permissions"),
    ("GET", "/api/skills/{id}/dependency-scan"),
    ("GET", "/api/skills/marketplace"),
    ("GET", "/api/skills/installations"),
    ("POST", "/api/skills"),
    ("POST", "/api/skills/import-url"),
    ("POST", "/api/skills/{id}/test"),
    ("POST", "/api/skills/{id}/package"),
    ("POST", "/api/skills/{id}/export"),
    ("POST", "/api/skills/{id}/sandbox"),
    ("POST", "/api/skills/{id}/publish"),
    ("POST", "/api/skills/marketplace/{id}/install"),
    ("POST", "/api/skills/marketplace/{id}/remove"),
    ("POST", "/api/skills/installations/{id}/update"),
    ("POST", "/api/skills/installations/{id}/uninstall"),
)


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class SkillRouteDependencies:
    skills: SkillEcosystem
    read_json: Any
    # The signed-in account when accounts are enforced; empty in single-user mode.
    scope_owner: Callable[[], str] = lambda: ""


def _handle_get(
    path: str, query: str, deps: SkillRouteDependencies
) -> JsonRouteResult | None:
    if not path.startswith("/api/skills"):
        return None
    params = parse_qs(query)
    project = (params.get("project") or ["default"])[0] or "default"
    if path == "/api/skills":
        return JsonRouteResult({"skills": deps.skills.list(project=project)})
    if path == "/api/skills/marketplace":
        return JsonRouteResult({"listings": deps.skills.marketplace(project=project)})
    if path == "/api/skills/installations":
        return JsonRouteResult(
            {"installations": deps.skills.installations(project=project)}
        )
    suffix = unquote(path.removeprefix("/api/skills/")).strip("/")
    try:
        if suffix.endswith("/permissions"):
            return JsonRouteResult(
                deps.skills.permission_preview(
                    suffix.removesuffix("/permissions").strip("/"), project=project
                )
            )
        if suffix.endswith("/dependency-scan"):
            return JsonRouteResult(
                deps.skills.dependency_scan(
                    suffix.removesuffix("/dependency-scan").strip("/"), project=project
                )
            )
        return JsonRouteResult({"skill": deps.skills.get(suffix, project=project)})
    except KeyError:
        return not_found("Skill not found.")


def _owns_path(path: str) -> bool:
    return path.startswith("/api/skills")


def _handle_post(path: str, deps: SkillRouteDependencies) -> JsonRouteResult | None:
    payload = deps.read_json()
    project = str(payload.get("project", "default")) or "default"
    try:
        if path == "/api/skills":
            skill = deps.skills.save(
                name=str(payload.get("name", "")),
                markdown=str(payload.get("markdown", "")),
                project=project,
                version=str(payload.get("version", "0.1.0")),
                manifest=payload.get("manifest")
                if isinstance(payload.get("manifest"), dict)
                else {},
                skill_id=str(payload.get("skill_id", "")),
            )
            return JsonRouteResult({"skill": skill}, HTTPStatus.CREATED)
        if path == "/api/skills/import-url":
            skill = deps.skills.import_url(
                str(payload.get("url", "")),
                allow_network=parse_bool(payload.get("allow_network"), default=False),
                project=project,
            )
            return JsonRouteResult({"skill": skill}, HTTPStatus.CREATED)
        if path.startswith("/api/skills/marketplace/"):
            suffix = unquote(path.removeprefix("/api/skills/marketplace/")).strip("/")
            listing_id, action = suffix.rsplit("/", 1)
            if action == "install":
                return JsonRouteResult(
                    {
                        "installation": deps.skills.install(
                            listing_id,
                            signing_key=str(payload.get("signing_key", "")),
                            project=project,
                        )
                    },
                    HTTPStatus.CREATED,
                )
            if action == "remove":
                return JsonRouteResult(
                    {"listing": deps.skills.remove_listing(listing_id, project=project)}
                )
        if path.startswith("/api/skills/installations/"):
            suffix = unquote(path.removeprefix("/api/skills/installations/")).strip("/")
            installation_id, action = suffix.rsplit("/", 1)
            if action == "uninstall":
                return JsonRouteResult(
                    {
                        "installation": deps.skills.uninstall(
                            installation_id, project=project
                        )
                    }
                )
            if action == "update":
                return JsonRouteResult(
                    deps.skills.update_installation(
                        installation_id,
                        listing_id=str(payload.get("listing_id", "")),
                        signing_key=str(payload.get("signing_key", "")),
                        project=project,
                    )
                )
        suffix = unquote(path.removeprefix("/api/skills/")).strip("/")
        skill_id, action = suffix.rsplit("/", 1)
        if action == "test":
            return JsonRouteResult(deps.skills.test(skill_id, project=project))
        if action == "package":
            return JsonRouteResult(
                deps.skills.package(
                    skill_id,
                    signing_key=str(payload.get("signing_key", "")),
                    project=project,
                ),
                HTTPStatus.CREATED,
            )
        if action == "export":
            return JsonRouteResult(
                deps.skills.export_markdown(skill_id, project=project),
                HTTPStatus.CREATED,
            )
        if action == "sandbox":
            return JsonRouteResult(
                deps.skills.run_sandbox(
                    skill_id,
                    project=project,
                    input_data=payload.get("input")
                    if isinstance(payload.get("input"), dict)
                    else {},
                    approved_permissions=[
                        str(item) for item in payload.get("approved_permissions", [])
                    ]
                    if isinstance(payload.get("approved_permissions"), list)
                    else [],
                ),
                HTTPStatus.CREATED,
            )
        if action == "publish":
            return JsonRouteResult(
                {
                    "listing": deps.skills.publish(
                        skill_id,
                        signing_key=str(payload.get("signing_key", "")),
                        project=project,
                        visibility=str(payload.get("visibility", "local")),
                    )
                },
                HTTPStatus.CREATED,
            )
    except KeyError:
        return not_found("Skill not found.")
    except ValueError as exc:
        return bad_request(exc)
    return None


# Each account keeps its own skills; see ``_account_space``.
handle_get = query_in_space(_handle_get)
handle_post = body_in_space(_handle_post, _owns_path)
