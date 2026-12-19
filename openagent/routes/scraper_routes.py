"""Local web scraper HTTP routes."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs, unquote

from . import JsonRouteResult, finite_float
from .request_parsing import bad_request
from ._account_space import body_in_space, query_in_space
from ._contracts import route_contract


ROUTE_GROUP = "scraper"
ROUTES = (
    ("GET", "/api/scraper/status"),
    ("GET", "/api/scraper/jobs"),
    ("POST", "/api/scraper/jobs/{job_id}/cancel"),
    ("GET", "/api/scraper/history"),
    ("POST", "/api/scraper/scrape"),
    ("POST", "/api/scraper/schedule"),
    ("POST", "/api/scraper/run-due"),
)


def contract() -> dict[str, object]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class ScraperRouteDependencies:
    scraper: Any
    first: Callable[[dict[str, list[str]], str], str | None]
    parse_bool: Callable[..., bool]
    read_json: Callable[[], dict[str, Any]]
    # The account whose jobs these are, where several accounts can exist.
    scope_owner: Callable[[], str] = lambda: ""


def _handle_get(
    path: str, query: str, deps: ScraperRouteDependencies
) -> JsonRouteResult | None:
    if path not in {"/api/scraper/status", "/api/scraper/jobs", "/api/scraper/history"}:
        return None
    params = parse_qs(query)
    project = deps.first(params, "project") or "default"
    if path == "/api/scraper/status":
        return JsonRouteResult(deps.scraper.status(project=project))
    if path == "/api/scraper/history":
        try:
            limit = int(deps.first(params, "limit") or 100)
        except (TypeError, ValueError):
            limit = 100
        return JsonRouteResult(
            {
                "results": deps.scraper.get_scrape_history(
                    deps.first(params, "url") or "",
                    project=project,
                    limit=limit,
                )
            }
        )
    return JsonRouteResult({"jobs": deps.scraper.list_scheduled(project=project)})


def _owns_post(path: str) -> bool:
    is_cancel_route = path.startswith("/api/scraper/jobs/") and path.endswith("/cancel")
    return is_cancel_route or path in {
        "/api/scraper/scrape",
        "/api/scraper/schedule",
        "/api/scraper/run-due",
    }


def _handle_post(path: str, deps: ScraperRouteDependencies) -> JsonRouteResult | None:
    cancel_prefix = "/api/scraper/jobs/"
    is_cancel_route = path.startswith(cancel_prefix) and path.endswith("/cancel")
    payload = deps.read_json()
    if is_cancel_route:
        job_id = unquote(path[len(cancel_prefix) : -len("/cancel")].strip("/"))
        if not job_id or "/" in job_id:
            return JsonRouteResult(
                {"error": "Scheduled job not found."}, HTTPStatus.NOT_FOUND
            )
        project = str(payload.get("project", "default")).strip() or "default"
        job = deps.scraper.cancel_scheduled(job_id, project=project)
        if job is None:
            return JsonRouteResult(
                {"error": "Scheduled job not found."}, HTTPStatus.NOT_FOUND
            )
        return JsonRouteResult(
            {"job": job, "cancelled": job.get("status") == "cancelled"}
        )
    if path == "/api/scraper/run-due":
        project = str(payload.get("project", "default")).strip() or "default"
        return JsonRouteResult(deps.scraper.run_due_jobs(project=project))

    url = str(payload.get("url", "")).strip()
    if not url:
        return JsonRouteResult({"error": "url is required"}, HTTPStatus.BAD_REQUEST)
    project = str(payload.get("project", "default")).strip() or "default"
    if path == "/api/scraper/scrape":
        try:
            result = deps.scraper.scrape_url(
                url,
                project=project,
                respect_robots=deps.parse_bool(
                    payload.get("respect_robots"), default=True
                ),
                ingest_to_knowledge=deps.parse_bool(
                    payload.get("ingest"), default=True
                ),
                allow_external=deps.parse_bool(
                    payload.get("allow_external"), default=False
                ),
            )
        except (ValueError, PermissionError) as exc:
            return bad_request(exc)
        return JsonRouteResult(result)

    # Clients may send the number as a numeric string; booleans, null, lists and non-finite values are refused.
    try:
        interval_hours = finite_float(
            payload.get("interval_hours", 24.0),
            "interval_hours",
            message="interval_hours must be a number.",
        )
    except ValueError as exc:
        return bad_request(exc)
    try:
        job = deps.scraper.schedule_scrape(
            url,
            project=project,
            interval_hours=interval_hours,
            label=str(payload.get("label", "")),
            allow_external=deps.parse_bool(
                payload.get("allow_external"), default=False
            ),
        )
    except (ValueError, PermissionError) as exc:
        return bad_request(exc)
    return JsonRouteResult({"job": job}, HTTPStatus.CREATED)


# Each account keeps its own extraction jobs where several accounts can exist; see ``_account_space``.
handle_get = query_in_space(_handle_get)
handle_post = body_in_space(_handle_post, _owns_post)
