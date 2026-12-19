"""Per-account storage spaces for services keyed only by project.

Some services (the personal twin, fine-tuning) key every table by project.
With accounts enforced, each account gets its own space inside a project: the
project followed by a separator and the account id. The account id is always
the suffix and comes from the session, so no project name a caller sends can
reach another account's space. Responses report the public project name.
"""

from __future__ import annotations

from .request_parsing import RequestBody
from dataclasses import replace
from typing import Any, Callable
from urllib.parse import parse_qs, urlencode

from ..infrastructure.persistence.owner_space import (
    ACCOUNT_SPACE_SEPARATOR,
    account_project,
)
from . import JsonRouteResult

SPACE_SEPARATOR = ACCOUNT_SPACE_SEPARATOR


_PROJECT_FIELDS = frozenset({"project", "project_id", "workspace_id"})


def names_account_space(value: Any) -> bool:
    """Whether client input (query parameters or a JSON body) names a storage space as a project.

    The runtime refuses such a request before any route runs: only the server
    builds space names, from the signed-in account.
    """
    if isinstance(value, dict):
        return any(
            (key in _PROJECT_FIELDS and _holds_separator(item))
            or names_account_space(item)
            for key, item in value.items()
        )
    return isinstance(value, list) and any(names_account_space(item) for item in value)


def _holds_separator(value: Any) -> bool:
    # A query parameter arrives as a list of strings.
    return any(
        SPACE_SEPARATOR in str(item)
        for item in (value if isinstance(value, list) else [value])
    )


def account_space(project: str, owner: str) -> str:
    """Storage key for *project* as seen by *owner*; the project itself in single-user mode."""
    return account_project(project, owner)


def in_space(stored_project: str, owner: str) -> bool:
    """Whether a record stored under *stored_project* belongs to *owner*'s space.

    For routes that find a record by id without the caller naming a project.
    Single-user mode (no owner) keeps its existing behaviour.
    """
    return not owner or str(stored_project).endswith(f"{SPACE_SEPARATOR}{owner}")


def public_payload(value: Any, space: str, project: str) -> Any:
    """Report the public project name wherever the storage space would show."""
    if space == project:
        return value
    if isinstance(value, list):
        return [public_payload(item, space, project) for item in value]
    if isinstance(value, dict):
        return {
            key: project
            if key == "project" and item == space
            else public_payload(item, space, project)
            for key, item in value.items()
        }
    return value


def query_in_space(handle: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a ``(path, query, deps)`` handler so it reads the caller's space."""

    def wrapped(path: str, query: str, deps: Any) -> Any:
        params = parse_qs(query)
        project = (params.get("project", [""])[0] or "").strip() or "default"
        space = account_space(project, deps.scope_owner())
        if space != project:
            query = urlencode({**params, "project": [space]}, doseq=True)
        return _public_result(handle(path, query, deps), space, project)

    return wrapped


def owns_post_routes(routes: Any) -> Callable[[str], bool]:
    """Predicate for ``body_in_space``: true for every POST path listed in *routes*."""
    paths = frozenset(route for method, route in routes if method == "POST")
    return lambda path: path in paths


def body_in_space(
    handle: Callable[..., Any], owns_path: Callable[[str], bool]
) -> Callable[..., Any]:
    """Wrap a ``(path, deps)`` handler so its JSON body names the caller's space.

    The body is read only for paths the module owns; the runtime offers every
    request to each module in turn, and a body read here is gone for the others.
    """

    def wrapped(path: str, deps: Any) -> Any:
        if not owns_path(path):
            return None
        payload = deps.read_json()
        project = str(payload.get("project", "default")).strip() or "default"
        space = account_space(project, deps.scope_owner())
        scoped = RequestBody({**payload, "project": space})
        return _public_result(
            handle(path, replace(deps, read_json=lambda: scoped)), space, project
        )

    return wrapped


def _public_result(result: Any, space: str, project: str) -> Any:
    """A JSON result with the public project name; any other result (a stream) as it is."""
    if space == project or not isinstance(result, JsonRouteResult):
        return result
    return replace(result, payload=public_payload(result.payload, space, project))


def request_in_space(
    handle: Callable[..., Any], owns_path: Callable[[str], bool]
) -> Callable[..., Any]:
    """Wrap a ``(path, query, deps)`` handler that may name its project in the query or the body."""

    def wrapped(path: str, query: str, deps: Any) -> Any:
        if not owns_path(path):
            return None
        params = parse_qs(query)
        payload = deps.read_json()
        project = (
            str(
                payload.get("project") or (params.get("project", [""])[0]) or ""
            ).strip()
            or "default"
        )
        space = account_space(project, deps.scope_owner())
        if space != project:
            query = urlencode({**params, "project": [space]}, doseq=True)
            # Handlers may read either location. Both must resolve to the
            # same account-owned space even when the body omitted project.
            payload = RequestBody({**payload, "project": space})
        result = handle(path, query, replace(deps, read_json=lambda: payload))
        return _public_result(result, space, project)

    return wrapped


def public_project(space: str) -> str:
    """The project a storage space belongs to (the space itself in single-user mode)."""
    return space.split(SPACE_SEPARATOR, 1)[0]
