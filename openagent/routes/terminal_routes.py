"""Safe terminal route contracts."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

from ..codebase.sandbox import UntrustedFilesError
from ..application.safe_terminal import SafeTerminal, ShellSessionError
from . import JsonRouteResult, decoded_path_identifier
from .request_parsing import bad_request, conflict, forbidden, not_found
from ._contracts import route_contract


ROUTE_GROUP = "safe_terminal"
ROUTES = (
    ("GET", "/api/terminal/runs"),
    ("GET", "/api/terminal/runs/{id}"),
    ("POST", "/api/terminal/runs"),
    ("POST", "/api/terminal/stream"),
    ("DELETE", "/api/terminal/runs/{id}"),
    ("POST", "/api/terminal/sessions"),
    ("GET", "/api/terminal/sessions/{id}"),
    ("POST", "/api/terminal/sessions/{id}/input"),
    ("POST", "/api/terminal/sessions/{id}/resize"),
    ("DELETE", "/api/terminal/sessions/{id}"),
)


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


def _shell_session_owner(
    deps: TerminalRouteDependencies, params: dict[str, list[str]]
) -> str:
    """Use the local single-user owner when auth enforcement is disabled.

    Shell sessions are always owner-scoped, unlike legacy terminal run history
    where an empty owner deliberately means the local unscoped view. In an
    enforced-auth deployment ``query_owner`` resolves the authenticated owner;
    the fallback is only for the local ownerless installation.
    """
    return deps.query_owner(params) or "local"


@dataclass(frozen=True)
class TerminalRouteDependencies:
    terminal: SafeTerminal
    first: Any
    parse_bool: Any
    parse_int: Any
    query_owner: Any
    payload_owner: Any
    read_json: Any
    codeq_project_workspace: Any
    # (project, owner, accept_untrusted_files=...) refusing a workspace a preview may have changed.
    codeq_accept_workspace: Any = None
    codeq_project_shell: Any = None


def handle_get(
    path: str, query: str, deps: TerminalRouteDependencies
) -> JsonRouteResult | None:
    if not path.startswith("/api/terminal"):
        return None
    params = parse_qs(query)
    try:
        if path == "/api/terminal/runs":
            return JsonRouteResult(
                {
                    "runs": deps.terminal.runs(
                        project=deps.first(params, "project") or "default",
                        owner=deps.query_owner(params),
                        limit=deps.parse_int(deps.first(params, "limit"), default=50),
                    )
                }
            )
        if path.startswith("/api/terminal/runs/"):
            run_id = (decoded_path_identifier(path, "/api/terminal/runs/") or "").strip(
                "/"
            )
            return JsonRouteResult(
                {"run": deps.terminal.get_run(run_id, owner=deps.query_owner(params))}
            )
        if path.startswith("/api/terminal/sessions/"):
            session_id = (
                decoded_path_identifier(path, "/api/terminal/sessions/") or ""
            ).strip("/")
            offset = deps.parse_int(deps.first(params, "offset"), default=0)
            owner = _shell_session_owner(deps, params)
            return JsonRouteResult(
                {
                    "session": deps.terminal.shell_sessions.describe(owner, session_id),
                    "output": deps.terminal.shell_sessions.read(
                        owner, session_id, offset
                    ),
                }
            )
    except KeyError as exc:
        return not_found(exc)
    return None


def _handle_session_post(
    path: str, deps: TerminalRouteDependencies
) -> JsonRouteResult | None:
    payload = deps.read_json()
    owner = deps.payload_owner(payload)
    try:
        if path == "/api/terminal/sessions":
            project_id = str(payload.get("codebase_project_id", "")).strip()
            if not project_id:
                return JsonRouteResult(
                    {"error": "codebase_project_id is required"}, HTTPStatus.BAD_REQUEST
                )
            owner = deps.payload_owner(payload)
            project_root = deps.codeq_project_workspace(project_id, owner)
            shell_factory = (
                deps.codeq_project_shell(project_id, owner)
                if deps.codeq_project_shell
                else None
            )
            if shell_factory is None:
                raise PermissionError(
                    "This CodeQ workspace has no restricted interactive terminal launcher."
                )
            approved = deps.parse_bool(payload.get("approved"), default=False)
            # A shell reads and runs files a preview may have changed. Without approval
            # the session is refused below, and nothing is accepted.
            if approved and deps.codeq_accept_workspace:
                deps.codeq_accept_workspace(
                    project_id,
                    owner=owner,
                    accept_untrusted_files=deps.parse_bool(
                        payload.get("accept_untrusted_files"), default=False
                    ),
                )
            session = deps.terminal.shell_sessions.create(
                owner=owner,
                project_root=project_root,
                cwd=str(payload.get("cwd", "")),
                approved=approved,
                cols=deps.parse_int(str(payload.get("cols", "120")), default=120),
                rows=deps.parse_int(str(payload.get("rows", "30")), default=30),
                process_factory=shell_factory,
            )
            return JsonRouteResult({"session": session}, HTTPStatus.CREATED)
        session_id, _, action = (
            (decoded_path_identifier(path, "/api/terminal/sessions/") or "")
            .strip("/")
            .partition("/")
        )
        if action == "input":
            deps.terminal.shell_sessions.write(
                owner, session_id, str(payload.get("text", ""))
            )
            return JsonRouteResult({"accepted": True}, HTTPStatus.ACCEPTED)
        if action == "resize":
            session = deps.terminal.shell_sessions.resize(
                owner,
                session_id,
                deps.parse_int(str(payload.get("cols", "")), default=120),
                deps.parse_int(str(payload.get("rows", "")), default=30),
            )
            return JsonRouteResult({"session": session}, HTTPStatus.OK)
    except UntrustedFilesError as exc:
        return conflict(exc, code="untrusted_files")
    except PermissionError as exc:
        return forbidden(exc)
    except KeyError as exc:
        # Creating a session looks up the CodeQ project; only the other posts name a session.
        if path == "/api/terminal/sessions":
            return not_found(exc.args[0] if exc.args else exc)
        return not_found("shell session not found")
    except (ValueError, ShellSessionError) as exc:
        return bad_request(exc)
    return None


def handle_post(path: str, deps: TerminalRouteDependencies) -> JsonRouteResult | None:
    if path.startswith("/api/terminal/sessions"):
        return _handle_session_post(path, deps)
    if path not in {"/api/terminal/stream", "/api/terminal/runs"}:
        return None
    payload = deps.read_json()
    command = payload.get("command")
    if isinstance(command, str):
        command = command.split()
    if not isinstance(command, list):
        return JsonRouteResult(
            {"error": "command must be a list of command arguments"},
            HTTPStatus.BAD_REQUEST,
        )
    try:
        operation = (
            deps.terminal.start if path == "/api/terminal/runs" else deps.terminal.run
        )
        run = operation(
            command=[str(part) for part in command],
            cwd=str(payload.get("cwd", "")),
            project=str(payload.get("project", "default")).strip() or "default",
            owner=deps.payload_owner(payload),
            timeout_seconds=max(
                1,
                min(
                    300,
                    deps.parse_int(
                        str(payload.get("timeout_seconds", "30")), default=30
                    ),
                ),
            ),
            approved=deps.parse_bool(payload.get("approved"), default=False),
        )
        return JsonRouteResult(
            {"run": run},
            HTTPStatus.ACCEPTED if path == "/api/terminal/runs" else HTTPStatus.CREATED,
        )
    except ValueError as exc:
        return bad_request(exc)


def handle_delete(
    path: str, query: str, deps: TerminalRouteDependencies
) -> JsonRouteResult | None:
    if path.startswith("/api/terminal/sessions/"):
        session_id = (
            decoded_path_identifier(path, "/api/terminal/sessions/") or ""
        ).strip("/")
        try:
            return JsonRouteResult(
                deps.terminal.shell_sessions.close(
                    _shell_session_owner(deps, parse_qs(query)), session_id
                )
            )
        except KeyError:
            return not_found("shell session not found")
    if not path.startswith("/api/terminal/runs/"):
        return None
    run_id = (decoded_path_identifier(path, "/api/terminal/runs/") or "").strip("/")
    if not run_id:
        return JsonRouteResult({"error": "run ID is required"}, HTTPStatus.BAD_REQUEST)
    try:
        return JsonRouteResult(
            deps.terminal.cancel(run_id, owner=deps.query_owner(parse_qs(query)))
        )
    except KeyError:
        return not_found("terminal run not found")
