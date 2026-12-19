"""Authentication, session, two-factor, and API-token HTTP handlers."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs, unquote

from ..domain.security.auth import AuthError
from ..config import deployment_mode, is_loopback_host
from . import JsonRouteResult
from .request_parsing import bad_request, error_result, not_found
from ._contracts import route_contract


ROUTE_GROUP = "auth"
ROUTES = (
    ("POST", "/api/auth/register"),
    ("POST", "/api/auth/login"),
    ("POST", "/api/auth/refresh"),
    ("POST", "/api/auth/logout"),
    ("GET", "/api/auth/me"),
    ("GET", "/api/auth/sessions"),
    ("POST", "/api/auth/sessions/revoke"),
    ("POST", "/api/auth/2fa/setup"),
    ("POST", "/api/auth/2fa/verify"),
    ("POST", "/api/auth/2fa/disable"),
    ("GET", "/api/auth/scopes"),
    ("GET", "/api/auth/users"),
    ("GET", "/api/auth/roles"),
    ("GET", "/api/auth/policy"),
    ("GET", "/api/auth/audit"),
    ("GET", "/api/auth/api-tokens"),
    ("POST", "/api/auth/api-tokens"),
    ("DELETE", "/api/auth/api-tokens/{token_id}"),
)


def contract() -> dict[str, object]:
    return route_contract(ROUTE_GROUP, ROUTES, handling="concrete")


@dataclass(frozen=True)
class AuthRouteDependencies:
    auth: Any
    read_json: Callable[[], dict[str, object]]
    bearer_token: Callable[[], str]
    bootstrap_token: Callable[[], str]
    request_ip: Callable[[], str]
    user_agent: Callable[[], str]
    request_origin: Callable[[], str] | None = None


def _required_user(
    deps: AuthRouteDependencies,
) -> tuple[dict[str, Any] | None, JsonRouteResult | None]:
    user = deps.auth.resolve_bearer(deps.bearer_token())
    if user is None:
        return None, JsonRouteResult(
            {"error": "authentication required"}, HTTPStatus.UNAUTHORIZED
        )
    return user, None


def handle_get(
    path: str, query: str, deps: AuthRouteDependencies
) -> JsonRouteResult | None:
    if path == "/api/auth/scopes":
        return JsonRouteResult({"scopes": deps.auth.list_scopes()})
    if path == "/api/auth/policy":
        return JsonRouteResult(deps.auth.policy())
    if path == "/api/auth/roles":
        return JsonRouteResult({"roles": deps.auth.roles()})
    if path not in {
        "/api/auth/users",
        "/api/auth/audit",
        "/api/auth/me",
        "/api/auth/sessions",
        "/api/auth/api-tokens",
    }:
        return None

    user, error = _required_user(deps)
    if error is not None:
        return error
    assert user is not None
    if path in {"/api/auth/users", "/api/auth/audit"} and user.get("role") != "owner":
        return JsonRouteResult({"error": "owner role required"}, HTTPStatus.FORBIDDEN)
    if path == "/api/auth/users":
        return JsonRouteResult({"users": deps.auth.list_users()})
    if path == "/api/auth/audit":
        params = parse_qs(query)
        values = params.get("limit") or []
        try:
            limit = int(values[0]) if values else 50
        except (TypeError, ValueError):
            limit = 50
        return JsonRouteResult(deps.auth.auth_audit_summary(limit=limit))
    if path == "/api/auth/me":
        return JsonRouteResult({"user": user})
    if path == "/api/auth/sessions":
        return JsonRouteResult({"sessions": deps.auth.list_sessions(user["user_id"])})
    return JsonRouteResult({"tokens": deps.auth.list_api_tokens(user["user_id"])})


def handle_post(path: str, deps: AuthRouteDependencies) -> JsonRouteResult | None:
    if path not in {route_path for method, route_path in ROUTES if method == "POST"}:
        return None
    payload = deps.read_json()

    if path == "/api/auth/register":
        personal_remote = deployment_mode() == "personal_remote"
        if personal_remote:
            # Owner bootstrap is an operator action performed directly from
            # the local machine with a one-time secret. Do not accept a token
            # in JSON or allow an Origin-bearing browser request to bootstrap.
            if not is_loopback_host(
                deps.request_ip()
            ) or deps.request_ip().strip().lower() in {"", "unknown"}:
                return JsonRouteResult(
                    {
                        "error": "owner bootstrap is available only from the local machine"
                    },
                    HTTPStatus.FORBIDDEN,
                )
            if deps.request_origin is not None and deps.request_origin().strip():
                return JsonRouteResult(
                    {"error": "owner bootstrap must be performed by a local operator"},
                    HTTPStatus.FORBIDDEN,
                )
            if not deps.bootstrap_token():
                return JsonRouteResult(
                    {
                        "error": "X-OpenAgent-Bootstrap-Token is required for local owner setup"
                    },
                    HTTPStatus.FORBIDDEN,
                )
        registering_user = deps.auth.resolve_bearer(deps.bearer_token())
        try:
            user = deps.auth.register(
                str(payload.get("username", "")),
                str(payload.get("email", "")),
                str(payload.get("password", "")),
                display_name=str(payload.get("display_name", "")),
                bootstrap_token=(
                    deps.bootstrap_token()
                    if personal_remote
                    else deps.bootstrap_token()
                    or str(payload.get("bootstrap_token", ""))
                ),
                # An API token resolves with its owner's role whatever its
                # scopes are, so only an interactive session may add accounts.
                authorized=bool(
                    registering_user
                    and registering_user.get("role") == "owner"
                    and not registering_user.get("token_id")
                ),
            )
        except AuthError as exc:
            return JsonRouteResult(
                {"error": str(exc)},
                HTTPStatus.FORBIDDEN if personal_remote else HTTPStatus.BAD_REQUEST,
            )
        except ValueError as exc:
            return bad_request(exc)
        return JsonRouteResult({"user": user}, HTTPStatus.CREATED)

    if path == "/api/auth/login":
        try:
            result = deps.auth.login(
                str(payload.get("username_or_email", "")),
                str(payload.get("password", "")),
                otp_code=str(payload.get("otp_code", "")),
                ip=deps.request_ip(),
                user_agent=deps.user_agent(),
            )
        except AuthError as exc:
            return error_result(HTTPStatus.UNAUTHORIZED, exc)
        return JsonRouteResult(result)

    if path == "/api/auth/refresh":
        try:
            return JsonRouteResult(
                deps.auth.refresh_session(str(payload.get("refresh_token", "")))
            )
        except AuthError as exc:
            return error_result(HTTPStatus.UNAUTHORIZED, exc)

    if path == "/api/auth/logout":
        return JsonRouteResult(deps.auth.logout(deps.bearer_token()))

    user, error = _required_user(deps)
    if error is not None:
        return error
    assert user is not None
    user_id = user["user_id"]

    if path in {
        "/api/auth/sessions/revoke",
        "/api/auth/2fa/setup",
        "/api/auth/2fa/verify",
        "/api/auth/2fa/disable",
    }:
        if user.get("token_id"):
            # Changing the sign-in factors or ending sessions is an interactive
            # account action; a stolen or narrowly scoped API token must not
            # enrol its own second factor (locking the owner out) or log the
            # owner out.
            return JsonRouteResult(
                {"error": "this action needs a signed-in session, not an API token"},
                HTTPStatus.FORBIDDEN,
            )
    if path == "/api/auth/sessions/revoke":
        try:
            return JsonRouteResult(
                deps.auth.revoke_session(user_id, str(payload.get("session_id", "")))
            )
        except KeyError as exc:
            return not_found(exc)
    if path == "/api/auth/2fa/setup":
        try:
            return JsonRouteResult(deps.auth.setup_two_factor(user_id))
        except AuthError as exc:
            return bad_request(exc)
    if path == "/api/auth/2fa/verify":
        try:
            return JsonRouteResult(
                deps.auth.verify_two_factor(user_id, str(payload.get("otp_code", "")))
            )
        except AuthError as exc:
            return bad_request(exc)
    if path == "/api/auth/2fa/disable":
        try:
            return JsonRouteResult(
                deps.auth.disable_two_factor(user_id, str(payload.get("otp_code", "")))
            )
        except AuthError as exc:
            return bad_request(exc)
    if path == "/api/auth/api-tokens":
        if "scopes" in payload and (
            not isinstance(payload["scopes"], list)
            or not payload["scopes"]
            or any(not isinstance(scope, str) for scope in payload["scopes"])
        ):
            return bad_request(
                ValueError("scopes must be a non-empty list of scope names")
            )
        if user.get("token_id"):
            # A restricted API token must not mint a wider one.
            wanted = payload.get("scopes")
            held = user.get("scopes", [])
            if (
                not isinstance(wanted, list)
                or not wanted
                or any(scope not in held for scope in wanted)
            ):
                return JsonRouteResult(
                    {
                        "error": "an API token can only create tokens limited to its own scopes"
                    },
                    HTTPStatus.FORBIDDEN,
                )
        try:
            token = deps.auth.create_api_token(
                user_id,
                str(payload.get("name", "")),
                scopes=payload.get("scopes"),
                expires_at=str(payload.get("expires_at", "")),
                not_after=str(user.get("expires_at", ""))
                if user.get("token_id")
                else "",
            )
        except ValueError as exc:
            return bad_request(exc)
        return JsonRouteResult(token, HTTPStatus.CREATED)
    return None


def handle_delete(path: str, deps: AuthRouteDependencies) -> JsonRouteResult | None:
    prefix = "/api/auth/api-tokens/"
    if not path.startswith(prefix):
        return None
    user, error = _required_user(deps)
    if error is not None:
        return error
    assert user is not None
    token_id = unquote(path.removeprefix(prefix)).strip()
    if user.get("token_id") and token_id != user["token_id"]:
        return JsonRouteResult(
            {"error": "an API token can only revoke itself"}, HTTPStatus.FORBIDDEN
        )
    try:
        return JsonRouteResult(deps.auth.revoke_api_token(user["user_id"], token_id))
    except KeyError as exc:
        return not_found(exc)
