"""Scope catalog and route-policy service."""

from __future__ import annotations

from ...domain.security.auth import (
    AuthManager,
    acceptable_scopes_for_path,
    personal_remote_public_route,
    required_scope_for_path,
)


class AuthScopeService:
    """Provides the route-scope contract used by auth gates and tests."""

    def __init__(self, auth: AuthManager) -> None:
        self.auth = auth

    def catalog(self) -> list[dict[str, str]]:
        return self.auth.list_scopes()

    def required_scope(self, path: str, method: str = "GET") -> str | None:
        return required_scope_for_path(path, method)

    def is_allowed(
        self, granted_scopes: list[str], path: str, method: str = "GET"
    ) -> bool:
        """Check scope access, denying unmapped private routes."""
        if personal_remote_public_route(path, method):
            return True
        return bool(
            set(granted_scopes).intersection(acceptable_scopes_for_path(path, method))
        )
