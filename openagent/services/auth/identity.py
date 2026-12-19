"""Identity service for local OpenAgent accounts."""

from __future__ import annotations

from typing import Any

from ...domain.security.auth import AuthManager


class AuthIdentityService:
    """Small service facade over account registration, login, and lookup."""

    def __init__(self, auth: AuthManager) -> None:
        self.auth = auth

    def register(
        self,
        *,
        username: str,
        email: str,
        password: str,
        display_name: str = "",
        bootstrap_token: str = "",
        authorized: bool = False,
    ) -> dict[str, Any]:
        return self.auth.register(
            username,
            email,
            password,
            display_name,
            bootstrap_token=bootstrap_token,
            authorized=authorized,
        )

    def login(
        self,
        *,
        identifier: str,
        password: str,
        totp_code: str = "",
        ip: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        return self.auth.login(
            identifier,
            password,
            otp_code=totp_code,
            ip=ip,
            user_agent=user_agent,
        )

    def me(self, access_token: str) -> dict[str, Any] | None:
        return self.auth.resolve_bearer(access_token)
