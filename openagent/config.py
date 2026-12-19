"""Validated configuration for local and server OpenAgent processes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
import ipaddress
import json
import os
from pathlib import Path
import sqlite3
import sys

from openagent.infrastructure.util.network import is_loopback_host


class StartupConfigurationError(RuntimeError):
    """Raised when OpenAgent would start with an unsafe network boundary."""


def cli_entry(main: Callable[..., int]) -> Callable[..., int]:
    """Report what an operator can fix (settings, paths, database, input) without a traceback."""

    @wraps(main)
    def run(argv: list[str] | None = None) -> int:
        try:
            return main(argv)
        except KeyboardInterrupt:
            return 130
        except (StartupConfigurationError, OSError, sqlite3.Error, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    return run


def _env_bool(name: str, *, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise StartupConfigurationError(f"{name} must be a boolean value")


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value.strip())
    except ValueError:
        raise StartupConfigurationError(
            f"{name} must be an integer number of bytes"
        ) from None


def _env_networks(name: str) -> tuple[str, ...]:
    networks = []
    for entry in os.environ.get(name, "").split(","):
        if not entry.strip():
            continue
        try:
            network = ipaddress.ip_network(entry.strip())
        except ValueError:
            raise StartupConfigurationError(
                f"{name} entries must be IP addresses or CIDR networks"
            ) from None
        if network.prefixlen == 0:
            raise StartupConfigurationError(
                f"{name} must name specific proxies, not every address"
            )
        networks.append(str(network))
    return tuple(networks)


@dataclass(frozen=True)
class StartupSettings:
    """Security-sensitive settings resolved once before a server is bound."""

    host: str
    port: int
    deployment_mode: str
    auth_enforced: bool
    unsafe_network_override: bool
    json_body_limit_bytes: int
    upload_limit_bytes: int
    trusted_origins: tuple[str, ...]
    trusted_hosts: tuple[str, ...]
    https_terminated: bool
    trusted_request_hosts: tuple[str, ...] = ()
    trusted_proxies: tuple[str, ...] = ()

    @property
    def loopback_only(self) -> bool:
        return is_loopback_host(self.host)

    def validate(self) -> None:
        if not 0 <= self.port <= 65535:
            raise StartupConfigurationError("port must be between 0 and 65535")
        if self.json_body_limit_bytes < 1024:
            raise StartupConfigurationError(
                "OPENAGENT_JSON_BODY_LIMIT_BYTES must be at least 1024"
            )
        if self.upload_limit_bytes < self.json_body_limit_bytes:
            raise StartupConfigurationError(
                "OPENAGENT_UPLOAD_LIMIT_BYTES cannot be smaller than OPENAGENT_JSON_BODY_LIMIT_BYTES"
            )
        if self.deployment_mode == "personal_remote":
            if not self.auth_enforced:
                raise StartupConfigurationError(
                    "personal_remote requires OPENAGENT_AUTH_ENFORCED=1; refusing an unauthenticated fallback."
                )
            if self.unsafe_network_override:
                raise StartupConfigurationError(
                    "OPENAGENT_UNSAFE_ALLOW_UNAUTHENTICATED_NETWORK is not supported in personal_remote."
                )
            if not self.loopback_only:
                raise StartupConfigurationError(
                    "personal_remote binds only to loopback. Put a private HTTPS reverse proxy or VPN in front; "
                    "do not expose the Python listener directly."
                )
            if not self.https_terminated or not self.trusted_hosts:
                raise StartupConfigurationError(
                    "personal_remote requires OPENAGENT_PERSONAL_REMOTE_HTTPS_TERMINATED=1 and a non-empty "
                    "OPENAGENT_PERSONAL_REMOTE_HOSTS allowlist for the private HTTPS proxy."
                )
            return
        if self.loopback_only:
            return
        if self.deployment_mode in {"team", "enterprise"} and self.auth_enforced:
            return
        if self.unsafe_network_override:
            return
        raise StartupConfigurationError(
            "Refusing a non-loopback bind without team/enterprise mode and authentication. "
            "Set OPENAGENT_DEPLOYMENT_MODE=team and OPENAGENT_AUTH_ENFORCED=1. "
            "For an isolated development environment only, explicitly set "
            "OPENAGENT_UNSAFE_ALLOW_UNAUTHENTICATED_NETWORK=1."
        )


def startup_settings(host: str, port: int) -> StartupSettings:
    """Load and validate process settings for a requested network bind."""

    settings = StartupSettings(
        host=host.strip() or "127.0.0.1",
        port=int(port),
        deployment_mode=deployment_mode(),
        auth_enforced=auth_enforcement_enabled(),
        unsafe_network_override=_env_bool(
            "OPENAGENT_UNSAFE_ALLOW_UNAUTHENTICATED_NETWORK"
        ),
        json_body_limit_bytes=_env_int("OPENAGENT_JSON_BODY_LIMIT_BYTES", 1_048_576),
        upload_limit_bytes=_env_int("OPENAGENT_UPLOAD_LIMIT_BYTES", 52_428_800),
        trusted_origins=tuple(
            origin.strip()
            for origin in os.environ.get("OPENAGENT_TRUSTED_ORIGINS", "").split(",")
            if origin.strip()
        ),
        trusted_hosts=tuple(
            host.strip().lower().rstrip(".")
            for host in os.environ.get("OPENAGENT_PERSONAL_REMOTE_HOSTS", "").split(",")
            if host.strip()
        ),
        https_terminated=_env_bool("OPENAGENT_PERSONAL_REMOTE_HTTPS_TERMINATED"),
        trusted_request_hosts=tuple(
            host.strip().lower().rstrip(".")
            for host in os.environ.get("OPENAGENT_TRUSTED_HOSTS", "").split(",")
            if host.strip()
        ),
        trusted_proxies=_env_networks("OPENAGENT_TRUSTED_PROXIES"),
    )
    settings.validate()
    return settings


def default_home() -> Path:
    configured = os.environ.get("OPENAGENT_HOME")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".openagent"


def desktop_home() -> Path:
    """Return the shared desktop data directory used by source and installed launches."""

    configured = os.environ.get("OPENAGENT_HOME")
    if configured:
        return Path(configured).expanduser()
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return Path(local_app_data) / "OpenAgent" / "data"
    return default_home()


def read_install_manifest() -> dict:
    """The installer-recorded ``%LOCALAPPDATA%\\OpenAgent\\install-manifest.json``, or ``{}``.

    A missing, unreadable, binary or non-object manifest never raises: callers
    treat it as "no installation recorded".
    """

    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if not local_app_data:
        return {}
    manifest_path = Path(local_app_data) / "OpenAgent" / "install-manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (
        OSError,
        ValueError,
    ):  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        return {}
    return manifest if isinstance(manifest, dict) else {}


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def web_root() -> Path:
    modern_source = project_root() / "frontend"
    if (modern_source / "package.json").is_file():
        # Fail visibly with build instructions when source React assets are not
        # compiled. Never silently downgrade a production desktop to legacy web.
        return modern_source / "dist"

    # Installed releases keep the approved React build beside the private
    # virtual environment (normally %LOCALAPPDATA%\\OpenAgent\\ui). Prefer
    # the installer's recorded location over sys.prefix/web, which can contain
    # an older or partial package-data copy. This also repairs launches from
    # stale shortcuts that do not pass --ui-root.
    configured_ui = str(read_install_manifest().get("ui_root", "")).strip()
    if configured_ui:
        installed_ui = Path(configured_ui).expanduser()
        if (installed_ui / "index.html").is_file():
            return installed_ui

    candidates = [
        Path(__file__).resolve().parent / "web",
        Path(sys.prefix) / "web",
        project_root() / "web",
    ]
    for candidate in candidates:
        if (candidate / "index.html").is_file():
            return candidate
    return candidates[0]


def auth_enforcement_enabled() -> bool:
    """Whether bearer-token + scope checks are enforced on protected routes.

    Off by default so existing local-first deployments (and the existing
    test suite) keep working unmodified. Operators opt in via
    OPENAGENT_AUTH_ENFORCED once they have registered an account through
    POST /api/auth/register — see openagent/domain/security/auth.py for the scope policy
    that applies once this is turned on.
    """
    explicit = os.environ.get("OPENAGENT_AUTH_ENFORCED", "").strip()
    if deployment_mode() == "personal_remote":
        if explicit and not _env_bool("OPENAGENT_AUTH_ENFORCED"):
            raise StartupConfigurationError(
                "OPENAGENT_AUTH_ENFORCED=0 is incompatible with personal_remote."
            )
        return True
    if explicit:
        return _env_bool("OPENAGENT_AUTH_ENFORCED")
    return deployment_mode() in {"team", "enterprise"}


def deployment_mode() -> str:
    """Return the local deployment mode.

    single_user keeps the loopback desktop app frictionless. personal_remote
    is a one-owner profile that always enforces auth and requires an explicitly
    configured private HTTPS proxy. team/enterprise remain legacy profiles;
    they are not the supported personal remote deployment path.
    """

    mode = (
        os.environ.get("OPENAGENT_DEPLOYMENT_MODE", "single_user")
        .strip()
        .lower()
        .replace("-", "_")
    )
    if mode in {"single_user", "personal_remote", "team", "enterprise"}:
        return mode
    raise StartupConfigurationError(
        "OPENAGENT_DEPLOYMENT_MODE must be single_user, personal_remote, team, or enterprise."
    )
