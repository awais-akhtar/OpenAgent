"""Backup, restore, and disaster recovery route contracts."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from ..infrastructure.persistence.backup_restore import BackupRestoreManager
from . import JsonRouteResult, parse_bool
from .request_parsing import bad_request
from ._contracts import route_contract


ROUTE_GROUP = "backup_restore"
ROUTES = (
    ("GET", "/api/backups"),
    ("POST", "/api/backups/create"),
    ("POST", "/api/backups/restore-dry-run"),
    ("POST", "/api/backups/restore"),
)


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class BackupRouteDependencies:
    backups: BackupRestoreManager
    read_json: Any


def _backup_archive_arg(payload: dict[str, Any], deps: BackupRouteDependencies) -> str:
    """An archive named over HTTP must sit inside the managed backups folder."""
    raw = str(payload.get("path", "")).strip()
    if not raw:
        return raw
    root = Path(deps.backups.backup_dir).resolve()
    path = Path(raw)
    resolved = (path if path.is_absolute() else root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Backup archive must be inside the backups folder.")
    return str(resolved)


def handle_get(path: str, deps: BackupRouteDependencies) -> JsonRouteResult | None:
    if path == "/api/backups":
        return JsonRouteResult({"backups": deps.backups.backups()})
    return None


def handle_post(path: str, deps: BackupRouteDependencies) -> JsonRouteResult | None:
    if path not in {
        "/api/backups/create",
        "/api/backups/restore-dry-run",
        "/api/backups/restore",
    }:
        return None
    payload = deps.read_json()
    try:
        if path == "/api/backups/create":
            backup = deps.backups.create_backup(
                project=str(payload.get("project", "default")).strip() or "default",
                include_media=parse_bool(payload.get("include_media"), default=True),
            )
            return JsonRouteResult({"backup": backup}, HTTPStatus.CREATED)
        if path == "/api/backups/restore-dry-run":
            result = deps.backups.restore_dry_run(_backup_archive_arg(payload, deps))
            return JsonRouteResult(result)
        result = deps.backups.restore(
            _backup_archive_arg(payload, deps),
            confirm=parse_bool(payload.get("confirm"), default=False),
        )
        return JsonRouteResult(result)
    except BadZipFile:
        return bad_request(ValueError("Backup archive is damaged or not a zip file."))
    except (FileNotFoundError, ValueError) as exc:
        return bad_request(exc)
