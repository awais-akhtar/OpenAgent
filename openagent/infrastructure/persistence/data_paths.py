"""Paths into the data folder, recorded relative to it.

Rows that point at files OpenAgent keeps in its data folder (stored media,
packaged apps, downloaded models, ...) record them relative to that folder and
every read resolves them against the store's current ``data_dir``. A copied,
moved or restored data folder then works on its own files instead of reaching
back into the folder it was copied from. A relative path that would leave the
data folder is refused. A path the user chose outside the data folder stays
absolute and is used as recorded.

This is the same rule ``openagent/codebase/service.py`` applies to CodeQ.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any, Iterable


class StoredPathOutsideDataDir(ValueError):
    """A data-relative stored path does not resolve inside the current data folder."""


def _root(data_dir: str | Path) -> Path:
    return Path(data_dir).expanduser().resolve()


def _relative_parts(text: str) -> tuple[str, ...] | None:
    parts = tuple(
        part for part in text.replace("\\", "/").split("/") if part not in ("", ".")
    )
    if not parts or any(part == ".." for part in parts):
        return None
    candidate = Path(*parts)
    if candidate.is_absolute() or candidate.drive or candidate.root:
        return None
    return parts


def storable_path(data_dir: str | Path, path: str | Path) -> str:
    """What a row records: data-relative inside the data folder, otherwise the absolute path."""
    text = str(path or "").strip()
    if not text or "://" in text:
        return text
    resolved = Path(text).expanduser().resolve()
    try:
        return resolved.relative_to(_root(data_dir)).as_posix()
    except ValueError:
        return str(resolved)


def resolve_stored_path(data_dir: str | Path, stored: Any) -> str:
    """The absolute path a stored value names in the current data folder.

    Empty stays empty. A relative value resolves under ``data_dir`` and is
    refused when it would leave it. An absolute value is a path the user chose
    (or one inside this data folder) and is returned as recorded.
    """
    text = str(stored or "").strip()
    if not text:
        return ""
    if Path(text).is_absolute() or "://" in text:
        # A user-chosen path, or a locator such as ollama://name.
        return text
    parts = _relative_parts(text)
    root = _root(data_dir)
    if parts is None:
        raise StoredPathOutsideDataDir(
            f"stored path {text!r} does not resolve inside the data folder"
        )
    resolved = (root / Path(*parts)).resolve()
    if resolved != root and root not in resolved.parents:
        raise StoredPathOutsideDataDir(
            f"stored path {text!r} does not resolve inside the data folder"
        )
    return str(resolved)


def resolve_stored_path_or_empty(data_dir: str | Path, stored: Any) -> str:
    """``resolve_stored_path``, or '' when the stored value is refused (outside the data folder)."""
    try:
        return resolve_stored_path(data_dir, stored)
    except StoredPathOutsideDataDir:
        return ""


def legacy_relative(
    data_dir: str | Path, stored: Any, managed_dirs: Iterable[str]
) -> str | None:
    """The data-relative form of an absolute stored path, or None to leave it as it is.

    Inside the current data folder: its relative form. Otherwise a path whose
    tail starts at one of the data folder's managed directories (for example
    ``.../media_assets/<file>`` written by the folder this one was copied from)
    names the same item here. Anything else is a user-chosen path.
    """
    text = str(stored or "").strip()
    if not text or not Path(text).is_absolute():
        return None
    path = Path(text)
    try:
        return path.resolve().relative_to(_root(data_dir)).as_posix()
    except ValueError:
        pass
    parts = path.parts
    names = set(managed_dirs)
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] in names:
            tail = parts[index:]
            if _relative_parts("/".join(tail)) is not None:
                return "/".join(tail)
    return None


def migrate_column(
    connection: Any,
    *,
    table: str,
    key: str,
    column: str,
    data_dir: str | Path,
    managed_dirs: Iterable[str],
) -> int:
    """Rewrite absolute managed paths in one column to data-relative ones. Idempotent."""
    managed = tuple(managed_dirs)
    try:
        rows = connection.execute(f"SELECT {key}, {column} FROM {table}").fetchall()
    except sqlite3.OperationalError as exc:
        # Older schemas may not have this optional table/column yet. Other
        # failures, especially a locked database, must reach the caller.
        if "no such table" in str(exc).lower() or "no such column" in str(exc).lower():
            return 0
        raise
    changed = 0
    for row in rows:
        relative = legacy_relative(data_dir, row[1], managed)
        if relative is not None and relative != str(row[1]):
            connection.execute(
                f"UPDATE {table} SET {column} = ? WHERE {key} = ?", (relative, row[0])
            )
            changed += 1
    return changed
