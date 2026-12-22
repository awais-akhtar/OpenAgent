"""Shared additive-column helper for tables created lazily by their managers."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def ensure_columns(
    connection: sqlite3.Connection,
    table: str,
    columns: Mapping[str, str],
) -> list[str]:
    """Add each missing column to ``table``; return the names that were added.

    ``columns`` maps column name to its SQL definition (type, NOT NULL, DEFAULT).
    Existing columns are left untouched, so the call is idempotent. A table that
    does not exist is a no-op (PRAGMA table_info returns no rows and ALTER would
    fail), which keeps lazily created tables safe.
    """
    if not _IDENTIFIER.match(table):
        raise ValueError(f"invalid table name: {table!r}")
    existing = {
        str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")
    }
    if not existing:
        return []
    added: list[str] = []
    for name, definition in columns.items():
        if not _IDENTIFIER.match(name):
            raise ValueError(f"invalid column name: {name!r}")
        if name in existing:
            continue
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
        added.append(name)
    return added
