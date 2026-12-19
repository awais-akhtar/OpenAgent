"""One shared "keep the newest N rows" prune for per-scope growth caps."""

from __future__ import annotations

from typing import Any, Sequence


def keep_newest(
    connection: Any,
    table: str,
    scope: dict[str, Any],
    limit: int,
    *,
    order_by: str = "created_at",
) -> int:
    """Delete rows of *table* matching *scope* beyond the newest *limit*.

    *table*, the scope column names and *order_by* are code constants, never
    request data; scope values are bound parameters. Returns rows deleted.
    """
    columns: Sequence[str] = list(scope)
    if not columns:
        raise ValueError("retention requires an explicit scope")
    values = [scope[column] for column in columns]
    where = " AND ".join(f"{column} = ?" for column in columns)
    cursor = connection.execute(
        f"DELETE FROM {table} WHERE {where} AND rowid NOT IN "
        f"(SELECT rowid FROM {table} WHERE {where} "
        f"ORDER BY {order_by} DESC, rowid DESC LIMIT ?)",
        [*values, *values, max(0, int(limit))],
    )
    return max(0, cursor.rowcount)
