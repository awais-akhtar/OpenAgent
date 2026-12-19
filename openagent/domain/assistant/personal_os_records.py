"""Personal OS persistence records and input normalization."""

from __future__ import annotations

import json
from typing import Any


def preset_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "name": row["name"],
        "kind": row["kind"],
        "instructions": row["instructions"],
        "provider": row["provider"],
        "model": row["model"],
        "parameters": json.loads(row["parameters_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def signature_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "label": row["label"],
        "content": row["content"],
        "is_default": bool(row["is_default"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def draft_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "title": row["title"],
        "content": row["content"],
        "status": row["status"],
        "version": row["version"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def draft_version_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "draft_id": row["draft_id"],
        "version": row["version"],
        "content": row["content"],
        "created_at": row["created_at"],
    }


def note_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "title": row["title"],
        "body": row["body"],
        "tags": json.loads(row["tags_json"]),
        "due_at": row["due_at"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def gallery_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "title": row["title"],
        "media_type": row["media_type"],
        "source_path": row["source_path"],
        "content_hash": row["content_hash"],
        "tags": json.loads(row["tags_json"]),
        "favorite": bool(row["favorite"]),
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def compare_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "prompt": row["prompt"],
        "left_label": row["left_label"],
        "left_output": row["left_output"],
        "right_label": row["right_label"],
        "right_output": row["right_output"],
        "vote": row["vote"],
        "winner": row["winner"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def clean_tags(tags: list[str] | None) -> list[str]:
    cleaned = []
    for tag in tags or []:
        text = str(tag).strip().lower()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned[:25]


def as_list(value: Any) -> list[dict[str, Any]]:
    return (
        [item for item in value if isinstance(item, dict)]
        if isinstance(value, list)
        else []
    )


def imported_version_order(item: dict[str, Any]) -> int:
    """Sort malformed external version labels last without aborting an import."""
    try:
        return int(item.get("version", 0) or 0)
    except (OverflowError, TypeError, ValueError):
        return 0


def _scoped_by_id(
    table: str, record_id: str, project: str | None, owner: str | None
) -> tuple[str, tuple[Any, ...]]:
    """SELECT for one row by id, narrowed to a project and/or owner when given."""
    clauses = ["id = ?"]
    params: list[Any] = [record_id]
    if project is not None:
        clauses.append("project = ?")
        params.append(project)
    if owner is not None:
        clauses.append("owner = ?")
        params.append(owner)
    return f"SELECT * FROM {table} WHERE " + " AND ".join(clauses), tuple(params)
