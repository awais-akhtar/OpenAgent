"""Persistence row conversion for the model cookbook."""

from __future__ import annotations

import json
from typing import Any

def host_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "label": row["label"],
        "host_type": row["host_type"],
        "address": row["address"],
        "config": json.loads(row["config_json"] or "{}"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def session_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "host_id": row["host_id"],
        "model_ref": row["model_ref"],
        "runner": row["runner"],
        "command": json.loads(row["command_json"] or "[]"),
        "pid": row["pid"],
        "status": row["status"],
        "mode": row["mode"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "stopped_at": row["stopped_at"],
        "endpoint": row["endpoint"] if "endpoint" in row.keys() else "",
    }


def log_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "session_id": row["session_id"],
        "level": row["level"],
        "message": row["message"],
        "created_at": row["created_at"],
    }


def certification_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "endpoint": row["endpoint"],
        "model_ref": row["model_ref"],
        "status": row["status"],
        "report": json.loads(row["report_json"] or "{}"),
        "report_signature": row["report_signature"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
