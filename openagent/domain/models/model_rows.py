"""Persistence row conversion for local models."""

from __future__ import annotations

import json
from typing import Any

def model_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "provider": row["provider"],
        "source_url": row["source_url"],
        "local_path": row["local_path"],
        "status": row["status"],
        "size_bytes": row["size_bytes"],
        "sha256": row["sha256"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def model_job_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "kind": row["kind"],
        "project": row["project"],
        "status": row["status"],
        "model_name": row["model_name"],
        "model_id": row["model_id"],
        "progress": row["progress"],
        "current_step": row["current_step"],
        "cancel_requested": bool(row["cancel_requested"]),
        "result": json.loads(row["result_json"]),
        "error": row["error"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "completed_at": row["completed_at"],
    }


def quant_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "model_id": row["model_id"],
        "method": row["method"],
        "bits": row["bits"],
        "format": row["format"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
    }


def adapter_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "label": row["label"],
        "hardware": row["hardware"],
        "available": bool(row["available"]),
        "metadata": json.loads(row["metadata_json"]),
    }


def marketplace_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "provider": row["provider"],
        "recommended_engine": row["recommended_engine"],
        "metadata": json.loads(row["metadata_json"]),
    }
