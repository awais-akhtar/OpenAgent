"""Persistence row mappings for the production runtime."""

from __future__ import annotations

import json
from typing import Any


def policy_rule_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "scope": row["scope"],
        "effect": row["effect"],
        "conditions": json.loads(row["conditions_json"]),
        "priority": row["priority"],
        "description": row["description"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def queue_job_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "queue": row["queue"],
        "kind": row["kind"],
        "payload": json.loads(row["payload_json"]),
        "status": row["status"],
        "attempts": row["attempts"],
        "max_attempts": row["max_attempts"],
        "next_run_at": row["next_run_at"],
        "result": json.loads(row["result_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def audit_anchor_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "from_event_id": row["from_event_id"],
        "to_event_id": row["to_event_id"],
        "event_count": row["event_count"],
        "merkle_root": row["merkle_root"],
        "previous_anchor_hash": row["previous_anchor_hash"],
        "anchor_hash": row["anchor_hash"],
        "storage_mode": row["storage_mode"],
        "created_at": row["created_at"],
    }


def vector_index_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "name": row["name"],
        "dimensions": row["dimensions"],
        "metric": row["metric"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def vector_record_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "index_id": row["index_id"],
        "project": row["project"],
        "namespace": row["namespace"],
        "external_id": row["external_id"],
        "content": row["content"],
        "vector": json.loads(row["vector_json"]),
        "magnitude": row["magnitude"],
        "metadata": json.loads(row["metadata_json"]),
        "tombstoned": bool(row["tombstoned"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def connector_adapter_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "platform": row["platform"],
        "mode": row["mode"],
        "endpoint_url": row["endpoint_url"],
        "poll_interval_seconds": row["poll_interval_seconds"],
        "credentials_ref": row["credentials_ref"],
        "enabled": bool(row["enabled"]),
        "config": json.loads(row["config_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def crypto_envelope_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "label": row["label"],
        "recipients": json.loads(row["recipients_json"]),
        "envelope": json.loads(row["envelope_json"]),
        "provider": row["provider"],
        "created_at": row["created_at"],
    }


def app_package_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "app_type": row["app_type"],
        "platform": row["platform"],
        "manifest": json.loads(row["manifest_json"]),
        "package_path": row["package_path"],
        "status": row["status"],
        "created_at": row["created_at"],
    }


def agent_package_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "name": row["name"],
        "version": row["version"],
        "author": row["author"],
        "manifest": json.loads(row["manifest_json"]),
        "signature": row["signature"],
        "status": row["status"],
        "created_at": row["created_at"],
    }


def finetune_job_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "model_id": row["model_id"],
        "job_type": row["job_type"],
        "dataset_ref": row["dataset_ref"],
        "hyperparameters": json.loads(row["hyperparameters_json"]),
        "status": row["status"],
        "artifact": json.loads(row["artifact_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def proactive_job_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "name": row["name"],
        "query": row["query"],
        "cadence_seconds": row["cadence_seconds"],
        "enabled": bool(row["enabled"]),
        "last_run_at": row["last_run_at"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
