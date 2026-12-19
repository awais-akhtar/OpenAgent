"""Public representations of communication database rows."""

from __future__ import annotations

import json
from typing import Any

CONNECTOR_SECRET_KEYS = ("password", "smtp_password", "imap_password")


def public_connector_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Settings safe to show: each saved password becomes a ``<key>_saved`` flag."""
    config = {
        key: value
        for key, value in raw.items()
        if key != "secrets" and key not in CONNECTOR_SECRET_KEYS
    }
    secrets = raw.get("secrets", {})
    saved = set(secrets) if isinstance(secrets, dict) else set()
    saved.update(key for key in CONNECTOR_SECRET_KEYS if raw.get(key))
    for key in saved.intersection(CONNECTOR_SECRET_KEYS):
        config[f"{key}_saved"] = True
    return config


def connector_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "platform": row["platform"],
        "label": row["label"],
        "enabled": bool(row["enabled"]),
        "config": public_connector_config(json.loads(row["config_json"])),
        "capabilities": json.loads(row["capabilities_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def contact_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "name": row["name"],
        "handles": json.loads(row["handles_json"]),
        "notes": row["notes"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def attachment_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "message_id": row["message_id"],
        "filename": row["filename"],
        "content_type": row["content_type"],
        "size_bytes": row["size_bytes"],
        "sha256": row["sha256"],
        "local_path": row["local_path"],
        "document_id": row["document_id"],
        "metadata": json.loads(row["metadata_json"] or "{}"),
        "created_at": row["created_at"],
    }


def message_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "platform": row["platform"],
        "thread_id": row["thread_id"],
        "sender": row["sender"],
        "recipients": json.loads(row["recipients_json"]),
        "subject": row["subject"],
        "body": row["body"],
        "summary": row["summary"],
        "priority": row["priority"],
        "follow_up": bool(row["follow_up"]),
        "read": bool(row["read"]),
        "answered": bool(row["answered"]),
        "spam": bool(row["spam"]),
        "archived": bool(row["archived"]),
        "folder": row["folder"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
    }


def draft_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "platform": row["platform"],
        "message_id": row["message_id"],
        "recipients": json.loads(row["recipients_json"]),
        "subject": row["subject"],
        "body": row["body"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def sent_message_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "draft_id": row["draft_id"],
        "platform": row["platform"],
        "recipients": json.loads(row["recipients_json"]),
        "subject": row["subject"],
        "body": row["body"],
        "status": row["status"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
    }


def approval_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "draft_id": row["draft_id"],
        "reason": row["reason"],
        "status": row["status"],
        "created_at": row["created_at"],
        "resolved_at": row["resolved_at"],
    }


def sync_run_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "platform": row["platform"],
        "status": row["status"],
        "allow_external": bool(row["allow_external"]),
        "imported_messages": row["imported_messages"],
        "imported_contacts": row["imported_contacts"],
        "imported_calendar_events": row["imported_calendar_events"],
        "error": row["error"],
        "metadata": json.loads(row["metadata_json"]),
        "started_at": row["started_at"],
        "completed_at": row["completed_at"],
    }


def oauth_account_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "platform": row["platform"],
        "provider": row["provider"],
        "label": row["label"],
        "client_id": row["client_id"],
        "auth_endpoint": row["auth_endpoint"],
        "token_endpoint": row["token_endpoint"],
        "redirect_uri": row["redirect_uri"],
        "scopes": json.loads(row["scopes_json"] or "[]"),
        "token_present": bool(row["access_token"]),
        "refresh_token_present": bool(row["refresh_token"]),
        "expires_at": row["expires_at"],
        "token_type": row["token_type"],
        "mailbox_policy": json.loads(row["mailbox_policy_json"] or "{}"),
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "privacy_boundary": "OAuth secrets and tokens stay in the local OpenAgent database and are never returned in API responses.",
    }


def calendar_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "calendar_id": row["calendar_id"],
        "title": row["title"],
        "starts_at": row["starts_at"],
        "ends_at": row["ends_at"],
        "attendees": json.loads(row["attendees_json"]),
        "source": row["source"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
    }
