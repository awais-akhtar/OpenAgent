"""Stage 5 local communication hub."""

from __future__ import annotations

import base64
from collections import Counter
from datetime import datetime, timezone
from email.message import EmailMessage
from email.parser import BytesParser
from email.policy import default as email_policy
import imaplib
import json
from pathlib import Path
import re
import secrets
import smtplib
import threading
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

from openagent.domain.communications.communication_rows import (
    CONNECTOR_SECRET_KEYS,
    public_connector_config,
    connector_row,
    contact_row,
    attachment_row,
    message_row,
    draft_row,
    sent_message_row,
    approval_row,
    sync_run_row,
    oauth_account_row,
    calendar_row,
)
from openagent.infrastructure.util.network import is_loopback_host
from openagent.infrastructure.persistence.models import (
    AuditEvent,
    ContextEvent,
    stable_id,
    utc_now,
    unique_id,
)
from openagent.infrastructure.util.sql import like_escape
from openagent.infrastructure.util.files import (
    atomic_write_bytes,
    is_within,
    read_or_create_secret,
    safe_filename,
)
from openagent.domain.security.egress import EgressClient, EgressError, _trusted_context
from openagent.domain.security.security_privacy import decrypt_text, encrypt_text
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.hashing import sha256_hex
from openagent.infrastructure.util.limits import MIB
from openagent.infrastructure.util.times import parse_iso_z
from openagent.infrastructure.util.text import stored_error_text

FOLLOW_UP_RE = re.compile(
    r"\b(follow up|remind|deadline|due|please|can you|could you|waiting)\b|\?", re.I
)
# Drafts currently being handed to a mail server, shared by every hub instance.
_SENDING_DRAFTS: set[tuple[str, str]] = set()
_SENDING_LOCK = threading.Lock()


class CommunicationMessageNotFoundError(ValueError):
    """Raised when an inbox record is absent or outside the requested owner/project scope."""


OAUTH_PROVIDER_DEFAULTS: dict[str, dict[str, Any]] = {
    "generic": {
        "auth_endpoint": "",
        "token_endpoint": "",
        "scopes": ["openid", "email"],
        "mailboxes": {
            "inbox": "INBOX",
            "archive": "Archive",
            "sent": "Sent",
            "trash": "Trash",
        },
    },
    "google": {
        "auth_endpoint": "https://accounts.google.com/o/oauth2/v2/auth",
        "token_endpoint": "https://oauth2.googleapis.com/token",
        "scopes": ["https://mail.google.com/"],
        "mailboxes": {
            "inbox": "INBOX",
            "archive": "[Gmail]/All Mail",
            "sent": "[Gmail]/Sent Mail",
            "trash": "[Gmail]/Trash",
        },
        "extra_auth_params": {"access_type": "offline", "prompt": "consent"},
    },
    "microsoft": {
        "auth_endpoint": "https://login.microsoftonline.com/common/oauth2/v2.0/authorize",
        "token_endpoint": "https://login.microsoftonline.com/common/oauth2/v2.0/token",
        "scopes": [
            "offline_access",
            "https://outlook.office.com/IMAP.AccessAsUser.All",
            "https://outlook.office.com/SMTP.Send",
        ],
        "mailboxes": {
            "inbox": "INBOX",
            "archive": "Archive",
            "sent": "Sent Items",
            "trash": "Deleted Items",
        },
    },
}


class CommunicationApprovalRequired(RuntimeError):
    """Raised when a send action needs approval."""


class CommunicationHub:
    def __init__(self, store: OpenAgentStore):
        self.store = store
        self.egress = EgressClient()
        self.initialize()
        self._migrate_oauth_secrets()
        self.seed_connectors()

    def initialize(self) -> None:
        with self.store.session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS communication_connectors (
                    id TEXT PRIMARY KEY,
                    platform TEXT NOT NULL,
                    label TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 0,
                    config_json TEXT NOT NULL DEFAULT '{}',
                    capabilities_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS communication_connector_owner_configs (
                    platform TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 0,
                    config_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (platform, owner)
                );

                CREATE TABLE IF NOT EXISTS inbox_messages (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    platform TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    recipients_json TEXT NOT NULL DEFAULT '[]',
                    subject TEXT NOT NULL DEFAULT '',
                    body TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    priority TEXT NOT NULL DEFAULT 'normal',
                    follow_up INTEGER NOT NULL DEFAULT 0,
                    read INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_inbox_project_created
                    ON inbox_messages(project, created_at DESC);

                CREATE TABLE IF NOT EXISTS communication_drafts (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    platform TEXT NOT NULL,
                    message_id TEXT NOT NULL DEFAULT '',
                    recipients_json TEXT NOT NULL DEFAULT '[]',
                    subject TEXT NOT NULL DEFAULT '',
                    body TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS communication_send_approvals (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    draft_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS sent_messages (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    draft_id TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    recipients_json TEXT NOT NULL DEFAULT '[]',
                    subject TEXT NOT NULL DEFAULT '',
                    body TEXT NOT NULL,
                    status TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS communication_calendar_events (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    calendar_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    starts_at TEXT NOT NULL,
                    ends_at TEXT NOT NULL,
                    attendees_json TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT 'local',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_communication_calendar_project_start
                    ON communication_calendar_events(project, owner, starts_at);

                CREATE TABLE IF NOT EXISTS communication_sync_runs (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    platform TEXT NOT NULL,
                    status TEXT NOT NULL,
                    allow_external INTEGER NOT NULL DEFAULT 0,
                    imported_messages INTEGER NOT NULL DEFAULT 0,
                    imported_contacts INTEGER NOT NULL DEFAULT 0,
                    imported_calendar_events INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    started_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_communication_sync_runs_project
                    ON communication_sync_runs(project, started_at DESC);

                CREATE TABLE IF NOT EXISTS communication_dead_letters (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    platform TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_communication_dead_letters_project
                    ON communication_dead_letters(project, created_at DESC);

                CREATE TABLE IF NOT EXISTS communication_oauth_accounts (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL DEFAULT 'default',
                    owner TEXT NOT NULL DEFAULT 'local',
                    platform TEXT NOT NULL DEFAULT 'email',
                    provider TEXT NOT NULL DEFAULT 'generic',
                    label TEXT NOT NULL DEFAULT '',
                    client_id TEXT NOT NULL DEFAULT '',
                    client_secret TEXT NOT NULL DEFAULT '',
                    auth_endpoint TEXT NOT NULL DEFAULT '',
                    token_endpoint TEXT NOT NULL DEFAULT '',
                    redirect_uri TEXT NOT NULL DEFAULT '',
                    scopes_json TEXT NOT NULL DEFAULT '[]',
                    access_token TEXT NOT NULL DEFAULT '',
                    refresh_token TEXT NOT NULL DEFAULT '',
                    expires_at TEXT NOT NULL DEFAULT '',
                    token_type TEXT NOT NULL DEFAULT 'Bearer',
                    mailbox_policy_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'configured',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS communication_oauth_callbacks (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL DEFAULT 'default',
                    owner TEXT NOT NULL DEFAULT 'local',
                    account_id TEXT NOT NULL DEFAULT '',
                    provider TEXT NOT NULL DEFAULT '',
                    state TEXT NOT NULL DEFAULT '',
                    code_fingerprint TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    redirect_uri TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS communication_attachments (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL DEFAULT 'default',
                    owner TEXT NOT NULL DEFAULT 'local',
                    message_id TEXT NOT NULL DEFAULT '',
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL DEFAULT 'application/octet-stream',
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    sha256 TEXT NOT NULL,
                    local_path TEXT NOT NULL,
                    document_id TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS communication_scheduled_sends (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    draft_id TEXT NOT NULL,
                    approval_id TEXT NOT NULL DEFAULT '',
                    send_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'scheduled',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_communication_scheduled_due ON communication_scheduled_sends(status, send_at);
                """
            )
            for table in (
                "inbox_messages",
                "communication_drafts",
                "communication_send_approvals",
                "sent_messages",
                "communication_calendar_events",
                "communication_sync_runs",
                "communication_dead_letters",
                "communication_oauth_accounts",
                "communication_oauth_callbacks",
                "communication_attachments",
                "communication_scheduled_sends",
            ):
                self._ensure_column(
                    connection, table, "owner", "TEXT NOT NULL DEFAULT 'local'"
                )
            self._migrate_communication_calendar(connection)
            for column, definition in (
                ("folder", "TEXT NOT NULL DEFAULT 'inbox'"),
                ("answered", "INTEGER NOT NULL DEFAULT 0"),
                ("spam", "INTEGER NOT NULL DEFAULT 0"),
                ("archived", "INTEGER NOT NULL DEFAULT 0"),
            ):
                self._ensure_column(connection, "inbox_messages", column, definition)
            connection.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_inbox_owner_project_created
                    ON inbox_messages(owner, project, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_communication_oauth_owner_project
                    ON communication_oauth_accounts(owner, project, platform);
                CREATE INDEX IF NOT EXISTS idx_communication_oauth_callbacks_project
                    ON communication_oauth_callbacks(project, owner, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_communication_attachments_project
                    ON communication_attachments(project, owner, created_at DESC);
                """
            )

    def _migrate_communication_calendar(self, connection: Any) -> None:
        """Move only legacy rows whose IDs match the communication event identity."""
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(calendar_events)")
        }
        required = {
            "id",
            "project",
            "owner",
            "calendar_id",
            "title",
            "starts_at",
            "ends_at",
            "attendees_json",
            "source",
            "metadata_json",
            "created_at",
        }
        if not required.issubset(columns):
            return
        rows = connection.execute(
            "SELECT id, project, owner, calendar_id, title, starts_at, ends_at, attendees_json, "
            "source, metadata_json, created_at FROM calendar_events"
        ).fetchall()
        for row in rows:
            expected = stable_id(
                "calendar",
                row["project"],
                row["owner"],
                row["calendar_id"],
                row["title"],
                row["starts_at"],
                row["ends_at"],
            )
            if row["id"] != expected:
                continue
            connection.execute(
                "INSERT OR IGNORE INTO communication_calendar_events "
                "(id, project, owner, calendar_id, title, starts_at, ends_at, attendees_json, source, metadata_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                tuple(row),
            )
            copied = connection.execute(
                "SELECT id, project, owner, calendar_id, title, starts_at, ends_at, attendees_json, "
                "source, metadata_json, created_at FROM communication_calendar_events WHERE id = ?",
                (row["id"],),
            ).fetchone()
            if copied is not None and tuple(copied) == tuple(row):
                connection.execute(
                    "DELETE FROM calendar_events WHERE id = ?", (row["id"],)
                )

    def _ensure_column(
        self, connection: Any, table: str, column: str, definition: str
    ) -> None:
        columns = {
            row["name"]
            for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def seed_connectors(self) -> None:
        connectors = {
            "email": ["inbox", "draft", "send", "search"],
            "caldav": ["calendar", "availability"],
            "slack": ["inbox", "draft", "send"],
            "discord": ["inbox", "draft", "send"],
            "telegram": ["inbox", "draft", "send"],
            "signal": ["inbox", "draft", "send"],
            "teams": ["inbox", "draft", "send"],
            "sms": ["inbox", "draft", "send"],
            "whatsapp": ["inbox", "draft", "send"],
        }
        now = utc_now()
        with self.store.session() as connection:
            for platform, capabilities in connectors.items():
                connection.execute(
                    """
                    INSERT OR IGNORE INTO communication_connectors (
                        id, platform, label, enabled, config_json, capabilities_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        platform,
                        platform,
                        platform.replace("-", " ").title(),
                        0,
                        "{}",
                        json.dumps(capabilities),
                        now,
                        now,
                    ),
                )

    def connectors(self, owner: str = "local") -> list[dict[str, Any]]:
        """Connectors as the API shows them: a saved password is reported, never returned.

        Settings and passwords are per owner. The built-in ``local`` owner keeps
        the original rows, so a single-user desktop is unchanged; every other
        owner starts with nothing configured and never sees another's mailbox.
        """
        owner = (owner or "local").strip() or "local"
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM communication_connectors ORDER BY platform"
            ).fetchall()
            if owner == "local":
                return [connector_row(row) for row in rows]
            own = {
                str(item["platform"]): item
                for item in connection.execute(
                    "SELECT * FROM communication_connector_owner_configs WHERE owner = ?",
                    (owner,),
                ).fetchall()
            }
        result = []
        for row in rows:
            item = connector_row(row)
            mine = own.get(str(row["platform"]))
            item["enabled"] = bool(mine["enabled"]) if mine is not None else False
            item["config"] = (
                public_connector_config(json.loads(mine["config_json"] or "{}"))
                if mine is not None
                else {}
            )
            result.append(item)
        return result

    def _owner_connector_state(
        self, connection: Any, platform: str, owner: str
    ) -> tuple[Any, dict[str, Any]]:
        """Return (row for the shared connector, this owner's stored config)."""
        row = connection.execute(
            "SELECT config_json FROM communication_connectors WHERE id = ?", (platform,)
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown connector '{platform}'.")
        if owner == "local":
            return row, json.loads(row["config_json"] or "{}")
        mine = connection.execute(
            "SELECT config_json FROM communication_connector_owner_configs WHERE platform = ? AND owner = ?",
            (platform, owner),
        ).fetchone()
        return row, json.loads(mine["config_json"] or "{}") if mine is not None else {}

    def _credential_key(self) -> str:
        """Key for mailbox passwords, kept in its own owner-only file beside the data."""
        return read_or_create_secret(
            self.store.data_dir / ".communication-credentials-key"
        )

    def _encrypt_oauth_value(self, value: str) -> str:
        return (
            json.dumps(encrypt_text(value, self._credential_key()), sort_keys=True)
            if value
            else ""
        )

    def _decrypt_oauth_value(self, value: str) -> str:
        """Read current envelopes and legacy local rows created before encryption."""
        if not value:
            return ""
        try:
            payload = json.loads(value)
        except (TypeError, ValueError):
            return value
        if isinstance(payload, dict) and "version" in payload:
            return decrypt_text(payload, self._credential_key())
        return value

    def _migrate_oauth_secrets(self) -> None:
        """Encrypt legacy OAuth values in place without changing account IDs or tokens."""
        fields = ("client_secret", "access_token", "refresh_token")
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT id, client_secret, access_token, refresh_token FROM communication_oauth_accounts"
            ).fetchall()
            for row in rows:
                changes = {}
                for field in fields:
                    raw = str(row[field] or "")
                    if not raw:
                        continue
                    try:
                        payload = json.loads(raw)
                    except ValueError:
                        payload = None
                    if not (isinstance(payload, dict) and "version" in payload):
                        changes[field] = self._encrypt_oauth_value(raw)
                if changes:
                    connection.execute(
                        "UPDATE communication_oauth_accounts SET "
                        + ", ".join(f"{field} = ?" for field in changes)
                        + " WHERE id = ?",
                        (*changes.values(), row["id"]),
                    )

    # ------------------------------------------------------------------
    # OAuth provider onboarding and token lifecycle
    # ------------------------------------------------------------------

    def oauth_providers(self) -> list[dict[str, Any]]:
        return [
            {
                "id": provider,
                "auth_endpoint": config["auth_endpoint"],
                "token_endpoint": config["token_endpoint"],
                "scopes": list(config["scopes"]),
                "mailbox_policy": config["mailboxes"],
                "privacy_boundary": "OAuth metadata is local configuration. Token exchange only runs when allow_external is true.",
            }
            for provider, config in sorted(OAUTH_PROVIDER_DEFAULTS.items())
        ]

    def provider_certification_matrix(self) -> dict[str, Any]:
        providers = []
        for provider, config in sorted(OAUTH_PROVIDER_DEFAULTS.items()):
            providers.append(
                {
                    "id": provider,
                    "protocols": ["oauth", "imap", "smtp"]
                    if provider != "generic"
                    else ["oauth", "imap", "smtp", "custom"],
                    "auth_endpoint": config["auth_endpoint"],
                    "token_endpoint": config["token_endpoint"],
                    "scopes": list(config["scopes"]),
                    "mailbox_policy": dict(config["mailboxes"]),
                    "callback_supported": True,
                    "token_refresh_supported": True,
                    "live_cert_env": {
                        "google": "OPENAGENT_CERT_GMAIL",
                        "microsoft": "OPENAGENT_CERT_OUTLOOK",
                        "generic": "OPENAGENT_CERT_IMAP",
                    }.get(provider, "OPENAGENT_CERT_PROVIDER"),
                    "privacy_boundary": "Provider setup stays local. Live network certification is opt-in through environment flags and user credentials.",
                }
            )
        providers.extend(
            [
                {
                    "id": "fastmail-caldav",
                    "protocols": ["caldav"],
                    "live_cert_env": "OPENAGENT_CERT_CALDAV",
                    "privacy_boundary": "CalDAV certification is opt-in and uses local user-supplied credentials.",
                },
                {
                    "id": "nextcloud-caldav",
                    "protocols": ["caldav"],
                    "live_cert_env": "OPENAGENT_CERT_CALDAV",
                    "privacy_boundary": "CalDAV certification is opt-in and uses local user-supplied credentials.",
                },
                {
                    "id": "radicale-caldav",
                    "protocols": ["caldav"],
                    "live_cert_env": "OPENAGENT_CERT_CALDAV",
                    "privacy_boundary": "CalDAV certification is opt-in and uses local user-supplied credentials.",
                },
            ]
        )
        return {
            "status": "local-certification-ready",
            "providers": providers,
            "gated_live_tests": [
                "OPENAGENT_CERT_GMAIL",
                "OPENAGENT_CERT_OUTLOOK",
                "OPENAGENT_CERT_CALDAV",
            ],
            "privacy_boundary": "Certification metadata is local. No provider is contacted by this endpoint.",
        }

    def record_oauth_callback(
        self,
        *,
        state: str,
        code: str = "",
        error: str = "",
        account_id: str = "",
        redirect_uri: str = "",
        owner: str = "local",
        project: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        account: dict[str, Any] | None = None
        if account_id:
            try:
                account = self.get_oauth_account(
                    account_id, owner=owner if owner else ""
                )
                project = str(account.get("project", project))
                owner = str(account.get("owner", owner or "local"))
            except Exception:
                account = None
        callback_id = unique_id("oauth-callback", project, owner, account_id, state)
        fingerprint = sha256_hex(code) if code else ""
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO communication_oauth_callbacks (
                    id, project, owner, account_id, provider, state, code_fingerprint,
                    error, redirect_uri, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    callback_id,
                    project or "default",
                    owner or "local",
                    account_id,
                    str((account or {}).get("provider", "")),
                    state,
                    fingerprint,
                    error,
                    redirect_uri,
                    json.dumps(metadata or {}, sort_keys=True),
                    created_at,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="communication",
                action="oauth.callback",
                resource=f"oauth_callback:{callback_id}",
                project=project or "default",
                metadata={
                    "account_id": account_id,
                    "state": state,
                    "has_code": bool(code),
                    "has_error": bool(error),
                },
            )
        )
        return {
            "id": callback_id,
            "project": project or "default",
            "owner": owner or "local",
            "account_id": account_id,
            "provider": str((account or {}).get("provider", "")),
            "state": state,
            "code_received": bool(code),
            "code_fingerprint": fingerprint,
            "error": error,
            "redirect_uri": redirect_uri,
            "created_at": created_at,
            "privacy_boundary": "Authorization code text is never returned. Only a local fingerprint is stored.",
        }

    def oauth_callbacks(
        self, *, project: str = "default", owner: str = "", limit: int = 50
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        args: list[Any] = [project or "default"]
        if owner:
            clauses.append("owner = ?")
            args.append(owner)
        args.append(max(1, min(limit, 200)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM communication_oauth_callbacks WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
                tuple(args),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "project": row["project"],
                "owner": row["owner"],
                "account_id": row["account_id"],
                "provider": row["provider"],
                "state": row["state"],
                "code_received": bool(row["code_fingerprint"]),
                "code_fingerprint": row["code_fingerprint"],
                "error": row["error"],
                "redirect_uri": row["redirect_uri"],
                "metadata": json.loads(row["metadata_json"] or "{}"),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def configure_oauth_account(
        self,
        *,
        provider: str,
        platform: str = "email",
        project: str = "default",
        owner: str = "local",
        label: str = "",
        client_id: str = "",
        client_secret: str = "",
        auth_endpoint: str = "",
        token_endpoint: str = "",
        redirect_uri: str = "",
        scopes: list[str] | None = None,
        mailbox_policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        provider = (provider or "generic").strip().lower()
        defaults = OAUTH_PROVIDER_DEFAULTS.get(
            provider, OAUTH_PROVIDER_DEFAULTS["generic"]
        )
        auth_endpoint = auth_endpoint.strip() or str(defaults["auth_endpoint"])
        token_endpoint = token_endpoint.strip() or str(defaults["token_endpoint"])
        scopes = (
            scopes if scopes is not None else [str(item) for item in defaults["scopes"]]
        )
        mailbox_policy = (
            mailbox_policy
            if mailbox_policy is not None
            else dict(defaults["mailboxes"])
        )
        owner = owner or "local"
        project = project or "default"
        platform = (platform or "email").strip().lower()
        account_id = stable_id(
            "oauth-account",
            project,
            owner,
            platform,
            provider,
            label or client_id or auth_endpoint,
        )
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO communication_oauth_accounts (
                    id, project, owner, platform, provider, label, client_id, client_secret,
                    auth_endpoint, token_endpoint, redirect_uri, scopes_json, access_token,
                    refresh_token, expires_at, token_type, mailbox_policy_json, status,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?,
                          COALESCE(NULLIF(?, ''), (SELECT client_secret FROM communication_oauth_accounts WHERE id = ?), ''),
                          ?, ?, ?, ?, COALESCE((SELECT access_token FROM communication_oauth_accounts WHERE id = ?), ''),
                          COALESCE((SELECT refresh_token FROM communication_oauth_accounts WHERE id = ?), ''),
                          COALESCE((SELECT expires_at FROM communication_oauth_accounts WHERE id = ?), ''),
                          COALESCE((SELECT token_type FROM communication_oauth_accounts WHERE id = ?), 'Bearer'),
                          ?, 'configured', COALESCE((SELECT created_at FROM communication_oauth_accounts WHERE id = ?), ?), ?)
                """,
                (
                    account_id,
                    project,
                    owner,
                    platform,
                    provider,
                    label or provider.title(),
                    client_id,
                    self._encrypt_oauth_value(client_secret),
                    account_id,
                    auth_endpoint,
                    token_endpoint,
                    redirect_uri,
                    json.dumps(scopes),
                    account_id,
                    account_id,
                    account_id,
                    account_id,
                    json.dumps(mailbox_policy or {}, sort_keys=True),
                    account_id,
                    now,
                    now,
                ),
            )
        return self.get_oauth_account(account_id, owner=owner)

    def get_oauth_account(self, account_id: str, *, owner: str = "") -> dict[str, Any]:
        with self.store.session() as connection:
            row = self._oauth_account_row(connection, account_id, owner=owner)
        return oauth_account_row(row)

    def oauth_accounts(
        self, *, project: str = "default", owner: str = "", platform: str = ""
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        args: list[Any] = [project or "default"]
        if owner:
            clauses.append("owner = ?")
            args.append(owner)
        if platform:
            clauses.append("platform = ?")
            args.append(platform.strip().lower())
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM communication_oauth_accounts WHERE "
                + " AND ".join(clauses)
                + " ORDER BY updated_at DESC, rowid DESC",
                tuple(args),
            ).fetchall()
        return [oauth_account_row(row) for row in rows]

    def oauth_authorization_url(
        self,
        account_id: str,
        *,
        owner: str = "",
        state: str = "",
        code_challenge: str = "",
    ) -> dict[str, Any]:
        with self.store.session() as connection:
            row = self._oauth_account_row(connection, account_id, owner=owner)
        if not row["auth_endpoint"]:
            raise ValueError("OAuth account has no authorization endpoint.")
        state = state or secrets.token_urlsafe(24)
        params: dict[str, str] = {
            "response_type": "code",
            "client_id": row["client_id"],
            "redirect_uri": row["redirect_uri"],
            "scope": " ".join(json.loads(row["scopes_json"] or "[]")),
            "state": state,
        }
        if code_challenge:
            params["code_challenge"] = code_challenge
            params["code_challenge_method"] = "S256"
        provider_defaults = OAUTH_PROVIDER_DEFAULTS.get(row["provider"], {})
        for key, value in dict(provider_defaults.get("extra_auth_params", {})).items():
            params.setdefault(str(key), str(value))
        endpoint = urlsplit(str(row["auth_endpoint"]))
        query = [
            (key, value)
            for key, value in parse_qsl(endpoint.query, keep_blank_values=True)
            if key not in params
        ]
        query.extend(params.items())
        return {
            "account_id": row["id"],
            "provider": row["provider"],
            "authorization_url": urlunsplit(
                (
                    endpoint.scheme,
                    endpoint.netloc,
                    endpoint.path,
                    urlencode(query),
                    endpoint.fragment,
                )
            ),
            "state": state,
            "pkce_required": bool(code_challenge),
            "privacy_boundary": "Opening this URL is a user-approved external OAuth step. OpenAgent only stores returned tokens locally.",
        }

    def refresh_oauth_token(
        self,
        account_id: str,
        *,
        owner: str = "",
        allow_external: bool = False,
        authorization_code: str = "",
        code_verifier: str = "",
    ) -> dict[str, Any]:
        with self.store.session() as connection:
            row = self._oauth_account_row(connection, account_id, owner=owner)
        if not allow_external:
            return {
                "account": oauth_account_row(row),
                "status": "approval_required",
                "requires_external_call": True,
                "reason": "Token exchange/refresh contacts the configured OAuth provider and requires allow_external=true.",
            }
        if not row["token_endpoint"]:
            raise ValueError("OAuth account has no token endpoint.")
        form: dict[str, str] = {
            "client_id": row["client_id"],
        }
        if row["client_secret"]:
            form["client_secret"] = self._decrypt_oauth_value(row["client_secret"])
        if authorization_code:
            form.update(
                {
                    "grant_type": "authorization_code",
                    "code": authorization_code,
                    "redirect_uri": row["redirect_uri"],
                }
            )
            if code_verifier:
                form["code_verifier"] = code_verifier
        elif row["refresh_token"]:
            form.update(
                {
                    "grant_type": "refresh_token",
                    "refresh_token": self._decrypt_oauth_value(row["refresh_token"]),
                }
            )
        else:
            raise ValueError(
                "OAuth account has no refresh_token; exchange an authorization_code first."
            )
        response = self.egress.fetch(
            row["token_endpoint"],
            approved=allow_external,
            purpose="OAuth token exchange or refresh",
            body=urlencode(form).encode("utf-8"),
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "OpenAgent-Communication-OAuth",
            },
            method="POST",
            timeout_seconds=30,
            max_response_bytes=2 * MIB,
            allowed_content_types={"application/json"},
        )
        if not 200 <= response.status < 300:
            raise ValueError(f"OAuth token refresh returned HTTP {response.status}.")
        try:
            data = json.loads(response.body.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - converted to operator-visible failure
            raise ValueError(f"OAuth token refresh failed: {exc}") from exc
        access_token = str(data.get("access_token", ""))
        refresh_token = str(
            data.get("refresh_token") or self._decrypt_oauth_value(row["refresh_token"])
        )
        if not access_token:
            raise ValueError("OAuth token response did not contain access_token.")
        expires_at = ""
        try:
            expires_in = int(data.get("expires_in", 0) or 0)
        except (TypeError, ValueError):
            expires_in = 0
        if expires_in > 0:
            expires_at = datetime.fromtimestamp(
                datetime.now(tz=timezone.utc).timestamp() + expires_in, tz=timezone.utc
            ).isoformat()
        token_type = str(data.get("token_type") or row["token_type"] or "Bearer")
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                UPDATE communication_oauth_accounts
                SET access_token = ?, refresh_token = ?, expires_at = ?, token_type = ?, status = 'token_ready', updated_at = ?
                WHERE id = ?
                """,
                (
                    self._encrypt_oauth_value(access_token),
                    self._encrypt_oauth_value(refresh_token),
                    expires_at,
                    token_type,
                    now,
                    account_id,
                ),
            )
            updated = self._oauth_account_row(connection, account_id, owner=owner)
        self.store.add_audit_event(
            AuditEvent(
                actor="communication",
                action="oauth.token_refresh",
                resource=f"oauth:{account_id}",
                project=row["project"],
                status="completed",
                metadata={
                    "provider": row["provider"],
                    "platform": row["platform"],
                    "owner": row["owner"],
                },
            )
        )
        return {"account": oauth_account_row(updated), "status": "token_ready"}

    def mailbox_policy(
        self, *, provider: str = "generic", account_id: str = "", owner: str = ""
    ) -> dict[str, Any]:
        if account_id:
            with self.store.session() as connection:
                row = self._oauth_account_row(connection, account_id, owner=owner)
            policy = json.loads(row["mailbox_policy_json"] or "{}")
            provider = row["provider"]
        else:
            defaults = OAUTH_PROVIDER_DEFAULTS.get(
                (provider or "generic").strip().lower(),
                OAUTH_PROVIDER_DEFAULTS["generic"],
            )
            policy = dict(defaults["mailboxes"])
        return {
            "provider": provider,
            "mailboxes": policy,
            "search_defaults": {"inbox": "UNSEEN", "archive": "ALL"},
            "edge_cases": [
                "Provider folder names are normalized before IMAP SELECT.",
                "OAuth XOAUTH2 is preferred when oauth_account_id is configured.",
                "Message-ID remains the dedupe thread anchor when present.",
            ],
        }

    def _oauth_account_row(
        self, connection: Any, account_id: str, *, owner: str = ""
    ) -> Any:
        if owner:
            row = connection.execute(
                "SELECT * FROM communication_oauth_accounts WHERE id = ? AND owner = ?",
                (account_id, owner),
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT * FROM communication_oauth_accounts WHERE id = ?", (account_id,)
            ).fetchone()
        if row is None:
            raise ValueError(f"Unknown OAuth account '{account_id}'.")
        return row

    def _fresh_oauth_access_token(self, account_id: str, *, owner: str = "") -> str:
        with self.store.session() as connection:
            row = self._oauth_account_row(connection, account_id, owner=owner)
        token = self._decrypt_oauth_value(str(row["access_token"] or ""))
        if token and not self._token_is_expired(str(row["expires_at"] or "")):
            return token
        refreshed = self.refresh_oauth_token(
            account_id, owner=owner, allow_external=True
        )
        account = refreshed.get("account", {}) if isinstance(refreshed, dict) else {}
        if not account.get("token_present"):
            raise ValueError("OAuth token refresh did not produce an access token.")
        with self.store.session() as connection:
            updated = self._oauth_account_row(connection, account_id, owner=owner)
        return self._decrypt_oauth_value(str(updated["access_token"]))

    def _token_is_expired(self, expires_at: str) -> bool:
        if not expires_at:
            return False
        try:
            expiry = parse_iso_z(expires_at)
        except ValueError:
            return True
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        return expiry <= datetime.now(tz=timezone.utc)

    def _xoauth2_payload(self, username: str, token: str) -> bytes:
        return f"user={username}\x01auth=Bearer {token}\x01\x01".encode("utf-8")

    def configure_connector(
        self,
        platform: str,
        *,
        enabled: bool,
        config: dict[str, Any] | None = None,
        owner: str = "local",
    ) -> dict[str, Any]:
        now = utc_now()
        platform = platform.strip().lower()
        owner = (owner or "local").strip() or "local"
        with self.store.session() as connection:
            _, stored = self._owner_connector_state(connection, platform, owner)
            # Passwords are encrypted before they are stored. Saving the form again
            # without retyping a password keeps the one already saved.
            kept = dict(stored.get("secrets", {}))
            for key in CONNECTOR_SECRET_KEYS:
                if key not in kept and isinstance(stored.get(key), str) and stored[key]:
                    kept[key] = encrypt_text(stored[key], self._credential_key())
            clean = {
                key: value
                for key, value in (config or {}).items()
                if key not in CONNECTOR_SECRET_KEYS and key != "secrets"
            }
            for key in CONNECTOR_SECRET_KEYS:
                value = str((config or {}).get(key, ""))
                if value:
                    kept[key] = encrypt_text(value, self._credential_key())
            if kept:
                clean["secrets"] = kept
            if owner == "local":
                connection.execute(
                    """
                    UPDATE communication_connectors
                    SET enabled = ?, config_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        1 if enabled else 0,
                        json.dumps(clean, sort_keys=True),
                        now,
                        platform,
                    ),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO communication_connector_owner_configs (platform, owner, enabled, config_json, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(platform, owner) DO UPDATE SET
                        enabled = excluded.enabled, config_json = excluded.config_json, updated_at = excluded.updated_at
                    """,
                    (
                        platform,
                        owner,
                        1 if enabled else 0,
                        json.dumps(clean, sort_keys=True),
                        now,
                    ),
                )
        return next(item for item in self.connectors(owner) if item["id"] == platform)

    def connector_config(self, platform: str, owner: str = "local") -> dict[str, Any]:
        """The owner's connector settings with passwords decrypted, for sending and syncing only."""
        platform = platform.strip().lower()
        owner = (owner or "local").strip() or "local"
        with self.store.session() as connection:
            _, config = self._owner_connector_state(connection, platform, owner)
        for key, payload in config.pop("secrets", {}).items():
            config[key] = decrypt_text(payload, self._credential_key())
        return config

    def verify_email_login(
        self, *, allow_external: bool = False, owner: str = "local"
    ) -> dict[str, Any]:
        """Authenticate to both mail servers without reading or sending messages."""
        if not allow_external:
            raise ValueError(
                "Explicit approval is required to contact the mail servers."
            )
        owner = (owner or "local").strip() or "local"
        config = self.connector_config("email", owner)
        username = str(
            config.get("imap_username") or config.get("username") or ""
        ).strip()
        smtp_username = str(config.get("smtp_username") or username).strip()
        imap_host = str(config.get("imap_host") or "").strip()
        smtp_host = str(config.get("smtp_host") or "").strip()
        imap_oauth = str(
            config.get("imap_oauth_account_id") or config.get("oauth_account_id") or ""
        ).strip()
        smtp_oauth = str(
            config.get("smtp_oauth_account_id") or config.get("oauth_account_id") or ""
        ).strip()
        if not (username and smtp_username and imap_host and smtp_host):
            raise ValueError(
                "Save an email address and both mail server addresses first."
            )
        if not imap_oauth and not config.get("imap_password"):
            raise ValueError(
                "Save an IMAP app password or connect an OAuth account first."
            )
        if not smtp_oauth and not config.get("smtp_password"):
            raise ValueError(
                "Save an SMTP app password or connect an OAuth account first."
            )
        if not config.get("imap_ssl", True) or not (
            config.get("smtp_ssl", True) or config.get("smtp_starttls", False)
        ):
            raise ValueError(
                "Encrypted IMAP and SMTP connections are required for login verification."
            )
        timeout = max(1, min(int(config.get("timeout_seconds") or 20), 30))
        try:
            # imaplib/smtplib default to an unverified TLS context; always pass a verifying one.
            with imaplib.IMAP4_SSL(
                imap_host,
                int(config.get("imap_port") or 993),
                timeout=timeout,
                ssl_context=_trusted_context(),
            ) as imap:
                if imap_oauth:
                    token = self._fresh_oauth_access_token(imap_oauth, owner=owner)
                    imap.authenticate(
                        "XOAUTH2", lambda _: self._xoauth2_payload(username, token)
                    )
                else:
                    imap.login(username, str(config["imap_password"]))
        except Exception:  # noqa: BLE001 - provider errors may contain credentials
            raise ValueError(
                "IMAP login failed. Check the account, credentials, and incoming server."
            ) from None
        try:
            use_ssl = bool(config.get("smtp_ssl", True))
            client_cls = smtplib.SMTP_SSL if use_ssl else smtplib.SMTP
            tls_context = _trusted_context()
            client_kwargs: dict[str, Any] = {"timeout": timeout}
            if use_ssl:
                client_kwargs["context"] = tls_context
            with client_cls(
                smtp_host,
                int(config.get("smtp_port") or (465 if use_ssl else 587)),
                **client_kwargs,
            ) as smtp:
                if not use_ssl:
                    smtp.starttls(context=tls_context)
                if smtp_oauth:
                    token = self._fresh_oauth_access_token(smtp_oauth, owner=owner)
                    auth_blob = base64.b64encode(
                        self._xoauth2_payload(smtp_username, token)
                    ).decode("ascii")
                    code, _ = smtp.docmd("AUTH", "XOAUTH2 " + auth_blob)
                    if int(code) != 235:
                        raise ValueError("SMTP OAuth authentication rejected")
                else:
                    smtp.login(smtp_username, str(config["smtp_password"]))
        except Exception:  # noqa: BLE001 - provider errors may contain credentials
            raise ValueError(
                "SMTP login failed. Check the account, credentials, and outgoing server."
            ) from None
        return {
            "verified": True,
            "imap": "authenticated",
            "smtp": "authenticated",
            "checked_at": utc_now(),
        }

    def upsert_contact(
        self,
        name: str,
        *,
        project: str = "default",
        owner: str = "local",
        handles: dict[str, str] | None = None,
        notes: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        contact_id = stable_id(
            "contact", project, owner, name, json.dumps(handles or {}, sort_keys=True)
        )
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO contacts (
                    id, project, name, handles_json, notes, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM contacts WHERE id = ?), ?), ?)
                """,
                (
                    contact_id,
                    project,
                    name.strip() or "Unknown",
                    json.dumps(handles or {}, sort_keys=True),
                    notes,
                    json.dumps(metadata or {}, sort_keys=True),
                    contact_id,
                    now,
                    now,
                ),
            )
            connection.execute(
                "UPDATE contacts SET owner = ? WHERE id = ?",
                (owner or "local", contact_id),
            )
        return self.get_contact(contact_id) or {}

    def get_contact(self, contact_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM contacts WHERE id = ?", (contact_id,)
            ).fetchone()
        return contact_row(row) if row else None

    def contacts(
        self, *, project: str = "default", query: str = "", owner: str = ""
    ) -> list[dict[str, Any]]:
        pattern = f"%{like_escape(query, lowercase=True)}%"
        clauses = [
            "project = ?",
            "(? = '%%' OR lower(name) LIKE ? ESCAPE '!' OR lower(handles_json) LIKE ? ESCAPE '!')",
        ]
        params: list[Any] = [project, pattern, pattern, pattern]
        if owner:
            clauses.append("owner = ?")
            params.append(owner)
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM contacts WHERE {' AND '.join(clauses)} ORDER BY name",
                tuple(params),
            ).fetchall()
        return [contact_row(row) for row in rows]

    def ingest_attachment(
        self,
        *,
        filename: str,
        content: bytes,
        project: str = "default",
        owner: str = "local",
        message_id: str = "",
        content_type: str = "application/octet-stream",
        metadata: dict[str, Any] | None = None,
        create_document: bool = True,
    ) -> dict[str, Any]:
        filename = (
            Path(str(filename or "attachment.bin").replace("\\", "/")).name
            or "attachment.bin"
        )
        project = project or "default"
        owner = owner or "local"
        digest = sha256_hex(content)
        attachment_id = stable_id(
            "attachment", project, owner, message_id, filename, digest
        )
        folders = [stable_id("attachment-scope", value) for value in (project, owner)]
        media_dir = (
            self.store.data_dir / "communication_attachments" / folders[0] / folders[1]
        )
        if not is_within(media_dir, self.store.data_dir):
            raise ValueError("Attachment storage is outside the local data directory.")
        media_dir.mkdir(parents=True, exist_ok=True)
        stored_name = safe_filename(filename, fallback="attachment.bin", max_tail=140)
        local_path = media_dir / f"{attachment_id}-{stored_name}"
        atomic_write_bytes(local_path, content)
        document_id = ""
        extracted_text = _attachment_text(filename, content)
        if create_document and extracted_text.strip():
            try:
                from openagent.domain.knowledge.knowledge import KnowledgeEngine

                document = KnowledgeEngine(self.store).ingest_text(
                    title=filename,
                    content=extracted_text,
                    project=project,
                    owner=owner,
                    source="communication-attachment",
                    source_path=str(local_path),
                    metadata={"message_id": message_id, "attachment_id": attachment_id},
                )
                document_id = str(document.get("id", ""))
            except Exception:
                document_id = ""
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO communication_attachments (
                    id, project, owner, message_id, filename, content_type, size_bytes,
                    sha256, local_path, document_id, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attachment_id,
                    project,
                    owner,
                    message_id,
                    filename,
                    content_type,
                    len(content),
                    digest,
                    str(local_path),
                    document_id,
                    json.dumps(metadata or {}, sort_keys=True),
                    created_at,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="communication",
                action="attachment.ingest",
                resource=f"attachment:{attachment_id}",
                project=project,
                metadata={
                    "message_id": message_id,
                    "filename": filename,
                    "document_id": document_id,
                },
            )
        )
        return {
            "id": attachment_id,
            "project": project,
            "owner": owner,
            "message_id": message_id,
            "filename": filename,
            "content_type": content_type,
            "size_bytes": len(content),
            "sha256": digest,
            "local_path": str(local_path),
            "document_id": document_id,
            "created_at": created_at,
            "privacy_boundary": "Attachment bytes are stored under the local OpenAgent data directory.",
        }

    def attachments(
        self, *, project: str = "default", owner: str = "", limit: int = 50
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        args: list[Any] = [project or "default"]
        if owner:
            clauses.append("owner = ?")
            args.append(owner)
        args.append(max(1, min(limit, 200)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM communication_attachments WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
                tuple(args),
            ).fetchall()
        return [attachment_row(row) for row in rows]

    def import_message(
        self,
        *,
        platform: str,
        sender: str,
        body: str,
        project: str = "default",
        owner: str = "local",
        recipients: list[str] | None = None,
        subject: str = "",
        thread_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body = body.strip()
        if not body:
            raise ValueError("Message body is required.")
        owner = owner or "local"
        thread_id = thread_id or stable_id(
            "thread", project, owner, platform, sender, subject
        )
        provider_uid = (
            str((metadata or {}).get("provider_uid") or "")
            if (metadata or {}).get("uid_validity")
            else ""
        )
        account_identity = str((metadata or {}).get("provider_account") or "")
        uid_parts = [
            str((metadata or {}).get("mailbox") or ""),
            str((metadata or {}).get("uid_validity") or ""),
            provider_uid,
        ]
        if account_identity:
            uid_parts.insert(0, account_identity)
        message_id = (
            stable_id("message", project, owner, platform, *uid_parts)
            if provider_uid
            else stable_id(
                "message", project, owner, platform, thread_id, body, utc_now()
            )
        )
        summary = summarize(body)
        follow_up = bool(FOLLOW_UP_RE.search(body))
        priority = (
            "high"
            if any(word in body.lower() for word in ["urgent", "asap", "deadline"])
            else "normal"
        )
        created_at = utc_now()
        with self.store.session() as connection:
            if provider_uid:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    "SELECT * FROM inbox_messages WHERE id = ?", (message_id,)
                ).fetchone()
                if existing is not None:
                    return message_row(existing)
            connection.execute(
                """
                INSERT INTO inbox_messages (
                    id, project, platform, thread_id, sender, recipients_json,
                    subject, body, summary, priority, follow_up, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    project,
                    platform,
                    thread_id,
                    sender,
                    json.dumps(recipients or []),
                    subject,
                    body,
                    summary,
                    priority,
                    1 if follow_up else 0,
                    json.dumps(metadata or {}, sort_keys=True),
                    created_at,
                ),
            )
            connection.execute(
                "UPDATE inbox_messages SET owner = ? WHERE id = ?", (owner, message_id)
            )
        # A new message must not replace the notes already saved on this contact.
        sender_contact_id = stable_id(
            "contact",
            project,
            owner,
            sender,
            json.dumps({platform: sender}, sort_keys=True),
        )
        if self.get_contact(sender_contact_id) is None:
            self.upsert_contact(
                sender, project=project, owner=owner, handles={platform: sender}
            )
        self.store.add_event(
            ContextEvent(
                title=f"{platform} message: {subject or sender}",
                content=body,
                type="communication",
                source=f"communication:{platform}",
                project=project,
                metadata={
                    "message_id": message_id,
                    "follow_up": follow_up,
                    "owner": owner,
                },
            )
        )
        return self.get_message(message_id) or {}

    def get_message(self, message_id: str, *, owner: str = "") -> dict[str, Any] | None:
        with self.store.session() as connection:
            if owner:
                row = connection.execute(
                    "SELECT * FROM inbox_messages WHERE id = ? AND owner = ?",
                    (message_id, owner),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT * FROM inbox_messages WHERE id = ?", (message_id,)
                ).fetchone()
        return message_row(row) if row else None

    def update_message(
        self,
        message_id: str,
        *,
        project: str = "default",
        owner: str = "",
        subject: str,
        sender: str,
        body: str,
    ) -> dict[str, Any]:
        message_id = str(message_id or "").strip()
        project = str(project or "default").strip() or "default"
        subject = str(subject or "").strip()
        sender = str(sender or "").strip()
        body = str(body or "").strip()
        if not message_id:
            raise ValueError("A message ID is required.")
        if not subject or not sender or not body:
            raise ValueError("Subject, sender and message body are required.")
        with self.store.session() as connection:
            params: list[Any] = [message_id, project]
            owner_clause = ""
            if owner:
                owner_clause = " AND owner = ?"
                params.append(owner)
            current_row = connection.execute(
                f"SELECT * FROM inbox_messages WHERE id = ? AND project = ?{owner_clause}",
                tuple(params),
            ).fetchone()
            if current_row is None:
                raise CommunicationMessageNotFoundError(
                    "Message not found in this project."
                )
            current = message_row(current_row)
            connection.execute(
                f"UPDATE inbox_messages SET subject = ?, sender = ?, body = ?, summary = ? WHERE id = ? AND project = ?{owner_clause}",
                [
                    subject,
                    sender,
                    body,
                    body[:240],
                    message_id,
                    project,
                    *([owner] if owner else []),
                ],
            )
            event_rows = connection.execute(
                "SELECT id, metadata_json FROM events WHERE project = ? AND type = 'communication' AND source = ?",
                (project, f"communication:{current.get('platform', 'email')}"),
            ).fetchall()
            for event in event_rows:
                try:
                    metadata = json.loads(str(event["metadata_json"] or "{}"))
                except (TypeError, ValueError):
                    continue
                if (
                    not isinstance(metadata, dict)
                    or str(metadata.get("message_id", "")) != message_id
                ):
                    continue
                event_owner = str(metadata.get("owner", ""))
                if owner and event_owner and event_owner != owner:
                    continue
                connection.execute(
                    "UPDATE events SET title = ?, content = ? WHERE id = ? AND project = ?",
                    (
                        f"{current.get('platform', 'email')} message: {subject}",
                        body,
                        str(event["id"]),
                        project,
                    ),
                )
        updated = self.get_message(message_id, owner=owner) or {}
        self.store.add_audit_event(
            AuditEvent(
                actor="communication",
                action="message.update",
                resource=f"message:{message_id}",
                project=project,
                metadata={
                    "owner": owner or str(current.get("owner", "")),
                    "fields": ["subject", "sender", "body"],
                },
            )
        )
        return updated

    def inbox(
        self,
        *,
        project: str = "default",
        query: str = "",
        follow_up: bool | None = None,
        owner: str = "",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        pattern = f"%{like_escape(query, lowercase=True)}%"
        clauses = [
            "project = ?",
            "(? = '%%' OR lower(subject) LIKE ? ESCAPE '!' OR lower(body) LIKE ? ESCAPE '!' OR lower(sender) LIKE ? ESCAPE '!')",
        ]
        params: list[Any] = [project, pattern, pattern, pattern, pattern]
        if follow_up is not None:
            clauses.append("follow_up = ?")
            params.append(1 if follow_up else 0)
        if owner:
            clauses.append("owner = ?")
            params.append(owner)
        params.append(max(1, min(limit, 200)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM inbox_messages WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [message_row(row) for row in rows]

    def delete_message(
        self,
        message_id: str,
        *,
        project: str | None = None,
        owner: str = "",
    ) -> dict[str, Any]:
        """Permanently delete a message.  The row is hard-deleted from inbox_messages."""
        message_id = str(message_id or "").strip()
        clean_project = str(project or "").strip() or None
        if not message_id:
            raise ValueError("A message ID is required.")
        clauses = ["id = ?"]
        lookup_params: list[Any] = [message_id]
        if clean_project is not None:
            clauses.append("project = ?")
            lookup_params.append(clean_project)
        if owner:
            clauses.append("owner = ?")
            lookup_params.append(owner)
        where_clause = " AND ".join(clauses)
        with self.store.session() as connection:
            row = connection.execute(
                f"SELECT * FROM inbox_messages WHERE {where_clause}",
                tuple(lookup_params),
            ).fetchone()
            if row is None:
                raise CommunicationMessageNotFoundError(
                    "Message not found in this project."
                )
            snapshot = message_row(row)
            connection.execute(
                f"DELETE FROM inbox_messages WHERE {where_clause}", tuple(lookup_params)
            )
        self.store.add_audit_event(
            AuditEvent(
                actor=owner or "local",
                action="communication.message.deleted",
                resource=message_id,
                project=clean_project or "default",
                metadata={
                    "subject": snapshot.get("subject", ""),
                    "folder": snapshot.get("folder", ""),
                },
            )
        )
        return {
            "deleted": True,
            "message_id": message_id,
            "subject": snapshot.get("subject", ""),
        }

    def trash_provider_message(
        self,
        message_id: str,
        *,
        project: str = "default",
        owner: str = "",
        allow_external: bool = False,
    ) -> dict[str, Any]:
        """Move a synced IMAP message to the provider's Trash using its stable UID."""
        if not allow_external:
            raise ValueError(
                "Explicit approval is required to change the external mailbox."
            )
        owner = (owner or "local").strip() or "local"
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM inbox_messages WHERE id = ? AND project = ? AND owner = ?",
                (message_id, project, owner or "local"),
            ).fetchone()
        if row is None:
            raise CommunicationMessageNotFoundError(
                "Message not found in this project."
            )
        message = message_row(row)
        metadata = message["metadata"]
        uid = str(metadata.get("provider_uid") or "")
        expected_validity = str(metadata.get("uid_validity") or "")
        mailbox = str(metadata.get("mailbox") or "")
        if (
            metadata.get("provider") != "imap"
            or not uid.isascii()
            or not uid.isdigit()
            or not expected_validity
            or not mailbox
        ):
            raise ValueError(
                "This message has no verified IMAP UID; only the local copy can be deleted."
            )
        config = self.connector_config("email", owner or "local")
        host = str(config.get("imap_host") or "").strip()
        username = str(
            config.get("imap_username") or config.get("username") or ""
        ).strip()
        if not host or not username:
            raise ValueError(
                "Configure the email account before changing provider mail."
            )
        _refuse_cleartext_login(
            host, ssl=bool(config.get("imap_ssl", True)), what="IMAP"
        )
        account_id = str(
            config.get("imap_oauth_account_id") or config.get("oauth_account_id") or ""
        ).strip()
        port = int(
            config.get("imap_port") or (993 if config.get("imap_ssl", True) else 143)
        )
        if metadata.get("provider_account") != _imap_account_identity(
            host, port, username, account_id
        ):
            raise ValueError(
                "The mail account changed or was not identified; sync again before deleting."
            )
        provider = str(config.get("provider") or "").strip().lower()
        if not provider or provider == "generic":
            provider = {
                "imap.gmail.com": "google",
                "outlook.office365.com": "microsoft",
            }.get(host.lower(), "generic")
        policy = (
            self.mailbox_policy(account_id=account_id, owner=owner)
            if account_id
            else self.mailbox_policy(provider=provider)
        )
        trash = str(
            policy.get("mailboxes", {}).get("trash")
            or config.get("imap_trash_mailbox")
            or "Trash"
        )
        try:
            client_cls = (
                imaplib.IMAP4_SSL if config.get("imap_ssl", True) else imaplib.IMAP4
            )
            tls_kwargs: dict[str, Any] = (
                {"ssl_context": _trusted_context()}
                if config.get("imap_ssl", True)
                else {}
            )
            with client_cls(
                host,
                port,
                timeout=int(config.get("timeout_seconds") or 20),
                **tls_kwargs,
            ) as imap:
                if account_id:
                    imap.authenticate(
                        "XOAUTH2",
                        lambda _: self._xoauth2_payload(
                            username,
                            self._fresh_oauth_access_token(account_id, owner=owner),
                        ),
                    )
                else:
                    imap.login(
                        username,
                        str(
                            config.get("imap_password") or config.get("password") or ""
                        ),
                    )
                status, _ = imap.select(_imap_mailbox(mailbox))
                if status != "OK":
                    raise ValueError("IMAP mailbox could not be selected.")
                _, response = imap.response("UIDVALIDITY")
                current_validity = str(
                    response[0].decode("ascii", "replace")
                    if response and isinstance(response[0], bytes)
                    else response[0]
                    if response
                    else ""
                )
                if current_validity != expected_validity:
                    raise ValueError(
                        "Mailbox identity changed; sync again before deleting this message."
                    )
                status, _ = imap.uid("MOVE", uid, _imap_mailbox(trash))
                if status != "OK":
                    raise ValueError("IMAP server did not move this message to Trash.")
        except Exception:  # noqa: BLE001 - provider diagnostics may expose secrets
            raise ValueError(
                "Provider trash failed. Check the mail account and try again."
            ) from None
        self.mutate_message(message_id, project=project, owner=owner, folder="trash")
        return {"message_id": message_id, "folder": "trash", "provider_moved": True}

    def mutate_message(
        self,
        message_id: str,
        *,
        project: str | None = None,
        owner: str = "",
        folder: str | None = None,
        read: bool | None = None,
        answered: bool | None = None,
        spam: bool | None = None,
        archived: bool | None = None,
    ) -> dict[str, Any]:
        message_id = str(message_id or "").strip()
        clean_project = str(project or "").strip() or None
        if not message_id:
            raise ValueError("A message ID is required.")
        updates: dict[str, Any] = {}
        if folder is not None:
            clean_folder = folder.strip().lower()
            if clean_folder not in {
                "inbox",
                "archive",
                "sent",
                "trash",
                "spam",
                "custom",
            }:
                raise ValueError("Unsupported mailbox folder.")
            updates["folder"] = clean_folder
        for key, value in (
            ("read", read),
            ("answered", answered),
            ("spam", spam),
            ("archived", archived),
        ):
            if value is not None:
                updates[key] = 1 if value else 0
        if spam:
            updates["folder"] = "spam"
        elif archived:
            updates["folder"] = "archive"
        clauses = ["id = ?"]
        lookup_params: list[Any] = [message_id]
        if clean_project is not None:
            clauses.append("project = ?")
            lookup_params.append(clean_project)
        if owner:
            clauses.append("owner = ?")
            lookup_params.append(owner)
        where_clause = " AND ".join(clauses)
        with self.store.session() as connection:
            current_row = connection.execute(
                f"SELECT * FROM inbox_messages WHERE {where_clause}",
                tuple(lookup_params),
            ).fetchone()
            if current_row is None:
                raise CommunicationMessageNotFoundError(
                    "Message not found in this project."
                )
            current = message_row(current_row)
            if updates:
                connection.execute(
                    f"UPDATE inbox_messages SET {', '.join(f'{key} = ?' for key in updates)} WHERE {where_clause}",
                    [*updates.values(), *lookup_params],
                )
            updated_row = connection.execute(
                f"SELECT * FROM inbox_messages WHERE {where_clause}",
                tuple(lookup_params),
            ).fetchone()
        result = message_row(updated_row) if updated_row else {}
        self.store.add_audit_event(
            AuditEvent(
                actor="communication",
                action="message.mutate",
                resource=f"message:{message_id}",
                project=current["project"],
                metadata={"owner": current["owner"], "updates": updates},
            )
        )
        return result

    def pending_approvals(
        self, *, project: str = "default", owner: str = "", limit: int = 100
    ) -> list[dict[str, Any]]:
        return self._list_send_approvals(
            project=project, owner=owner, limit=limit, statuses=("pending",)
        )

    def send_approvals(
        self, *, project: str = "default", owner: str = "", limit: int = 100
    ) -> list[dict[str, Any]]:
        """Return review states the owner needs to render the draft send workflow."""
        return self._list_send_approvals(
            project=project,
            owner=owner,
            limit=limit,
            statuses=("pending", "approved", "rejected"),
        )

    def _list_send_approvals(
        self,
        *,
        project: str,
        owner: str,
        limit: int,
        statuses: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?", f"status IN ({', '.join('?' for _ in statuses)})"]
        values: list[Any] = [project]
        values.extend(statuses)
        if owner:
            clauses.append("owner = ?")
            values.append(owner)
        values.append(max(1, min(int(limit), 500)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM communication_send_approvals WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
                values,
            ).fetchall()
        return [dict(row) for row in rows]

    def schedule_draft(
        self,
        draft_id: str,
        *,
        send_at: str,
        approval_id: str = "",
        project: str = "default",
        owner: str = "local",
    ) -> dict[str, Any]:
        draft = self.get_draft(draft_id, owner=owner)
        if draft is None:
            raise ValueError(f"Unknown draft '{draft_id}'.")
        if str(draft.get("project", "default")) != project:
            raise ValueError("The draft does not belong to the selected project.")
        if not self.approval_is_approved(
            approval_id,
            owner=str(draft.get("owner", owner)),
            project=project,
            draft_id=draft_id,
        ):
            raise ValueError(
                "Scheduling requires an approved request for this exact draft and project."
            )
        parsed = parse_iso_z(send_at)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        schedule_id = uuid4().hex
        now = utc_now()
        normalized = parsed.astimezone(timezone.utc).replace(microsecond=0).isoformat()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO communication_scheduled_sends (id, project, owner, draft_id, approval_id, send_at, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    schedule_id,
                    project,
                    owner,
                    draft_id,
                    approval_id,
                    normalized,
                    now,
                    now,
                ),
            )
        return self.get_scheduled_send(schedule_id)

    def get_scheduled_send(self, schedule_id: str) -> dict[str, Any]:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM communication_scheduled_sends WHERE id = ?",
                (schedule_id,),
            ).fetchone()
        if row is None:
            raise ValueError(f"Unknown scheduled send '{schedule_id}'.")
        result = dict(row)
        result["result"] = json.loads(result.pop("result_json") or "{}")
        return result

    def scheduled_sends(
        self, *, project: str = "default", owner: str = "", limit: int = 100
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        values: list[Any] = [project]
        if owner:
            clauses.append("owner = ?")
            values.append(owner)
        values.append(max(1, min(int(limit), 500)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT id FROM communication_scheduled_sends WHERE {' AND '.join(clauses)} ORDER BY send_at LIMIT ?",
                values,
            ).fetchall()
        return [self.get_scheduled_send(row["id"]) for row in rows]

    def process_scheduled_sends(
        self, *, project: str = "default", owner: str = "", allow_external: bool = False
    ) -> dict[str, Any]:
        now = utc_now()
        clauses = ["project = ?", "status = 'scheduled'", "send_at <= ?"]
        values: list[Any] = [project, now]
        if owner:
            clauses.append("owner = ?")
            values.append(owner)
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM communication_scheduled_sends WHERE {' AND '.join(clauses)} ORDER BY send_at",
                values,
            ).fetchall()
        completed = []
        for row in rows:
            # Claim the row first so a concurrent run cannot send it a second time.
            with self.store.session() as connection:
                claimed = connection.execute(
                    "UPDATE communication_scheduled_sends SET status = 'sending', updated_at = ? "
                    "WHERE id = ? AND status = 'scheduled'",
                    (utc_now(), row["id"]),
                ).rowcount
            if claimed != 1:
                continue
            try:
                result = self.send_draft(
                    row["draft_id"],
                    approval_id=row["approval_id"],
                    owner=row["owner"],
                    allow_external=allow_external,
                )
                # Only a real external delivery counts as "sent"; a simulated
                # or queued record must not be reported as delivered.
                status = (
                    "sent"
                    if result.get("status") == "sent_external"
                    else "recorded_local"
                )
            except Exception as exc:
                result = {
                    "error": stored_error_text(
                        exc,
                        "The message could not be sent.",
                        keep=(
                            ValueError,
                            LookupError,
                            CommunicationApprovalRequired,
                            EgressError,
                        ),
                    )
                }
                status = "blocked"
            with self.store.session() as connection:
                connection.execute(
                    "UPDATE communication_scheduled_sends SET status = ?, result_json = ?, updated_at = ? WHERE id = ?",
                    (status, json.dumps(result, sort_keys=True), utc_now(), row["id"]),
                )
            completed.append(self.get_scheduled_send(row["id"]))
        return {"processed": completed, "count": len(completed)}

    def draft_reply(
        self,
        message_id: str,
        *,
        project: str = "default",
        owner: str = "local",
        instructions: str = "",
    ) -> dict[str, Any]:
        message = self.get_message(message_id, owner=owner if owner else "")
        if message is None:
            raise ValueError(f"Unknown message '{message_id}'.")
        if message.get("project") != (project or "default"):
            raise CommunicationMessageNotFoundError(
                f"Message '{message_id}' is not available in project '{project or 'default'}'."
            )
        body = (
            f"Hi {message['sender']},\n\n"
            f"Thanks for your message about {message['subject'] or 'this'}.\n"
            f"{instructions.strip() or 'I will follow up soon.'}\n\n"
            "Best,"
        )
        return self.create_draft(
            platform=message["platform"],
            recipients=[message["sender"]],
            subject=f"Re: {message['subject']}".strip(),
            body=body,
            project=project,
            message_id=message_id,
            owner=owner or message.get("owner", "local"),
        )

    def create_draft(
        self,
        *,
        platform: str,
        recipients: list[str],
        subject: str,
        body: str,
        project: str = "default",
        owner: str = "local",
        message_id: str = "",
    ) -> dict[str, Any]:
        owner = owner or "local"
        draft_id = unique_id("draft", project, owner, platform, subject, body)
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO communication_drafts (
                    id, project, platform, message_id, recipients_json, subject, body, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draft_id,
                    project,
                    platform,
                    message_id,
                    json.dumps(recipients),
                    subject,
                    body,
                    "draft",
                    now,
                    now,
                ),
            )
            connection.execute(
                "UPDATE communication_drafts SET owner = ? WHERE id = ?",
                (owner, draft_id),
            )
        return self.get_draft(draft_id) or {}

    def get_draft(self, draft_id: str, *, owner: str = "") -> dict[str, Any] | None:
        with self.store.session() as connection:
            if owner:
                row = connection.execute(
                    "SELECT * FROM communication_drafts WHERE id = ? AND owner = ?",
                    (draft_id, owner),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT * FROM communication_drafts WHERE id = ?", (draft_id,)
                ).fetchone()
        return draft_row(row) if row else None

    def list_drafts(
        self, *, project: str = "default", owner: str = "", limit: int = 100
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        values: list[Any] = [project]
        if owner:
            clauses.append("owner = ?")
            values.append(owner)
        values.append(max(1, min(int(limit), 500)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM communication_drafts WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC LIMIT ?",
                values,
            ).fetchall()
        return [draft_row(row) for row in rows]

    def list_sent_messages(
        self, *, project: str = "default", owner: str = "", limit: int = 100
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        values: list[Any] = [project]
        if owner:
            clauses.append("owner = ?")
            values.append(owner)
        values.append(max(1, min(int(limit), 500)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM sent_messages WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
                values,
            ).fetchall()
        return [sent_message_row(row) for row in rows]

    def delete_sent_message(
        self, message_id: str, *, project: str = "default", owner: str = ""
    ) -> dict[str, Any]:
        """Remove a local Sent record; this cannot recall provider-delivered mail."""
        message_id = str(message_id or "").strip()
        if not message_id:
            raise ValueError("A sent message ID is required.")
        clauses = ["id = ?", "project = ?"]
        params: list[Any] = [message_id, project]
        if owner:
            clauses.append("owner = ?")
            params.append(owner)
        where = " AND ".join(clauses)
        with self.store.session() as connection:
            row = connection.execute(
                f"SELECT id FROM sent_messages WHERE {where}", tuple(params)
            ).fetchone()
            if row is None:
                raise CommunicationMessageNotFoundError(
                    "Sent message not found in this project."
                )
            connection.execute(
                f"DELETE FROM sent_messages WHERE {where}", tuple(params)
            )
        self.store.add_audit_event(
            AuditEvent(
                actor=owner or "local",
                action="communication.sent.deleted",
                resource=message_id,
                project=project,
            )
        )
        return {"deleted": True, "message_id": message_id}

    def request_send_approval(
        self,
        draft_id: str,
        *,
        project: str = "default",
        owner: str = "local",
        reason: str = "",
    ) -> dict[str, Any]:
        if self.get_draft(draft_id, owner=owner if owner else "") is None:
            raise ValueError(f"Unknown draft '{draft_id}'.")
        approval_id = unique_id("communication-approval", project, owner, draft_id)
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO communication_send_approvals (
                    id, project, draft_id, reason, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    approval_id,
                    project,
                    draft_id,
                    reason or "Approve communication send.",
                    "pending",
                    created_at,
                ),
            )
            connection.execute(
                "UPDATE communication_send_approvals SET owner = ? WHERE id = ?",
                (owner or "local", approval_id),
            )
        return {
            "id": approval_id,
            "project": project,
            "owner": owner or "local",
            "draft_id": draft_id,
            "status": "pending",
            "created_at": created_at,
        }

    def resolve_send_approval(
        self, approval_id: str, *, approved: bool, owner: str = ""
    ) -> dict[str, Any]:
        status = "approved" if approved else "rejected"
        resolved_at = utc_now()
        with self.store.session() as connection:
            if owner:
                connection.execute(
                    "UPDATE communication_send_approvals SET status = ?, resolved_at = ? WHERE id = ? AND owner = ?",
                    (status, resolved_at, approval_id, owner),
                )
                row = connection.execute(
                    "SELECT * FROM communication_send_approvals WHERE id = ? AND owner = ?",
                    (approval_id, owner),
                ).fetchone()
            else:
                connection.execute(
                    "UPDATE communication_send_approvals SET status = ?, resolved_at = ? WHERE id = ?",
                    (status, resolved_at, approval_id),
                )
                row = connection.execute(
                    "SELECT * FROM communication_send_approvals WHERE id = ?",
                    (approval_id,),
                ).fetchone()
        if row is None:
            raise ValueError(f"Unknown approval '{approval_id}'.")
        return approval_row(row)

    def send_draft(
        self,
        draft_id: str,
        *,
        approval_id: str | None = None,
        allow_external: bool = False,
        owner: str = "",
    ) -> dict[str, Any]:
        draft = self.get_draft(draft_id, owner=owner)
        if draft is None:
            raise ValueError(f"Unknown draft '{draft_id}'.")
        if not self.approval_is_approved(
            approval_id,
            owner=draft["owner"],
            project=draft["project"],
            draft_id=draft_id,
        ):
            approval = self.request_send_approval(
                draft_id, project=draft["project"], owner=draft["owner"]
            )
            raise CommunicationApprovalRequired(json.dumps(approval, sort_keys=True))
        if not (allow_external and draft["platform"] == "email"):
            status = "queued_external" if allow_external else "simulated_local"
            return self._record_sent_draft(
                draft, approval_id, status, {"allow_external": allow_external}
            )
        key = (str(self.store.data_dir), draft_id)
        with _SENDING_LOCK:
            if key in _SENDING_DRAFTS:
                raise ValueError("This draft is already being sent.")
            _SENDING_DRAFTS.add(key)
        try:
            with self.store.session() as connection:
                delivered = connection.execute(
                    "SELECT 1 FROM sent_messages WHERE draft_id = ? AND status = 'sent_external' LIMIT 1",
                    (draft_id,),
                ).fetchone()
            if delivered is not None:
                raise ValueError(
                    "This draft was already sent; create a new draft to send it again."
                )
            provider_metadata = self._send_email_via_smtp(
                draft, owner=str(draft.get("owner") or "local")
            )
            return self._record_sent_draft(
                draft, approval_id, "sent_external", provider_metadata
            )
        finally:
            with _SENDING_LOCK:
                _SENDING_DRAFTS.discard(key)

    def _record_sent_draft(
        self,
        draft: dict[str, Any],
        approval_id: str | None,
        status: str,
        provider_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        draft_id = draft["id"]
        sent_id = unique_id("sent", draft_id)
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO sent_messages (
                    id, project, draft_id, platform, recipients_json, subject, body, status, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sent_id,
                    draft["project"],
                    draft_id,
                    draft["platform"],
                    json.dumps(draft["recipients"]),
                    draft["subject"],
                    draft["body"],
                    status,
                    json.dumps(provider_metadata, sort_keys=True),
                    created_at,
                ),
            )
            connection.execute(
                "UPDATE sent_messages SET owner = ? WHERE id = ?",
                (draft["owner"], sent_id),
            )
            connection.execute(
                "UPDATE communication_drafts SET status = ?, updated_at = ? WHERE id = ?",
                (
                    "sent" if status == "sent_external" else "recorded_local",
                    created_at,
                    draft_id,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="communication",
                action="message.send",
                resource=f"draft:{draft_id}",
                project=draft["project"],
                status=status,
                metadata={"platform": draft["platform"], "approval_id": approval_id},
            )
        )
        return {
            "id": sent_id,
            "project": draft["project"],
            "draft_id": draft_id,
            "platform": draft["platform"],
            "status": status,
            "created_at": created_at,
        }

    def send_message(
        self,
        message_id: str,
        *,
        project: str = "default",
        owner: str = "",
        recipients: list[str] | None = None,
        subject: str | None = None,
        body: str | None = None,
    ) -> dict[str, Any]:
        """Send a message with specified recipients, subject, and body.

        Validates required fields and creates a sent_messages record. This path
        never contacts a mail server, so the record is marked ``recorded_local``
        and ``delivered`` is False; use send_draft for real delivery.
        """
        message_id = str(message_id or "").strip()
        if not message_id:
            raise ValueError("message_id is required.")
        if not recipients:
            raise ValueError("Recipients are required.")
        if not subject:
            raise ValueError("subject is required.")
        if not body:
            raise ValueError("body is required.")

        # Get the original message from inbox
        original = self.get_message(message_id, owner=owner)
        if original is None:
            raise CommunicationMessageNotFoundError(
                f"Message '{message_id}' not found."
            )
        if original["project"] != project:
            raise CommunicationMessageNotFoundError(
                f"Message '{message_id}' not in project '{project}'."
            )

        # Create a sent message record
        sent_id = unique_id("sent", message_id)
        created_at = utc_now()
        platform = original.get("platform", "email")

        with self.store.session() as connection:
            # Insert into sent_messages
            connection.execute(
                """
                INSERT INTO sent_messages (
                    id, project, owner, draft_id, platform, recipients_json, subject, body, status, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sent_id,
                    project,
                    owner or original.get("owner", "local"),
                    message_id,
                    platform,
                    json.dumps(recipients),
                    subject,
                    body,
                    "recorded_local",
                    json.dumps(
                        {
                            "sent_at": created_at,
                            "source": "direct_send",
                            "delivered": False,
                        }
                    ),
                    created_at,
                ),
            )

        self.store.add_audit_event(
            AuditEvent(
                actor=owner or "local",
                action="message.send",
                resource=f"message:{message_id}",
                project=project,
                status="recorded_local",
                metadata={
                    "recipients_count": len(recipients),
                    "sent_id": sent_id,
                    "delivered": False,
                },
            )
        )

        return {
            "id": sent_id,
            "message_id": message_id,
            "project": project,
            "platform": platform,
            "recipients": recipients,
            "subject": subject,
            "status": "recorded_local",
            "delivered": False,
            "sent_at": created_at,
        }

    def _send_email_via_smtp(
        self, draft: dict[str, Any], owner: str = ""
    ) -> dict[str, Any]:
        owner = (owner or str(draft.get("owner") or "local")).strip() or "local"
        config = self.connector_config("email", owner)
        host = str(config.get("smtp_host", "")).strip()
        if not host:
            raise ValueError("email connector requires smtp_host for external send")
        _refuse_cleartext_login(
            host,
            ssl=bool(config.get("smtp_ssl", True)),
            starttls=bool(config.get("smtp_starttls", True)),
            what="SMTP",
        )
        port = int(
            config.get("smtp_port") or (465 if config.get("smtp_ssl", True) else 587)
        )
        username = str(
            config.get("smtp_username") or config.get("username") or ""
        ).strip()
        password = str(config.get("smtp_password") or config.get("password") or "")
        sender = str(config.get("smtp_from") or config.get("from") or username).strip()
        if not sender:
            raise ValueError(
                "email connector requires smtp_from or username for external send"
            )
        oauth_account_id = str(
            config.get("smtp_oauth_account_id") or config.get("oauth_account_id") or ""
        ).strip()
        message = EmailMessage()
        message["From"] = sender
        message["To"] = ", ".join(draft["recipients"])
        message["Subject"] = draft["subject"]
        message.set_content(draft["body"])
        timeout = int(config.get("timeout_seconds") or 20)
        use_ssl = bool(config.get("smtp_ssl", True))
        try:
            client_cls = smtplib.SMTP_SSL if use_ssl else smtplib.SMTP
            tls_context = _trusted_context()
            client_kwargs: dict[str, Any] = {"timeout": timeout}
            if use_ssl:
                client_kwargs["context"] = tls_context
            with client_cls(host, port, **client_kwargs) as smtp:
                if not use_ssl and config.get("smtp_starttls", True):
                    smtp.starttls(context=tls_context)
                if oauth_account_id:
                    token = self._fresh_oauth_access_token(
                        oauth_account_id, owner=draft.get("owner", "")
                    )
                    auth_blob = base64.b64encode(
                        self._xoauth2_payload(username or sender, token)
                    ).decode("ascii")
                    code, response = smtp.docmd("AUTH", "XOAUTH2 " + auth_blob)
                    if int(code) != 235:
                        raise ValueError(f"SMTP XOAUTH2 rejected: {response!r}")
                elif username or password:
                    smtp.login(username, password)
                smtp.send_message(message)
        except Exception as exc:  # noqa: BLE001 - converted into provider send failure
            raise ValueError(f"SMTP send failed: {exc}") from exc
        return {
            "allow_external": True,
            "provider": "smtp",
            "host": host,
            "port": port,
            "recipients": len(draft["recipients"]),
        }

    def approval_is_approved(
        self,
        approval_id: str | None,
        *,
        owner: str = "",
        project: str | None = None,
        draft_id: str | None = None,
    ) -> bool:
        if not approval_id:
            return False
        clauses = ["id = ?", "status = 'approved'"]
        values: list[Any] = [approval_id]
        if owner:
            clauses.append("owner = ?")
            values.append(owner)
        if project is not None:
            clauses.append("project = ?")
            values.append(project)
        if draft_id is not None:
            clauses.append("draft_id = ?")
            values.append(draft_id)
        with self.store.session() as connection:
            row = connection.execute(
                f"SELECT 1 FROM communication_send_approvals WHERE {' AND '.join(clauses)}",
                values,
            ).fetchone()
        return row is not None

    def add_calendar_event(
        self,
        *,
        title: str,
        starts_at: str,
        ends_at: str,
        project: str = "default",
        owner: str = "local",
        calendar_id: str = "local",
        attendees: list[str] | None = None,
        source: str = "local",
    ) -> dict[str, Any]:
        owner = owner or "local"
        event_id = stable_id(
            "calendar", project, owner, calendar_id, title, starts_at, ends_at
        )
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO communication_calendar_events (
                    id, project, calendar_id, title, starts_at, ends_at, attendees_json, source, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    project,
                    calendar_id,
                    title,
                    starts_at,
                    ends_at,
                    json.dumps(attendees or []),
                    source,
                    "{}",
                    created_at,
                ),
            )
            connection.execute(
                "UPDATE communication_calendar_events SET owner = ? WHERE id = ?",
                (owner, event_id),
            )
        return {
            "id": event_id,
            "project": project,
            "calendar_id": calendar_id,
            "title": title,
            "starts_at": starts_at,
            "ends_at": ends_at,
            "attendees": attendees or [],
            "source": source,
            "created_at": created_at,
        }

    def calendar(
        self, *, project: str = "default", owner: str = ""
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        args: list[Any] = [project]
        if owner:
            clauses.append("owner = ?")
            args.append(owner)
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM communication_calendar_events WHERE {' AND '.join(clauses)} ORDER BY starts_at",
                tuple(args),
            ).fetchall()
        return [calendar_row(row) for row in rows]

    def analytics(self, *, project: str = "default", owner: str = "") -> dict[str, Any]:
        messages = self.inbox(project=project, owner=owner, limit=200)
        by_platform = Counter(message["platform"] for message in messages)
        return {
            "project": project,
            "messages": len(messages),
            "unread": sum(1 for message in messages if not message["read"]),
            "follow_ups": sum(1 for message in messages if message["follow_up"]),
            "by_platform": dict(by_platform),
        }

    def sync_connector(
        self,
        platform: str,
        *,
        project: str = "default",
        owner: str = "local",
        payload: dict[str, Any] | None = None,
        allow_external: bool = False,
    ) -> dict[str, Any]:
        """Run a local provider-payload sync worker for a configured connector."""

        platform = platform.strip().lower()
        connector = next(
            (
                item
                for item in self.connectors(owner or "local")
                if item["id"] == platform
            ),
            None,
        )
        if connector is None:
            raise ValueError(f"Unknown connector '{platform}'.")
        project = project.strip() or "default"
        owner = owner or "local"
        payload = payload or {}
        started_at = utc_now()
        run_id = stable_id(
            "communication-sync", project, platform, started_at, uuid4().hex
        )
        imported_messages = 0
        imported_contacts = 0
        imported_calendar_events = 0
        status = "completed"
        error = ""
        try:
            if platform == "email" and allow_external and not payload:
                email_counts = self._poll_email_provider(
                    project=project, owner=owner, run_id=run_id
                )
                imported_messages += email_counts["imported_messages"]
                imported_contacts += email_counts["imported_contacts"]
            for contact in (
                payload.get("contacts", [])
                if isinstance(payload.get("contacts"), list)
                else []
            ):
                if isinstance(contact, dict):
                    self.upsert_contact(
                        str(contact.get("name", "")).strip()
                        or str(contact.get("handle", "")).strip()
                        or "Unknown",
                        project=project,
                        owner=owner,
                        handles=contact.get("handles")
                        if isinstance(contact.get("handles"), dict)
                        else {},
                        notes=str(contact.get("notes", "")),
                        metadata={
                            "sync_run_id": run_id,
                            **(
                                contact.get("metadata")
                                if isinstance(contact.get("metadata"), dict)
                                else {}
                            ),
                        },
                    )
                    imported_contacts += 1
            for message in (
                payload.get("messages", [])
                if isinstance(payload.get("messages"), list)
                else []
            ):
                if isinstance(message, dict):
                    self.import_message(
                        platform=platform,
                        sender=str(message.get("sender", "")).strip() or "unknown",
                        recipients=[str(item) for item in message.get("recipients", [])]
                        if isinstance(message.get("recipients"), list)
                        else [],
                        subject=str(message.get("subject", "")),
                        body=str(message.get("body", "")),
                        project=project,
                        owner=owner,
                        thread_id=str(message.get("thread_id", "")),
                        metadata={
                            "sync_run_id": run_id,
                            **(
                                message.get("metadata")
                                if isinstance(message.get("metadata"), dict)
                                else {}
                            ),
                        },
                    )
                    imported_messages += 1
            for event in (
                payload.get("calendar_events", [])
                if isinstance(payload.get("calendar_events"), list)
                else []
            ):
                if isinstance(event, dict):
                    self.add_calendar_event(
                        title=str(event.get("title", "")).strip() or "Synced event",
                        starts_at=str(event.get("starts_at", "")),
                        ends_at=str(event.get("ends_at", "")),
                        project=project,
                        owner=owner,
                        calendar_id=str(event.get("calendar_id", platform)).strip()
                        or platform,
                        attendees=[str(item) for item in event.get("attendees", [])]
                        if isinstance(event.get("attendees"), list)
                        else [],
                        source=platform,
                    )
                    imported_calendar_events += 1
        except Exception as exc:
            status = "failed"
            error = stored_error_text(
                exc,
                "The connector sync failed.",
                keep=(ValueError, LookupError, EgressError),
            )
        completed_at = utc_now()
        metadata = {
            "connector_enabled": connector["enabled"],
            "capabilities": connector["capabilities"],
            "privacy_boundary": (
                "Local sync consumes an explicit provider payload. External provider polling requires "
                "connector-specific credentials and allow_external."
            ),
        }
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO communication_sync_runs (
                    id, project, platform, status, allow_external, imported_messages,
                    imported_contacts, imported_calendar_events, error, metadata_json,
                    started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    project,
                    platform,
                    status,
                    1 if allow_external else 0,
                    imported_messages,
                    imported_contacts,
                    imported_calendar_events,
                    error,
                    json.dumps(metadata, sort_keys=True),
                    started_at,
                    completed_at,
                ),
            )
            connection.execute(
                "UPDATE communication_sync_runs SET owner = ? WHERE id = ?",
                (owner, run_id),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="communication",
                action="connector.sync",
                resource=f"connector:{platform}",
                project=project,
                status=status,
                metadata={
                    "run_id": run_id,
                    "allow_external": allow_external,
                    "imported_messages": imported_messages,
                    "imported_contacts": imported_contacts,
                    "imported_calendar_events": imported_calendar_events,
                },
            )
        )
        run = self.get_sync_run(run_id) or {}
        if status == "failed":
            raise ValueError(error)
        return run

    def _poll_email_provider(
        self, *, project: str, owner: str, run_id: str
    ) -> dict[str, int]:
        config = self.connector_config("email", owner or "local")
        host = str(config.get("imap_host", "")).strip()
        if not host:
            raise ValueError("email connector requires imap_host for external sync")
        _refuse_cleartext_login(
            host, ssl=bool(config.get("imap_ssl", True)), what="IMAP"
        )
        port = int(
            config.get("imap_port") or (993 if config.get("imap_ssl", True) else 143)
        )
        username = str(
            config.get("imap_username") or config.get("username") or ""
        ).strip()
        password = str(config.get("imap_password") or config.get("password") or "")
        oauth_account_id = str(
            config.get("imap_oauth_account_id") or config.get("oauth_account_id") or ""
        ).strip()
        if oauth_account_id:
            policy = self.mailbox_policy(account_id=oauth_account_id, owner=owner)
        else:
            policy = self.mailbox_policy(
                provider=str(config.get("provider", "generic"))
            )
        mailbox_alias = str(config.get("imap_mailbox") or "inbox").strip().lower()
        mailbox = str(
            policy.get("mailboxes", {}).get(mailbox_alias)
            or config.get("imap_mailbox")
            or "INBOX"
        )
        search_query = str(config.get("imap_search") or "ALL")
        limit = max(1, min(int(config.get("imap_limit") or 25), 100))
        timeout = int(config.get("timeout_seconds") or 20)
        imported_messages = 0
        imported_contacts = 0
        try:
            client_cls = (
                imaplib.IMAP4_SSL if config.get("imap_ssl", True) else imaplib.IMAP4
            )
            tls_kwargs: dict[str, Any] = (
                {"ssl_context": _trusted_context()}
                if config.get("imap_ssl", True)
                else {}
            )
            with client_cls(host, port, timeout=timeout, **tls_kwargs) as imap:
                if oauth_account_id:
                    token = self._fresh_oauth_access_token(
                        oauth_account_id, owner=owner
                    )
                    imap.authenticate(
                        "XOAUTH2", lambda _: self._xoauth2_payload(username, token)
                    )
                elif username or password:
                    imap.login(username, password)
                status, _ = imap.select(_imap_mailbox(mailbox))
                if status != "OK":
                    raise ValueError(f"IMAP select failed for mailbox {mailbox}")
                use_uid = callable(getattr(imap, "uid", None))
                status, data = (
                    imap.uid("SEARCH", None, search_query)
                    if use_uid
                    else imap.search(None, search_query)
                )
                if status != "OK":
                    raise ValueError(f"IMAP search failed: {search_query}")
                ids = (data[0].split() if data else [])[-limit:]
                uid_validity = ""
                if use_uid and callable(getattr(imap, "response", None)):
                    _, validity = imap.response("UIDVALIDITY")
                    uid_validity = str(
                        validity[0].decode("ascii", "replace")
                        if validity and isinstance(validity[0], bytes)
                        else validity[0]
                        if validity
                        else ""
                    )
                for message_id in ids:
                    status, fetch_data = (
                        imap.uid("FETCH", message_id, "(RFC822)")
                        if use_uid
                        else imap.fetch(message_id, "(RFC822)")
                    )
                    if status != "OK":
                        continue
                    raw = next(
                        (
                            item[1]
                            for item in fetch_data
                            if isinstance(item, tuple) and len(item) > 1
                        ),
                        b"",
                    )
                    if not raw:
                        continue
                    parsed = BytesParser(policy=email_policy).parsebytes(raw)
                    sender = str(parsed.get("From", "unknown"))
                    subject = str(parsed.get("Subject", ""))
                    body = self._email_body(parsed)
                    if not body:
                        body = "(empty email body)"
                    imported = self.import_message(
                        platform="email",
                        sender=sender,
                        recipients=[str(item) for item in parsed.get_all("To", [])],
                        subject=subject,
                        body=body,
                        project=project,
                        owner=owner,
                        thread_id=str(parsed.get("Message-ID", "")),
                        metadata={
                            "sync_run_id": run_id,
                            "provider": "imap",
                            "mailbox": mailbox,
                            "provider_account": _imap_account_identity(
                                host, port, username, oauth_account_id
                            ),
                            **(
                                {
                                    "provider_uid": message_id.decode(
                                        "ascii", "replace"
                                    ),
                                    "uid_validity": uid_validity,
                                }
                                if use_uid
                                else {}
                            ),
                        },
                    )
                    if (
                        str(imported.get("metadata", {}).get("sync_run_id", ""))
                        == run_id
                    ):
                        imported_messages += 1
                        imported_contacts += 1
        except Exception as exc:  # noqa: BLE001 - converted into sync failure
            raise ValueError(f"IMAP sync failed: {exc}") from exc
        return {
            "imported_messages": imported_messages,
            "imported_contacts": imported_contacts,
        }

    def _email_body(self, message: EmailMessage) -> str:
        if message.is_multipart():
            for part in message.walk():
                if part.get_content_maintype() == "multipart":
                    continue
                if part.get_content_type() == "text/plain":
                    try:
                        return str(part.get_content()).strip()
                    except Exception:
                        payload = part.get_payload(decode=True) or b""
                        return payload.decode(
                            part.get_content_charset() or "utf-8", errors="replace"
                        ).strip()
            return ""
        try:
            return str(message.get_content()).strip()
        except Exception:
            payload = message.get_payload(decode=True) or b""
            return payload.decode(
                message.get_content_charset() or "utf-8", errors="replace"
            ).strip()

    def get_sync_run(self, run_id: str, *, owner: str = "") -> dict[str, Any] | None:
        with self.store.session() as connection:
            if owner:
                row = connection.execute(
                    "SELECT * FROM communication_sync_runs WHERE id = ? AND owner = ?",
                    (run_id, owner),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT * FROM communication_sync_runs WHERE id = ?", (run_id,)
                ).fetchone()
        return sync_run_row(row) if row else None

    def sync_runs(
        self,
        *,
        project: str = "default",
        platform: str = "",
        owner: str = "",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        params: list[Any] = [project]
        if platform:
            clauses.append("platform = ?")
            params.append(platform)
        if owner:
            clauses.append("owner = ?")
            params.append(owner)
        params.append(max(1, min(limit, 200)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM communication_sync_runs WHERE {' AND '.join(clauses)} ORDER BY started_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [sync_run_row(row) for row in rows]

    def sync_connector_resilient(
        self,
        platform: str,
        *,
        project: str = "default",
        owner: str = "local",
        payload: dict[str, Any] | None = None,
        allow_external: bool = False,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        """Retry-aware, dedupe-aware wrapper around sync_connector.

        sync_connector itself is left unchanged for backward compatibility
        (existing callers/tests keep their exact semantics). This wrapper
        additionally: skips messages that were already imported (matched by
        platform/thread/sender/subject/body fingerprint), retries transient
        failures up to max_attempts, and records a dead letter instead of
        raising when every attempt fails â€” so one flaky or offline connector
        cannot take down a broader sync loop.
        """
        project = (project or "default").strip() or "default"
        payload = dict(payload or {})
        duplicates_skipped = 0
        messages = payload.get("messages")
        if isinstance(messages, list):
            kept = []
            for message in messages:
                if isinstance(message, dict) and self._is_duplicate_message(
                    project, owner or "local", platform, message
                ):
                    duplicates_skipped += 1
                    continue
                kept.append(message)
            payload["messages"] = kept

        attempts = 0
        last_error = ""
        # A caller-supplied count must not keep a request retrying for ever.
        max_attempts = max(1, min(int(max_attempts), 10))
        while attempts < max_attempts:
            attempts += 1
            if attempts > 1 and isinstance(payload.get("messages"), list):
                # A failed attempt may have imported some messages already.
                payload["messages"] = [
                    message
                    for message in payload["messages"]
                    if not (
                        isinstance(message, dict)
                        and self._is_duplicate_message(
                            project, owner or "local", platform, message
                        )
                    )
                ]
            try:
                run = self.sync_connector(
                    platform,
                    project=project,
                    owner=owner,
                    payload=payload,
                    allow_external=allow_external,
                )
            except Exception as exc:  # noqa: BLE001 - any connector failure is retried, not just specific ones
                last_error = stored_error_text(exc, "The connector sync failed.")
                continue
            run = dict(run)
            run["duplicates_skipped"] = duplicates_skipped
            run["attempts"] = attempts
            return run
        dead_letter_id = self._record_dead_letter(
            project, owner or "local", platform, payload, last_error, attempts
        )
        return {
            "status": "dead_lettered",
            "platform": platform,
            "project": project,
            "attempts": attempts,
            "duplicates_skipped": duplicates_skipped,
            "error": last_error,
            "dead_letter_id": dead_letter_id,
        }

    def _is_duplicate_message(
        self, project: str, owner: str, platform: str, message: dict[str, Any]
    ) -> bool:
        # Compare in the form sync_connector and import_message store.
        platform = platform.strip().lower()
        sender = str(message.get("sender", "")).strip() or "unknown"
        subject = str(message.get("subject", ""))
        body = str(message.get("body", "")).strip()
        thread_id = str(message.get("thread_id", "")) or stable_id(
            "thread", project, owner or "local", platform, sender, subject
        )
        with self.store.session() as connection:
            row = connection.execute(
                """
                SELECT id FROM inbox_messages
                WHERE project = ? AND owner = ? AND platform = ? AND thread_id = ? AND sender = ? AND subject = ? AND body = ?
                LIMIT 1
                """,
                (project, owner or "local", platform, thread_id, sender, subject, body),
            ).fetchone()
        return row is not None

    def _record_dead_letter(
        self,
        project: str,
        owner: str,
        platform: str,
        payload: dict[str, Any],
        error: str,
        attempts: int,
    ) -> str:
        dead_letter_id = unique_id(
            "communication-dead-letter", project, owner, platform, str(attempts)
        )
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO communication_dead_letters (id, project, platform, payload_json, error, attempts, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dead_letter_id,
                    project,
                    platform,
                    json.dumps(payload, sort_keys=True),
                    error,
                    attempts,
                    utc_now(),
                ),
            )
            connection.execute(
                "UPDATE communication_dead_letters SET owner = ? WHERE id = ?",
                (owner or "local", dead_letter_id),
            )
        return dead_letter_id

    def list_dead_letters(
        self, *, project: str = "default", owner: str = "", limit: int = 50
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        args: list[Any] = [project or "default"]
        if owner:
            clauses.append("owner = ?")
            args.append(owner)
        args.append(max(1, min(limit, 200)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM communication_dead_letters WHERE {' AND '.join(clauses)} ORDER BY created_at DESC, rowid DESC LIMIT ?",
                tuple(args),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "project": r["project"],
                "owner": r["owner"],
                "platform": r["platform"],
                "payload": json.loads(r["payload_json"] or "{}"),
                "error": r["error"],
                "attempts": r["attempts"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]


def _imap_account_identity(
    host: str, port: int, username: str, oauth_account_id: str
) -> str:
    """Bind provider UIDs to the account that issued them."""
    return stable_id(
        "imap-account", host.strip().lower(), str(port), username, oauth_account_id
    )


def _imap_mailbox(name: str) -> str:
    """Quote a folder name such as "Deleted Items"; imaplib sends it unquoted."""
    if any(character in name for character in "\r\n\0"):
        raise ValueError("Invalid IMAP mailbox name.")
    if (len(name) > 1 and name[0] == name[-1] == '"') or not any(
        char in name for char in ' "\\(){'
    ):
        return name
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


def summarize(body: str) -> str:
    first_sentence = re.split(r"(?<=[.!?])\s+", body.strip())[0]
    return first_sentence[:220]


def _refuse_cleartext_login(
    host: str, *, ssl: bool, starttls: bool = False, what: str
) -> None:
    """Never send a mailbox password or token over an unencrypted connection.

    Only a loopback host (a local test server or bridge) may skip TLS.
    """
    if ssl or starttls or is_loopback_host(host, allow_localhost_names=True):
        return
    raise ValueError(
        f"{what} would send the login in clear text. Turn on SSL or STARTTLS, or use a loopback host."
    )


def _attachment_text(filename: str, content: bytes) -> str:
    lowered = filename.lower()
    if lowered.endswith(".pdf"):
        from openagent.domain.documents.text_extraction import extract_pdf_text

        return extract_pdf_text(content)
    if lowered.endswith((".txt", ".md", ".csv", ".json", ".html", ".xml", ".log")):
        return content.decode("utf-8", errors="replace")
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return ""
