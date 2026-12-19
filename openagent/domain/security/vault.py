"""Encrypted Memory Vault for local secrets and credentials.

Design goals
------------
* Zero-knowledge: the plaintext key is never stored anywhere on disk.
* New records use an authenticated AES-256-GCM envelope with a scrypt-derived
  key and a random nonce.
* Existing legacy records are decrypted only for a verified, one-way migration
  to the current envelope.
* Vault entries are tagged, searchable by tag/category, and audit-logged.
* Key rotation: export-decrypt-re-encrypt-import without plaintext touching disk.

Vault categories (built-in):
  passwords, api_keys, private_notes, certificates, tokens, secrets
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from openagent.domain.security.crypto import (
    CryptoError,
    decrypt_legacy_vault_envelope,
    decrypt_text,
    encrypt_text,
    is_current_envelope,
)
from openagent.infrastructure.persistence.models import AuditEvent, utc_now
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.hashing import sha256_hex


# Bound into every stored envelope: a data label, not a module path, so it must
# not change when this file moves.
_ENTRY_PURPOSE = "openagent.vault.entry"
# Written while a module move had rewritten the label; still readable.
_MOVED_ENTRY_PURPOSE = "openagent.domain.security.vault.entry"


def _encrypt(plaintext: str, passphrase: str) -> str:
    return json.dumps(
        encrypt_text(plaintext, passphrase, purpose=_ENTRY_PURPOSE),
        sort_keys=True,
        separators=(",", ":"),
    )


def _decrypt(encoded: str, passphrase: str) -> str:
    """Decrypt current records and legacy records retained for migration."""

    try:
        payload = json.loads(encoded)
    except (TypeError, json.JSONDecodeError):
        return decrypt_legacy_vault_envelope(encoded, passphrase)
    if not isinstance(payload, dict) or not is_current_envelope(payload):
        raise CryptoError("Unsupported vault encryption envelope.")
    purpose = (
        _MOVED_ENTRY_PURPOSE
        if payload.get("purpose") == _MOVED_ENTRY_PURPOSE
        else _ENTRY_PURPOSE
    )
    return decrypt_text(payload, passphrase, purpose=purpose)


def _is_legacy_ciphertext(encoded: str) -> bool:
    try:
        return not is_current_envelope(json.loads(encoded))
    except (TypeError, json.JSONDecodeError):
        return True


def _fingerprint(passphrase: str) -> str:
    """Return a short fingerprint of the passphrase (for identity checks, not recovery)."""
    return sha256_hex(f"fp:{passphrase}")[:16]


# ---------------------------------------------------------------------------
# EncryptedVault
# ---------------------------------------------------------------------------


class EncryptedVault:
    """Local encrypted vault for secrets, passwords, API keys, and private notes."""

    CATEGORIES = frozenset(
        {
            "password",
            "api_key",
            "token",
            "certificate",
            "private_note",
            "secret",
            "credential",
        }
    )

    def __init__(self, store: OpenAgentStore) -> None:
        self.store = store
        self.initialize()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        self.store.initialize()

    # ------------------------------------------------------------------
    # Store / retrieve
    # ------------------------------------------------------------------

    def store_secret(
        self,
        label: str,
        secret: str,
        passphrase: str,
        *,
        project: str = "default",
        category: str = "secret",
        tags: list[str] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Encrypt and store a secret. Returns entry metadata (no plaintext)."""
        if not label.strip():
            raise ValueError("Label is required.")
        if not secret:
            raise ValueError("Secret value cannot be empty.")
        if not passphrase:
            raise ValueError("Passphrase is required.")
        if category not in self.CATEGORIES:
            category = "secret"

        ciphertext = _encrypt(secret, passphrase)
        fingerprint = _fingerprint(passphrase)
        now = utc_now()
        entry_id = uuid4().hex

        with self.store.session() as conn:
            conn.execute(
                "INSERT INTO vault_entries VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    entry_id,
                    project,
                    category,
                    label.strip(),
                    json.dumps(tags or []),
                    ciphertext,
                    fingerprint,
                    notes,
                    0,
                    "",
                    now,
                    now,
                ),
            )
            # Register key fingerprint
            # The table has no unique key on (project, fingerprint), so OR IGNORE
            # never ignored anything and every store added a duplicate row.
            conn.execute(
                "INSERT INTO vault_key_registry SELECT ?,?,?,?,? WHERE NOT EXISTS "
                "(SELECT 1 FROM vault_key_registry WHERE project=? AND fingerprint=?)",
                (
                    uuid4().hex,
                    project,
                    fingerprint,
                    "default",
                    now,
                    project,
                    fingerprint,
                ),
            )

        self._log_access(entry_id, project, "store", success=True)
        self.store.add_audit_event(
            AuditEvent(
                actor="vault",
                action="vault.store",
                resource=f"vault:store:{entry_id}",
                project=project,
                metadata={"entry_id": entry_id, "label": label, "category": category},
            )
        )
        return self._entry_meta(entry_id)

    def retrieve_secret(
        self, entry_id: str, passphrase: str, *, project: str = "default"
    ) -> dict[str, Any]:
        """Decrypt and return the secret. Raises ValueError on wrong passphrase."""
        entry = self._entry_raw(entry_id)
        if entry["project"] != project:
            raise PermissionError("Access denied.")

        try:
            plaintext = _decrypt(entry["ciphertext"], passphrase)
        except ValueError:
            self._log_access(entry_id, project, "retrieve", success=False)
            raise

        replacement = (
            _encrypt(plaintext, passphrase)
            if _is_legacy_ciphertext(entry["ciphertext"])
            else None
        )
        now = utc_now()
        with self.store.session() as conn:
            if replacement:
                # Only replace the record that was read: a concurrent update or
                # key rotation must not be overwritten with the older secret.
                conn.execute(
                    "UPDATE vault_entries SET ciphertext=?, updated_at=? WHERE id=? AND ciphertext=?",
                    (replacement, now, entry_id, entry["ciphertext"]),
                )
            conn.execute(
                "UPDATE vault_entries SET access_count=access_count+1, last_accessed=? WHERE id=?",
                (now, entry_id),
            )

        self._log_access(entry_id, project, "retrieve", success=True)
        self.store.add_audit_event(
            AuditEvent(
                actor="vault",
                action="vault.retrieve",
                resource=f"vault:retrieve:{entry_id}",
                project=project,
                metadata={
                    "entry_id": entry_id,
                    "label": entry["label"],
                    "envelope_migrated": bool(replacement),
                },
            )
        )
        return {
            "id": entry_id,
            "label": entry["label"],
            "category": entry["category"],
            "secret": plaintext,
            "notes": entry["notes"],
            "tags": entry["tags"],
        }

    def delete_entry(
        self, entry_id: str, passphrase: str, *, project: str = "default"
    ) -> bool:
        """Delete a vault entry (requires passphrase to prevent accidental deletion)."""
        entry = self._entry_raw(entry_id)
        if entry["project"] != project:
            raise PermissionError("Access denied.")
        # Verify passphrase by attempting decryption
        try:
            _decrypt(entry["ciphertext"], passphrase)
        except ValueError:
            raise ValueError("Wrong passphrase — cannot delete.")
        with self.store.session() as conn:
            cursor = conn.execute("DELETE FROM vault_entries WHERE id=?", (entry_id,))
        self._log_access(entry_id, project, "delete", success=True)
        self.store.add_audit_event(
            AuditEvent(
                actor="vault",
                action="vault.delete",
                resource=f"vault:delete:{entry_id}",
                project=project,
                metadata={"entry_id": entry_id},
            )
        )
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # List / search (no plaintext returned)
    # ------------------------------------------------------------------

    def list_entries(
        self,
        *,
        project: str = "default",
        category: str = "",
        tag: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List vault entries — metadata only, no secrets."""
        # SQLite treats a negative LIMIT as "no limit". Keep direct callers
        # (including the HTTP query parameter path) within a bounded page.
        bounded_limit = max(1, min(int(limit), 10_000))
        query = "SELECT id FROM vault_entries WHERE project=?"
        params: list[Any] = [project]
        if category:
            query += " AND category=?"
            params.append(category)
        if tag:
            # Filter in SQL so the LIMIT applies to matching rows only.
            query += " AND EXISTS (SELECT 1 FROM json_each(vault_entries.tags_json) WHERE json_each.value = ?)"
            params.append(tag)
        query += " ORDER BY updated_at DESC LIMIT ?"
        params.append(bounded_limit)
        with self.store.session() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._entry_meta(r[0]) for r in rows]

    def update_entry(
        self,
        entry_id: str,
        passphrase: str,
        *,
        project: str = "default",
        new_secret: str = "",
        new_label: str = "",
        new_notes: str | None = None,
        new_tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Update a vault entry. Passphrase required for secret changes."""
        entry = self._entry_raw(entry_id)
        if entry["project"] != project:
            raise PermissionError("Access denied.")
        now = utc_now()
        with self.store.session() as conn:
            if new_secret:
                try:
                    _decrypt(entry["ciphertext"], passphrase)
                except ValueError:
                    raise ValueError("Wrong passphrase — cannot update secret.")
                ciphertext = _encrypt(new_secret, passphrase)
                fingerprint = _fingerprint(passphrase)
                changed = conn.execute(
                    "UPDATE vault_entries SET ciphertext=?, key_fingerprint=?, updated_at=? WHERE id=? AND ciphertext=?",
                    (ciphertext, fingerprint, now, entry_id, entry["ciphertext"]),
                ).rowcount
                if changed != 1:
                    # A key rotation or another update ran between the read and now.
                    raise ValueError(
                        "The entry changed while it was being updated; try again."
                    )
            if new_label:
                conn.execute(
                    "UPDATE vault_entries SET label=?, updated_at=? WHERE id=?",
                    (new_label, now, entry_id),
                )
            if new_notes is not None:
                conn.execute(
                    "UPDATE vault_entries SET notes=?, updated_at=? WHERE id=?",
                    (new_notes, now, entry_id),
                )
            if new_tags is not None:
                conn.execute(
                    "UPDATE vault_entries SET tags_json=?, updated_at=? WHERE id=?",
                    (json.dumps(new_tags), now, entry_id),
                )
        return self._entry_meta(entry_id)

    # ------------------------------------------------------------------
    # Key rotation
    # ------------------------------------------------------------------

    def rotate_key(
        self,
        old_passphrase: str,
        new_passphrase: str,
        *,
        project: str = "default",
    ) -> dict[str, Any]:
        """Re-encrypt all vault entries under a new passphrase."""
        if not new_passphrase:
            raise ValueError("New passphrase cannot be empty.")
        old_fp = _fingerprint(old_passphrase)
        now = utc_now()
        new_fp = _fingerprint(new_passphrase)
        with self.store.session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT id, ciphertext FROM vault_entries WHERE project=? AND key_fingerprint=?",
                (project, old_fp),
            ).fetchall()
            replacements = []
            for row in rows:
                try:
                    replacements.append(
                        (
                            row[0],
                            _encrypt(_decrypt(row[1], old_passphrase), new_passphrase),
                        )
                    )
                except ValueError as exc:
                    raise ValueError(
                        "Vault key rotation could not verify every entry; no keys were changed."
                    ) from exc
            for entry_id, ciphertext in replacements:
                conn.execute(
                    "UPDATE vault_entries SET ciphertext=?, key_fingerprint=?, updated_at=? WHERE id=?",
                    (ciphertext, new_fp, now, entry_id),
                )
            if replacements and old_fp != new_fp:
                registered_new_key = conn.execute(
                    "SELECT 1 FROM vault_key_registry WHERE project=? AND fingerprint=? LIMIT 1",
                    (project, new_fp),
                ).fetchone()
                if registered_new_key:
                    conn.execute(
                        "DELETE FROM vault_key_registry WHERE project=? AND fingerprint=?",
                        (project, old_fp),
                    )
                else:
                    updated_registry = conn.execute(
                        "UPDATE vault_key_registry SET fingerprint=? WHERE project=? AND fingerprint=?",
                        (new_fp, project, old_fp),
                    ).rowcount
                    if not updated_registry:
                        conn.execute(
                            "INSERT INTO vault_key_registry VALUES(?,?,?,?,?)",
                            (uuid4().hex, project, new_fp, "default", now),
                        )
        rotated = len(replacements)
        self.store.add_audit_event(
            AuditEvent(
                actor="vault",
                action="vault.key_rotation",
                resource=f"vault:key_rotation:{rotated}",
                project=project,
                metadata={"entries_rotated": rotated},
            )
        )
        return {"rotated": rotated, "new_fingerprint": new_fp}

    # ------------------------------------------------------------------
    # Export (encrypted bundle — key NOT included)
    # ------------------------------------------------------------------

    def export_vault(
        self, passphrase: str, *, project: str = "default"
    ) -> dict[str, Any]:
        """Export all vault entries as an encrypted JSON bundle."""
        entries = self.list_entries(project=project, limit=10000)
        bundle: list[dict[str, Any]] = []
        for entry in entries:
            raw = self._entry_raw(entry["id"])
            bundle.append(
                {
                    "id": raw["id"],
                    "label": raw["label"],
                    "category": raw["category"],
                    "tags": raw["tags"],
                    "notes": raw["notes"],
                    "ciphertext": raw["ciphertext"],
                }
            )
        bundle_json = json.dumps(bundle)
        encrypted_bundle = _encrypt(bundle_json, passphrase)
        return {
            "format": "openagent-vault-v2",
            "project": project,
            "entry_count": len(bundle),
            "encrypted_bundle": encrypted_bundle,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _entry_raw(self, entry_id: str) -> dict[str, Any]:
        with self.store.session() as conn:
            row = conn.execute(
                "SELECT id,project,category,label,tags_json,ciphertext,key_fingerprint,"
                "notes,access_count,last_accessed,created_at,updated_at "
                "FROM vault_entries WHERE id=?",
                (entry_id,),
            ).fetchone()
        if not row:
            raise KeyError(f"Vault entry not found: {entry_id}")
        return {
            "id": row[0],
            "project": row[1],
            "category": row[2],
            "label": row[3],
            "tags": json.loads(row[4] or "[]"),
            "ciphertext": row[5],
            "key_fingerprint": row[6],
            "notes": row[7],
            "access_count": row[8],
            "last_accessed": row[9],
            "created_at": row[10],
            "updated_at": row[11],
        }

    def _entry_meta(self, entry_id: str) -> dict[str, Any]:
        raw = self._entry_raw(entry_id)
        return {k: v for k, v in raw.items() if k != "ciphertext"}

    def _log_access(
        self, entry_id: str, project: str, action: str, *, success: bool
    ) -> None:
        now = utc_now()
        log_id = uuid4().hex
        with self.store.session() as conn:
            conn.execute(
                "INSERT INTO vault_access_log VALUES(?,?,?,?,?,?,?)",
                (log_id, entry_id, project, action, 1 if success else 0, "", now),
            )

    def list_access_log(
        self, *, project: str = "default", limit: int = 100
    ) -> list[dict[str, Any]]:
        """Return vault operation records without secret values or passphrases."""
        bounded_limit = max(1, min(int(limit), 500))
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT id, entry_id, project, action, success, created_at "
                "FROM vault_access_log WHERE project=? ORDER BY created_at DESC LIMIT ?",
                (project, bounded_limit),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "entry_id": row["entry_id"],
                "project": row["project"],
                "action": row["action"],
                "success": bool(row["success"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Access Requests
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_requests(conn: Any) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS vault_access_requests ("
            "id TEXT PRIMARY KEY, project TEXT NOT NULL, reason TEXT NOT NULL, "
            "requested_entries TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', "
            "duration_minutes INTEGER DEFAULT 60, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )

    def create_access_request(
        self,
        reason: str,
        requested_entries: list[str],
        *,
        project: str = "default",
        duration_minutes: int = 60,
    ) -> dict[str, Any]:
        """Record a review request; approval never bypasses secret retrieval authorization."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason is required")
        if (
            not isinstance(requested_entries, list)
            or not requested_entries
            or len(requested_entries) > 100
            or any(
                not isinstance(entry, str) or not entry.strip()
                for entry in requested_entries
            )
        ):
            raise ValueError("requested_entries must contain 1 to 100 entry IDs")
        if (
            isinstance(duration_minutes, bool)
            or not isinstance(duration_minutes, int)
            or not 1 <= duration_minutes <= 1440
        ):
            raise ValueError("duration_minutes must be between 1 and 1440")
        entries = list(dict.fromkeys(entry.strip() for entry in requested_entries))
        request_id, now = uuid4().hex, utc_now()
        with self.store.session() as conn:
            self._ensure_requests(conn)
            for entry in entries:
                if (
                    conn.execute(
                        "SELECT id FROM vault_entries WHERE id=? AND project=?",
                        (entry, project),
                    ).fetchone()
                    is None
                ):
                    raise ValueError("Requested entry not found in this project")
            conn.execute(
                "INSERT INTO vault_access_requests "
                "(id,project,reason,requested_entries,status,duration_minutes,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    request_id,
                    project,
                    reason.strip(),
                    json.dumps(entries),
                    "pending",
                    duration_minutes,
                    now,
                    now,
                ),
            )
        return {
            "id": request_id,
            "project": project,
            "reason": reason.strip(),
            "requested_entries": entries,
            "status": "pending",
            "duration_minutes": duration_minutes,
            "created_at": now,
            "updated_at": now,
        }

    def list_access_requests(
        self, *, project: str = "default", limit: int = 50
    ) -> list[dict[str, Any]]:
        with self.store.session() as conn:
            self._ensure_requests(conn)
            rows = conn.execute(
                "SELECT * FROM vault_access_requests WHERE project=? ORDER BY created_at DESC, id DESC LIMIT ?",
                (project, max(1, min(int(limit), 500))),
            ).fetchall()
        return [
            dict(row) | {"requested_entries": json.loads(row["requested_entries"])}
            for row in rows
        ]

    def _review_access_request(
        self, request_id: str, *, project: str, status: str
    ) -> dict[str, Any]:
        now = utc_now()
        with self.store.session() as conn:
            self._ensure_requests(conn)
            row = conn.execute(
                "SELECT * FROM vault_access_requests WHERE id=? AND project=?",
                (request_id, project),
            ).fetchone()
            if row is None:
                raise KeyError("Access request not found")
            if row["status"] != "pending":
                raise ValueError("Only pending requests can be reviewed")
            if status == "approved":
                for entry in json.loads(row["requested_entries"]):
                    if (
                        conn.execute(
                            "SELECT id FROM vault_entries WHERE id=? AND project=?",
                            (entry, project),
                        ).fetchone()
                        is None
                    ):
                        raise ValueError(
                            "Requested entry no longer exists in this project"
                        )
            changed = conn.execute(
                "UPDATE vault_access_requests SET status=?, updated_at=? WHERE id=? AND project=? AND status='pending'",
                (status, now, request_id, project),
            ).rowcount
            if changed != 1:
                raise ValueError("Request was already reviewed")
        self._log_access(request_id, project, "request." + status, success=True)
        return dict(row) | {
            "requested_entries": json.loads(row["requested_entries"]),
            "status": status,
            "updated_at": now,
        }

    def update_access_request(
        self,
        request_id: str,
        *,
        reason: str,
        requested_entries: list[str],
        project: str = "default",
        duration_minutes: int = 60,
    ) -> dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason is required")
        if (
            not isinstance(requested_entries, list)
            or not requested_entries
            or len(requested_entries) > 100
            or any(
                not isinstance(entry, str) or not entry.strip()
                for entry in requested_entries
            )
        ):
            raise ValueError("requested_entries must contain 1 to 100 entry IDs")
        if (
            isinstance(duration_minutes, bool)
            or not isinstance(duration_minutes, int)
            or not 1 <= duration_minutes <= 1440
        ):
            raise ValueError("duration_minutes must be between 1 and 1440")
        entries = list(dict.fromkeys(entry.strip() for entry in requested_entries))
        now = utc_now()
        with self.store.session() as conn:
            self._ensure_requests(conn)
            row = conn.execute(
                "SELECT * FROM vault_access_requests WHERE id=? AND project=?",
                (request_id, project),
            ).fetchone()
            if row is None:
                raise KeyError("Access request not found")
            if row["status"] != "pending":
                raise ValueError("Only pending requests can be edited")
            for entry in entries:
                if (
                    conn.execute(
                        "SELECT id FROM vault_entries WHERE id=? AND project=?",
                        (entry, project),
                    ).fetchone()
                    is None
                ):
                    raise ValueError("Requested entry not found in this project")
            if (
                conn.execute(
                    "UPDATE vault_access_requests SET reason=?,requested_entries=?,duration_minutes=?,updated_at=? WHERE id=? AND project=? AND status='pending'",
                    (
                        reason.strip(),
                        json.dumps(entries),
                        duration_minutes,
                        now,
                        request_id,
                        project,
                    ),
                ).rowcount
                != 1
            ):
                raise ValueError("Request was already reviewed")
        self._log_access(request_id, project, "request.edited", success=True)
        return dict(row) | {
            "reason": reason.strip(),
            "requested_entries": entries,
            "duration_minutes": duration_minutes,
            "updated_at": now,
        }

    def delete_access_request(
        self, request_id: str, *, project: str = "default"
    ) -> dict[str, Any]:
        with self.store.session() as conn:
            self._ensure_requests(conn)
            row = conn.execute(
                "SELECT status FROM vault_access_requests WHERE id=? AND project=?",
                (request_id, project),
            ).fetchone()
            if row is None:
                raise KeyError("Access request not found")
            if row["status"] != "pending":
                raise ValueError("Reviewed requests are retained for audit")
            if (
                conn.execute(
                    "DELETE FROM vault_access_requests WHERE id=? AND project=? AND status='pending'",
                    (request_id, project),
                ).rowcount
                != 1
            ):
                raise ValueError("Request was already reviewed")
        self._log_access(request_id, project, "request.deleted", success=True)
        return {"id": request_id, "deleted": True}

    def approve_access_request(
        self, request_id: str, *, project: str = "default"
    ) -> dict[str, Any]:
        return self._review_access_request(
            request_id, project=project, status="approved"
        )

    def deny_access_request(
        self, request_id: str, *, project: str = "default"
    ) -> dict[str, Any]:
        return self._review_access_request(request_id, project=project, status="denied")

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self, *, project: str = "default") -> dict[str, Any]:
        with self.store.session() as conn:
            n_entries = conn.execute(
                "SELECT COUNT(*) FROM vault_entries WHERE project=?", (project,)
            ).fetchone()[0]
            n_keys = conn.execute(
                "SELECT COUNT(*) FROM vault_key_registry WHERE project=?", (project,)
            ).fetchone()[0]
            cat_counts = conn.execute(
                "SELECT category, COUNT(*) FROM vault_entries WHERE project=? GROUP BY category",
                (project,),
            ).fetchall()
        return {
            "total_entries": n_entries,
            "registered_keys": n_keys,
            "entries_by_category": dict(cat_counts),
            "project": project,
            "encryption": "AES-256-GCM + scrypt",
            "envelope_version": 2,
            "features": [
                "zero-knowledge",
                "passphrase-encryption",
                "key-rotation",
                "audit-logging",
                "category-tags",
                "encrypted-export",
                "access-counting",
                "authenticated-encryption",
                "legacy-migration",
            ],
        }
