"""Personal local app surface for notes, drafts, presets, gallery, and compare."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from typing import Any, Callable, Iterator
from urllib.parse import quote

from pathlib import Path

from openagent.domain.media.image_studio import (
    ImageStudio,
    MAX_CONTENT_BYTES,
    SERVED_IMAGE_TYPES,
    read_verified_image,
    safe_filename,
    sniff_image_type,
)
from openagent.infrastructure.persistence.models import (
    AuditEvent,
    stable_id,
    utc_now,
    unique_id,
)
from openagent.infrastructure.persistence.retention import keep_newest
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.files import atomic_write_bytes, is_within
from openagent.infrastructure.util.hashing import sha256_hex


from .personal_os_records import (
    _scoped_by_id,
    as_list,
    clean_tags,
    compare_row,
    draft_row,
    draft_version_row,
    gallery_row,
    imported_version_order,
    note_row,
    preset_row,
    signature_row,
)

MAX_DRAFT_VERSIONS = 200
# The values the Personal OS screens send; anything else is refused instead of stored.
DRAFT_STATUSES = frozenset({"draft"})
NOTE_STATUSES = frozenset({"open"})
GALLERY_MEDIA_TYPES = frozenset({"image", "audio", "video", "document"})
# The screens send no preset kind (the default is "chat"), so a kind is only checked for shape.
PRESET_KIND_PATTERN = re.compile(r"[a-z][a-z0-9_-]{0,31}")


class PersonalOSError(RuntimeError):
    """Raised when a personal OS action is invalid."""


def _one_of(value: str, allowed: frozenset[str], field: str) -> str:
    text = str(value).strip().lower()
    if text not in allowed:
        raise PersonalOSError(f"{field} must be one of: {', '.join(sorted(allowed))}.")
    return text


def _preset_kind(value: str) -> str:
    text = str(value).strip().lower() or "chat"
    if not PRESET_KIND_PATTERN.fullmatch(text):
        raise PersonalOSError(
            "kind must be 1-32 lowercase letters, digits, '-' or '_', starting with a letter."
        )
    return text


class PersonalOS:
    """Local-first personal productivity surface.

    This manager groups small but important app features that users expect in a
    mature local assistant: prompt/model presets, reusable signatures, editable
    drafts with versions, notes with due dates, gallery metadata, blind response
    comparison, and portable local export/import.
    """

    def __init__(self, store: OpenAgentStore):
        self.store = store
        self.initialize()

    def initialize(self) -> None:
        with self.store.session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS personal_presets (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT '',
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'chat',
                    instructions TEXT NOT NULL DEFAULT '',
                    provider TEXT NOT NULL DEFAULT 'auto',
                    model TEXT NOT NULL DEFAULT '',
                    parameters_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_personal_presets_scope
                    ON personal_presets(project, owner, kind, updated_at DESC);

                CREATE TABLE IF NOT EXISTS personal_signatures (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT '',
                    label TEXT NOT NULL,
                    content TEXT NOT NULL,
                    is_default INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_personal_signatures_scope
                    ON personal_signatures(project, owner, updated_at DESC);

                CREATE TABLE IF NOT EXISTS personal_drafts (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_personal_drafts_scope
                    ON personal_drafts(project, owner, updated_at DESC);

                CREATE TABLE IF NOT EXISTS personal_draft_versions (
                    id TEXT PRIMARY KEY,
                    draft_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_personal_draft_versions
                    ON personal_draft_versions(draft_id, version DESC);

                CREATE TABLE IF NOT EXISTS personal_notes (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    body TEXT NOT NULL DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    due_at TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_personal_notes_scope
                    ON personal_notes(project, owner, status, updated_at DESC);

                CREATE TABLE IF NOT EXISTS personal_gallery_assets (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    media_type TEXT NOT NULL DEFAULT 'image',
                    source_path TEXT NOT NULL DEFAULT '',
                    content_hash TEXT NOT NULL DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    favorite INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_personal_gallery_scope
                    ON personal_gallery_assets(project, owner, updated_at DESC);

                CREATE TABLE IF NOT EXISTS personal_compare_runs (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT '',
                    prompt TEXT NOT NULL,
                    left_label TEXT NOT NULL,
                    left_output TEXT NOT NULL,
                    right_label TEXT NOT NULL,
                    right_output TEXT NOT NULL,
                    vote TEXT NOT NULL DEFAULT '',
                    winner TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_personal_compare_scope
                    ON personal_compare_runs(project, owner, updated_at DESC);
                """
            )

    def status(self, *, project: str = "default", owner: str = "") -> dict[str, Any]:
        tables = {
            "presets": "personal_presets",
            "signatures": "personal_signatures",
            "drafts": "personal_drafts",
            "notes": "personal_notes",
            "gallery": "personal_gallery_assets",
            "compares": "personal_compare_runs",
        }
        with self.store.session() as connection:
            counts = {
                name: connection.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE project=? AND owner=?",
                    (project, owner),
                ).fetchone()[0]
                for name, table in tables.items()
            }
        return {
            "status": "ready",
            "project": project,
            "owner": owner,
            "counts": counts,
            "privacy_boundary": "Personal OS records live in local SQLite only and are filtered by project and owner.",
        }

    @contextmanager
    def _writer(
        self, connection: sqlite3.Connection | None
    ) -> Iterator[sqlite3.Connection]:
        """The caller's open transaction (it commits), or a store session of its own."""
        if connection is not None:
            yield connection
        else:
            with self.store.session() as own:
                yield own

    def _finish(
        self,
        audits: list[tuple[str, str, dict[str, Any]]] | None,
        action: str,
        record_id: str,
        *,
        project: str,
        owner: str,
        fetch: Callable[[], dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Audit and return a saved record; inside a caller's transaction only queue the audit.

        A write given ``audits`` is part of the caller's transaction: nothing may be read back or
        audited until it commits, so the audit is queued (see ``_flush_audits``) and only the id returned.
        """
        if audits is not None:
            audits.append((action, record_id, metadata or {}))
            return {"id": record_id}
        self._audit(action, record_id, project=project, owner=owner, metadata=metadata)
        return fetch() or {}

    def _flush_audits(
        self, audits: list[tuple[str, str, dict[str, Any]]], *, project: str, owner: str
    ) -> None:
        for action, record_id, metadata in audits:
            self._audit(
                action, record_id, project=project, owner=owner, metadata=metadata
            )

    def upsert_preset(
        self,
        *,
        name: str,
        preset_id: str = "",
        project: str = "default",
        owner: str = "",
        kind: str = "chat",
        instructions: str = "",
        provider: str = "auto",
        model: str = "",
        parameters: dict[str, Any] | None = None,
        connection: sqlite3.Connection | None = None,
        audits: list[tuple[str, str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise PersonalOSError("Preset name is required.")
        now = utc_now()
        kind = _preset_kind(kind)
        record_id = preset_id or stable_id("preset", project, owner, kind, name)
        with self._writer(connection) as connection:
            if preset_id:
                row = connection.execute(
                    "SELECT id FROM personal_presets WHERE id = ? AND project = ? AND owner = ?",
                    (preset_id, project, owner),
                ).fetchone()
                if row is None:
                    raise PersonalOSError("Preset not found.")
            connection.execute(
                """
                INSERT INTO personal_presets (
                    id, project, owner, name, kind, instructions, provider, model, parameters_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    kind = excluded.kind,
                    instructions = excluded.instructions,
                    provider = excluded.provider,
                    model = excluded.model,
                    parameters_json = excluded.parameters_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record_id,
                    project,
                    owner,
                    name,
                    kind,
                    instructions,
                    provider.strip() or "auto",
                    model.strip(),
                    json.dumps(parameters or {}, sort_keys=True),
                    now,
                    now,
                ),
            )
        return self._finish(
            audits,
            "personal.preset.upsert",
            record_id,
            project=project,
            owner=owner,
            fetch=lambda: self.get_preset(record_id, project=project, owner=owner),
        )

    def delete_preset(
        self, preset_id: str, *, project: str = "default", owner: str = ""
    ) -> bool:
        with self.store.session() as connection:
            deleted = (
                connection.execute(
                    "DELETE FROM personal_presets WHERE id = ? AND project = ? AND owner = ?",
                    (preset_id, project, owner),
                ).rowcount
                > 0
            )
        if deleted:
            self._audit(
                "personal.preset.delete", preset_id, project=project, owner=owner
            )
        return deleted

    def get_preset(
        self, preset_id: str, *, project: str | None = None, owner: str | None = None
    ) -> dict[str, Any] | None:
        """One record by id; with *project*/*owner* only that space's own record resolves (None = unscoped, internal use)."""
        sql, params = _scoped_by_id("personal_presets", preset_id, project, owner)
        with self.store.session() as connection:
            row = connection.execute(sql, params).fetchone()
        return preset_row(row) if row else None

    def presets(
        self, *, project: str = "default", owner: str = "", kind: str = ""
    ) -> list[dict[str, Any]]:
        if kind:
            sql = "SELECT * FROM personal_presets WHERE project = ? AND owner = ? AND kind = ? ORDER BY updated_at DESC"
            params: tuple[Any, ...] = (project, owner, kind)
        else:
            sql = "SELECT * FROM personal_presets WHERE project = ? AND owner = ? ORDER BY updated_at DESC"
            params = (project, owner)
        with self.store.session() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [preset_row(row) for row in rows]

    def delete_record(
        self,
        collection: str,
        record_id: str,
        *,
        project: str = "default",
        owner: str = "",
    ) -> bool:
        tables = {
            "notes": "personal_notes",
            "drafts": "personal_drafts",
            "signatures": "personal_signatures",
        }
        table = tables.get(collection)
        if table is None:
            raise PersonalOSError("Unsupported collection.")
        with self.store.session() as connection:
            owned = connection.execute(
                f"SELECT id FROM {table} WHERE id=? AND project=? AND owner=?",
                (record_id, project, owner),
            ).fetchone()
            if owned is None:
                return False
            if collection == "drafts":
                connection.execute(
                    "DELETE FROM personal_draft_versions WHERE draft_id=?", (record_id,)
                )
            deleted = (
                connection.execute(
                    f"DELETE FROM {table} WHERE id=? AND project=? AND owner=?",
                    (record_id, project, owner),
                ).rowcount
                > 0
            )
        if deleted:
            self._audit(
                "personal." + collection + ".delete",
                record_id,
                project=project,
                owner=owner,
            )
        return deleted

    def upsert_signature(
        self,
        *,
        label: str,
        signature_id: str = "",
        content: str,
        project: str = "default",
        owner: str = "",
        is_default: bool = False,
        connection: sqlite3.Connection | None = None,
        audits: list[tuple[str, str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        label = label.strip()
        content = content.strip()
        if not label or not content:
            raise PersonalOSError("Signature label and content are required.")
        record_id = signature_id or stable_id("signature", project, owner, label)
        now = utc_now()
        with self._writer(connection) as connection:
            if signature_id:
                row = connection.execute(
                    "SELECT id FROM personal_signatures WHERE id=? AND project=? AND owner=?",
                    (signature_id, project, owner),
                ).fetchone()
                if row is None:
                    raise PersonalOSError("Signature not found.")
            if is_default:
                connection.execute(
                    "UPDATE personal_signatures SET is_default = 0 WHERE project = ? AND owner = ?",
                    (project, owner),
                )
            connection.execute(
                """
                INSERT INTO personal_signatures (
                    id, project, owner, label, content, is_default, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    label = excluded.label,
                    content = excluded.content,
                    is_default = excluded.is_default,
                    updated_at = excluded.updated_at
                """,
                (
                    record_id,
                    project,
                    owner,
                    label,
                    content,
                    1 if is_default else 0,
                    now,
                    now,
                ),
            )
        return self._finish(
            audits,
            "personal.signature.upsert",
            record_id,
            project=project,
            owner=owner,
            fetch=lambda: self.get_signature(record_id, project=project, owner=owner),
        )

    def get_signature(
        self, signature_id: str, *, project: str | None = None, owner: str | None = None
    ) -> dict[str, Any] | None:
        """One record by id; with *project*/*owner* only that space's own record resolves (None = unscoped, internal use)."""
        sql, params = _scoped_by_id("personal_signatures", signature_id, project, owner)
        with self.store.session() as connection:
            row = connection.execute(sql, params).fetchone()
        return signature_row(row) if row else None

    def signatures(
        self, *, project: str = "default", owner: str = ""
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM personal_signatures WHERE project = ? AND owner = ? ORDER BY is_default DESC, updated_at DESC",
                (project, owner),
            ).fetchall()
        return [signature_row(row) for row in rows]

    def save_draft(
        self,
        *,
        title: str,
        content: str,
        project: str = "default",
        owner: str = "",
        draft_id: str = "",
        status: str = "draft",
        connection: sqlite3.Connection | None = None,
        audits: list[tuple[str, str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        title = title.strip() or "Untitled draft"
        status = _one_of(status.strip() or "draft", DRAFT_STATUSES, "status")
        now = utc_now()
        record_id = draft_id.strip() or unique_id("draft", project, owner, title)
        with self._writer(connection) as connection:
            if not connection.in_transaction:
                connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                "SELECT owner, project, version FROM personal_drafts WHERE id=?",
                (record_id,),
            ).fetchone()
            if current and (current["owner"] != owner or current["project"] != project):
                raise PersonalOSError("Draft not found.")
            version = int(current["version"]) + 1 if current else 1
            connection.execute(
                """
                INSERT INTO personal_drafts (
                    id, project, owner, title, content, status, version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    content = excluded.content,
                    status = excluded.status,
                    version = excluded.version,
                    updated_at = excluded.updated_at
                """,
                (record_id, project, owner, title, content, status, version, now, now),
            )
            connection.execute(
                """
                INSERT INTO personal_draft_versions (id, draft_id, version, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    stable_id("draft-version", record_id, str(version), now),
                    record_id,
                    version,
                    content,
                    now,
                ),
            )
            keep_newest(
                connection,
                "personal_draft_versions",
                {"draft_id": record_id},
                MAX_DRAFT_VERSIONS,
                order_by="version",
            )
        return self._finish(
            audits,
            "personal.draft.save",
            record_id,
            project=project,
            owner=owner,
            metadata={"version": version},
            fetch=lambda: self.get_draft(record_id, project=project, owner=owner),
        )

    def get_draft(
        self, draft_id: str, *, project: str | None = None, owner: str | None = None
    ) -> dict[str, Any] | None:
        """One record by id; with *project*/*owner* only that space's own record resolves (None = unscoped, internal use)."""
        sql, params = _scoped_by_id("personal_drafts", draft_id, project, owner)
        with self.store.session() as connection:
            row = connection.execute(sql, params).fetchone()
        return draft_row(row) if row else None

    def drafts(
        self, *, project: str = "default", owner: str = "", status: str = ""
    ) -> list[dict[str, Any]]:
        if status:
            sql = "SELECT * FROM personal_drafts WHERE project = ? AND owner = ? AND status = ? ORDER BY updated_at DESC"
            params: tuple[Any, ...] = (project, owner, status)
        else:
            sql = "SELECT * FROM personal_drafts WHERE project = ? AND owner = ? ORDER BY updated_at DESC"
            params = (project, owner)
        with self.store.session() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [draft_row(row) for row in rows]

    def draft_versions(
        self, draft_id: str, *, project: str, owner: str
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                """
                SELECT versions.*
                FROM personal_draft_versions AS versions
                JOIN personal_drafts AS drafts ON drafts.id = versions.draft_id
                WHERE versions.draft_id = ? AND drafts.project = ? AND drafts.owner = ?
                ORDER BY versions.version DESC
                """,
                (draft_id, project, owner),
            ).fetchall()
        return [draft_version_row(row) for row in rows]

    def save_note(
        self,
        *,
        title: str,
        body: str = "",
        project: str = "default",
        owner: str = "",
        note_id: str = "",
        tags: list[str] | None = None,
        due_at: str = "",
        status: str = "open",
        connection: sqlite3.Connection | None = None,
        audits: list[tuple[str, str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        title = title.strip()
        if not title:
            raise PersonalOSError("Note title is required.")
        status = _one_of(status.strip() or "open", NOTE_STATUSES, "status")
        now = utc_now()
        record_id = note_id.strip() or unique_id("note", project, owner, title)
        with self._writer(connection) as connection:
            existing = connection.execute(
                "SELECT owner, project FROM personal_notes WHERE id=?", (record_id,)
            ).fetchone()
            if existing and (
                existing["owner"] != owner or existing["project"] != project
            ):
                raise PersonalOSError("Note not found.")
            connection.execute(
                """
                INSERT INTO personal_notes (
                    id, project, owner, title, body, tags_json, due_at, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    body = excluded.body,
                    tags_json = excluded.tags_json,
                    due_at = excluded.due_at,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    record_id,
                    project,
                    owner,
                    title,
                    body,
                    json.dumps(clean_tags(tags), sort_keys=True),
                    due_at.strip(),
                    status,
                    now,
                    now,
                ),
            )
        return self._finish(
            audits,
            "personal.note.save",
            record_id,
            project=project,
            owner=owner,
            metadata={"status": status},
            fetch=lambda: self.get_note(record_id, project=project, owner=owner),
        )

    def get_note(
        self, note_id: str, *, project: str | None = None, owner: str | None = None
    ) -> dict[str, Any] | None:
        """One record by id; with *project*/*owner* only that space's own record resolves (None = unscoped, internal use)."""
        sql, params = _scoped_by_id("personal_notes", note_id, project, owner)
        with self.store.session() as connection:
            row = connection.execute(sql, params).fetchone()
        return note_row(row) if row else None

    def notes(
        self,
        *,
        project: str = "default",
        owner: str = "",
        status: str = "",
        query: str = "",
    ) -> list[dict[str, Any]]:
        rows = self._rows(
            table="personal_notes",
            project=project,
            owner=owner,
            status_column="status" if status else "",
            status=status,
        )
        notes = [note_row(row) for row in rows]
        if query.strip():
            q = query.lower().strip()
            notes = [
                note
                for note in notes
                if q in note["title"].lower()
                or q in note["body"].lower()
                or any(q in tag.lower() for tag in note["tags"])
            ]
        return notes

    def add_gallery_asset(
        self,
        *,
        title: str,
        project: str = "default",
        owner: str = "",
        media_type: str = "image",
        source_path: str = "",
        content: str = "",
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        content_hash: str = "",
        image_bytes: bytes | None = None,
        image_asset_id: str = "",
        connection: sqlite3.Connection | None = None,
        audits: list[tuple[str, str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Add or update one gallery item.

        ``image_bytes`` or ``image_asset_id`` (an image-studio asset the caller owns) stores a hashed
        copy under the Personal OS data folder that the owner-scoped content route can serve.
        ``source_path`` is only kept as text and is never opened.
        """
        title = title.strip()
        if not title:
            raise PersonalOSError("Gallery title is required.")
        media_type = _one_of(
            media_type.strip() or "image", GALLERY_MEDIA_TYPES, "media_type"
        )
        image: bytes | None = None
        if image_bytes is not None and image_asset_id.strip():
            raise PersonalOSError("Send image bytes or an image asset id, not both.")
        if image_bytes is not None:
            if len(image_bytes) > MAX_CONTENT_BYTES:
                raise PersonalOSError("Image is too large.")
            image = image_bytes
        elif image_asset_id.strip():
            if not owner:
                raise PersonalOSError(
                    "An image asset can only be added for a named owner."
                )
            found = ImageStudio(self.store).read_content(
                image_asset_id.strip(), owner=owner, project=project
            )
            if found is None:
                raise PersonalOSError("Image asset not found.")
            image = found[1]
        if image is not None:
            if media_type != "image":
                raise PersonalOSError(
                    "media_type must be image when image content is supplied."
                )
            if sniff_image_type(image) not in SERVED_IMAGE_TYPES:
                raise PersonalOSError(
                    "The content is not a supported image (PNG, JPEG, GIF or WebP)."
                )
            content_hash = sha256_hex(image)
            atomic_write_bytes(
                self._image_path(project, owner, content_hash, create=True), image
            )
        now = utc_now()
        # An exported bundle already carries the content hash; reuse it as-is so
        # re-importing updates the same asset instead of hashing the hash again.
        supplied = str(content_hash or "").strip().lower()
        if re.fullmatch(r"[0-9a-f]{64}", supplied):
            content_hash = supplied
        else:
            content_hash = sha256_hex((content or source_path or title))
        record_id = stable_id("gallery", project, owner, content_hash)
        with self._writer(connection) as connection:
            connection.execute(
                """
                INSERT INTO personal_gallery_assets (
                    id, project, owner, title, media_type, source_path, content_hash, tags_json, favorite, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    media_type = excluded.media_type,
                    source_path = excluded.source_path,
                    tags_json = excluded.tags_json,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record_id,
                    project,
                    owner,
                    title,
                    media_type,
                    source_path.strip(),
                    content_hash,
                    json.dumps(clean_tags(tags), sort_keys=True),
                    0,
                    json.dumps(metadata or {}, sort_keys=True),
                    now,
                    now,
                ),
            )
        return self._finish(
            audits,
            "personal.gallery.add",
            record_id,
            project=project,
            owner=owner,
            metadata={"media_type": media_type},
            fetch=lambda: self.get_gallery_asset(
                record_id, project=project, owner=owner
            ),
        )

    def get_gallery_asset(
        self, asset_id: str, *, project: str | None = None, owner: str | None = None
    ) -> dict[str, Any] | None:
        """One record by id; with *project*/*owner* only that space's own record resolves (None = unscoped, internal use)."""
        sql, params = _scoped_by_id("personal_gallery_assets", asset_id, project, owner)
        with self.store.session() as connection:
            row = connection.execute(sql, params).fetchone()
        return self._gallery_item(row) if row else None

    def _images_root(self) -> Path:
        return self.store.data_dir / "personal_os"

    def _image_path(
        self, project: str, owner: str, content_hash: str, *, create: bool = False
    ) -> Path:
        configured_root = self._images_root()
        if not is_within(configured_root, self.store.data_dir, allow_equal=False):
            raise PersonalOSError(
                "Gallery image directory is outside the local data directory."
            )
        if create:
            configured_root.mkdir(parents=True, exist_ok=True)
        root = configured_root.resolve()
        if not is_within(root, self.store.data_dir, allow_equal=False):
            raise PersonalOSError(
                "Gallery image directory is outside the local data directory."
            )
        folder = (
            root / safe_filename(project or "default") / safe_filename(owner or "local")
        )
        resolved_folder = folder.resolve()
        if not is_within(resolved_folder, root, allow_equal=False):
            raise PersonalOSError(
                "Gallery image directory is outside the local data directory."
            )
        if create:
            folder.mkdir(parents=True, exist_ok=True)
            resolved_folder = folder.resolve()
        if not is_within(resolved_folder, root, allow_equal=False):
            raise PersonalOSError(
                "Gallery image directory is outside the local data directory."
            )
        return resolved_folder / f"{content_hash}.img"

    def read_gallery_image(
        self, asset_id: str, *, project: str, owner: str
    ) -> tuple[str, bytes] | None:
        """Verified bytes and image type of one owner-scoped item's stored copy, or None for every failure."""
        item = self.get_gallery_asset(asset_id, project=project, owner=owner)
        if item is None or not re.fullmatch(r"[0-9a-f]{64}", str(item["content_hash"])):
            return None
        return read_verified_image(
            self._image_path(project, owner, item["content_hash"]),
            self._images_root(),
            item["content_hash"],
        )

    def _gallery_item(self, row: Any) -> dict[str, Any]:
        item = gallery_row(row)
        if self._image_path(
            item["project"], item["owner"], item["content_hash"]
        ).is_file():
            item["thumbnail_url"] = (
                f"/api/personal-os/gallery/{quote(item['id'], safe='')}/content"
                f"?project={quote(item['project'], safe='')}&v={item['content_hash'][:12]}"
            )
        return item

    def gallery(
        self, *, project: str = "default", owner: str = "", tag: str = ""
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM personal_gallery_assets WHERE project = ? AND owner = ? ORDER BY updated_at DESC",
                (project, owner),
            ).fetchall()
        items = [self._gallery_item(row) for row in rows]
        if tag.strip():
            tag_lower = tag.lower().strip()
            items = [
                item for item in items if tag_lower in {t.lower() for t in item["tags"]}
            ]
        return items

    def set_gallery_favorite(
        self,
        *,
        asset_id: str,
        favorite: bool,
        project: str = "default",
        owner: str = "",
    ) -> dict[str, Any]:
        with self.store.session() as connection:
            updated = connection.execute(
                "UPDATE personal_gallery_assets SET favorite = ?, updated_at = ? "
                "WHERE id = ? AND project = ? AND owner = ?",
                (1 if favorite else 0, utc_now(), asset_id, project, owner),
            ).rowcount
            row = connection.execute(
                "SELECT * FROM personal_gallery_assets WHERE id = ? AND project = ? AND owner = ?",
                (asset_id, project, owner),
            ).fetchone()
        if not updated or row is None:
            raise PersonalOSError("Gallery asset not found.")
        self._audit(
            "personal.gallery.favorite",
            asset_id,
            project=project,
            owner=owner,
            metadata={"favorite": favorite},
        )
        return self._gallery_item(row)

    def gallery_stats(
        self, *, project: str = "default", owner: str = ""
    ) -> dict[str, Any]:
        items = self.gallery(project=project, owner=owner)
        tags: dict[str, int] = {}
        media_types: dict[str, int] = {}
        for item in items:
            media_types[item["media_type"]] = media_types.get(item["media_type"], 0) + 1
            for tag in item["tags"]:
                tags[tag] = tags.get(tag, 0) + 1
        return {
            "total": len(items),
            "favorites": sum(1 for item in items if item["favorite"]),
            "media_types": media_types,
            "tags": dict(sorted(tags.items(), key=lambda kv: (-kv[1], kv[0]))),
        }

    def start_compare(
        self,
        *,
        prompt: str,
        left_output: str,
        right_output: str,
        project: str = "default",
        owner: str = "",
        left_label: str = "A",
        right_label: str = "B",
        connection: sqlite3.Connection | None = None,
        audits: list[tuple[str, str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        if not prompt.strip() or not left_output.strip() or not right_output.strip():
            raise PersonalOSError("Prompt and both outputs are required.")
        now = utc_now()
        record_id = unique_id("compare", project, owner, prompt)
        with self._writer(connection) as connection:
            connection.execute(
                """
                INSERT INTO personal_compare_runs (
                    id, project, owner, prompt, left_label, left_output, right_label, right_output, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    project,
                    owner,
                    prompt,
                    left_label,
                    left_output,
                    right_label,
                    right_output,
                    now,
                    now,
                ),
            )
        return self._finish(
            audits,
            "personal.compare.start",
            record_id,
            project=project,
            owner=owner,
            fetch=lambda: self.get_compare(record_id, project=project, owner=owner),
        )

    def vote_compare(
        self,
        *,
        compare_id: str,
        vote: str,
        project: str = "default",
        owner: str = "",
        connection: sqlite3.Connection | None = None,
        audits: list[tuple[str, str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        vote = vote.strip().upper()
        if vote not in {"A", "B", "TIE"}:
            raise PersonalOSError("Vote must be A, B, or TIE.")
        with self._writer(connection) as connection:
            current = connection.execute(
                "SELECT left_label, right_label FROM personal_compare_runs "
                "WHERE id = ? AND project = ? AND owner = ?",
                (compare_id, project, owner),
            ).fetchone()
            if current is None:
                raise PersonalOSError("Compare run not found.")
            winner = (
                current["left_label"]
                if vote == "A"
                else current["right_label"]
                if vote == "B"
                else "tie"
            )
            updated = connection.execute(
                "UPDATE personal_compare_runs SET vote = ?, winner = ?, updated_at = ? "
                "WHERE id = ? AND project = ? AND owner = ?",
                (vote, winner, utc_now(), compare_id, project, owner),
            ).rowcount
            result = connection.execute(
                "SELECT * FROM personal_compare_runs WHERE id = ? AND project = ? AND owner = ?",
                (compare_id, project, owner),
            ).fetchone()
        if not updated or result is None:
            raise PersonalOSError("Compare run not found.")
        return self._finish(
            audits,
            "personal.compare.vote",
            compare_id,
            project=project,
            owner=owner,
            metadata={"vote": vote, "winner": winner},
            fetch=lambda: compare_row(result),
        )

    def get_compare(
        self, compare_id: str, *, project: str | None = None, owner: str | None = None
    ) -> dict[str, Any] | None:
        """One record by id; with *project*/*owner* only that space's own record resolves (None = unscoped, internal use)."""
        sql, params = _scoped_by_id("personal_compare_runs", compare_id, project, owner)
        with self.store.session() as connection:
            row = connection.execute(sql, params).fetchone()
        return compare_row(row) if row else None

    def compare_history(
        self, *, project: str = "default", owner: str = ""
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM personal_compare_runs WHERE project = ? AND owner = ? ORDER BY updated_at DESC",
                (project, owner),
            ).fetchall()
        return [compare_row(row) for row in rows]

    def export_bundle(
        self, *, project: str = "default", owner: str = ""
    ) -> dict[str, Any]:
        drafts = []
        for draft in self.drafts(project=project, owner=owner):
            drafts.append(
                {
                    **draft,
                    "versions": self.draft_versions(
                        draft["id"], project=project, owner=owner
                    ),
                }
            )
        bundle = {
            "schema": "openagent-personal-os-v1",
            "project": project,
            "owner": owner,
            "created_at": utc_now(),
            "presets": self.presets(project=project, owner=owner),
            "signatures": self.signatures(project=project, owner=owner),
            "drafts": drafts,
            "notes": self.notes(project=project, owner=owner),
            "gallery": self.gallery(project=project, owner=owner),
            "compares": self.compare_history(project=project, owner=owner),
        }
        self._audit(
            "personal.export",
            stable_id("personal-export", project, owner, bundle["created_at"]),
            project=project,
            owner=owner,
        )
        return bundle

    @staticmethod
    def _validate_bundle(bundle: dict[str, Any]) -> None:
        """Reject a bundle before anything is written, so a bad item leaves no partial import."""
        for preset in as_list(bundle.get("presets")):
            if not str(preset.get("name", "")).strip():
                raise PersonalOSError("Preset name is required.")
            _preset_kind(str(preset.get("kind", "chat")))
        for sig in as_list(bundle.get("signatures")):
            if (
                not str(sig.get("label", "")).strip()
                or not str(sig.get("content", "")).strip()
            ):
                raise PersonalOSError("Signature label and content are required.")
        for note in as_list(bundle.get("notes")):
            if not str(note.get("title", "")).strip():
                raise PersonalOSError("Note title is required.")
            _one_of(
                str(note.get("status", "open")).strip() or "open",
                NOTE_STATUSES,
                "status",
            )
        for draft in as_list(bundle.get("drafts")):
            _one_of(
                str(draft.get("status", "draft")).strip() or "draft",
                DRAFT_STATUSES,
                "status",
            )
        for item in as_list(bundle.get("gallery")):
            if not str(item.get("title", "")).strip():
                raise PersonalOSError("Gallery title is required.")
            _one_of(
                str(item.get("media_type", "image")).strip() or "image",
                GALLERY_MEDIA_TYPES,
                "media_type",
            )
        for compare in as_list(bundle.get("compares")):
            if not all(
                str(compare.get(k, "")).strip()
                for k in ("prompt", "left_output", "right_output")
            ):
                raise PersonalOSError("Prompt and both outputs are required.")
            vote = str(compare.get("vote", "")).strip()
            if vote and vote.upper() not in {"A", "B", "TIE"}:
                raise PersonalOSError("Vote must be A, B, or TIE.")

    def import_bundle(
        self, bundle: dict[str, Any], *, project: str = "default", owner: str = ""
    ) -> dict[str, Any]:
        self._validate_bundle(bundle)
        imported = {
            "presets": 0,
            "signatures": 0,
            "drafts": 0,
            "notes": 0,
            "gallery": 0,
            "compares": 0,
        }
        audits: list[tuple[str, str, dict[str, Any]]] = []
        # One transaction for the whole bundle: a database failure part-way rolls every insert back.
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for preset in as_list(bundle.get("presets")):
                self.upsert_preset(
                    name=str(preset.get("name", "")),
                    kind=str(preset.get("kind", "chat")),
                    instructions=str(preset.get("instructions", "")),
                    provider=str(preset.get("provider", "auto")),
                    model=str(preset.get("model", "")),
                    parameters=preset.get("parameters")
                    if isinstance(preset.get("parameters"), dict)
                    else {},
                    project=project,
                    owner=owner,
                    connection=connection,
                    audits=audits,
                )
                imported["presets"] += 1
            for sig in as_list(bundle.get("signatures")):
                self.upsert_signature(
                    label=str(sig.get("label", "")),
                    content=str(sig.get("content", "")),
                    is_default=bool(sig.get("is_default")),
                    project=project,
                    owner=owner,
                    connection=connection,
                    audits=audits,
                )
                imported["signatures"] += 1
            for draft in as_list(bundle.get("drafts")):
                versions = sorted(
                    as_list(draft.get("versions")), key=imported_version_order
                )
                saved: dict[str, Any] | None = None
                if versions:
                    for version in versions:
                        saved = self.save_draft(
                            title=str(draft.get("title", "Untitled draft")),
                            content=str(version.get("content", "")),
                            status=str(draft.get("status", "draft")),
                            draft_id=str(saved.get("id", "")) if saved else "",
                            project=project,
                            owner=owner,
                            connection=connection,
                            audits=audits,
                        )
                else:
                    self.save_draft(
                        title=str(draft.get("title", "Untitled draft")),
                        content=str(draft.get("content", "")),
                        status=str(draft.get("status", "draft")),
                        project=project,
                        owner=owner,
                        connection=connection,
                        audits=audits,
                    )
                imported["drafts"] += 1
            for note in as_list(bundle.get("notes")):
                self.save_note(
                    title=str(note.get("title", "")),
                    body=str(note.get("body", "")),
                    tags=note.get("tags") if isinstance(note.get("tags"), list) else [],
                    due_at=str(note.get("due_at", "")),
                    status=str(note.get("status", "open")),
                    project=project,
                    owner=owner,
                    connection=connection,
                    audits=audits,
                )
                imported["notes"] += 1
            for item in as_list(bundle.get("gallery")):
                self.add_gallery_asset(
                    title=str(item.get("title", "")),
                    media_type=str(item.get("media_type", "image")),
                    source_path=str(item.get("source_path", "")),
                    content_hash=str(item.get("content_hash", "")),
                    tags=item.get("tags") if isinstance(item.get("tags"), list) else [],
                    metadata=item.get("metadata")
                    if isinstance(item.get("metadata"), dict)
                    else {},
                    project=project,
                    owner=owner,
                    connection=connection,
                    audits=audits,
                )
                imported["gallery"] += 1
            for compare in as_list(bundle.get("compares")):
                imported_compare = self.start_compare(
                    prompt=str(compare.get("prompt", "")),
                    left_label=str(compare.get("left_label", "A")),
                    left_output=str(compare.get("left_output", "")),
                    right_label=str(compare.get("right_label", "B")),
                    right_output=str(compare.get("right_output", "")),
                    project=project,
                    owner=owner,
                    connection=connection,
                    audits=audits,
                )
                if str(compare.get("vote", "")).strip():
                    self.vote_compare(
                        compare_id=imported_compare["id"],
                        vote=str(compare.get("vote", "")),
                        project=project,
                        owner=owner,
                        connection=connection,
                        audits=audits,
                    )
                imported["compares"] += 1
        self._flush_audits(audits, project=project, owner=owner)
        self._audit(
            "personal.import",
            stable_id("personal-import", project, owner, utc_now()),
            project=project,
            owner=owner,
            metadata=imported,
        )
        return {
            "imported": imported,
            "privacy_boundary": "Import writes only local personal OS records.",
        }

    def _rows(
        self,
        *,
        table: str,
        project: str,
        owner: str,
        status_column: str = "",
        status: str = "",
    ) -> list[Any]:
        if status_column and status:
            sql = f"SELECT * FROM {table} WHERE project = ? AND owner = ? AND {status_column} = ? ORDER BY updated_at DESC"
            params: tuple[Any, ...] = (project, owner, status)
        else:
            sql = f"SELECT * FROM {table} WHERE project = ? AND owner = ? ORDER BY updated_at DESC"
            params = (project, owner)
        with self.store.session() as connection:
            return connection.execute(sql, params).fetchall()

    def _audit(
        self,
        action: str,
        resource: str,
        *,
        project: str,
        owner: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.store.add_audit_event(
            AuditEvent(
                actor="personal_os",
                action=action,
                resource=resource,
                project=project,
                metadata={"owner": owner, **(metadata or {})},
            )
        )
