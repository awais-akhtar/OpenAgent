"""Stage 11 local media ingestion and understanding."""

from __future__ import annotations

import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from typing import Any
from uuid import uuid4

from openagent.domain.documents.document_processing import (
    decode_text,
    extract_pdf_text as extract_document_pdf_text,
)
from openagent.domain.media.image_studio import image_dimensions, sniff_image_type
from openagent.infrastructure.persistence.models import (
    AuditEvent,
    ContextEvent,
    stable_id,
    utc_now,
)
from openagent.infrastructure.persistence.owner_space import account_project, attributed
from openagent.domain.security.process_policy import ProcessPolicy, run_process
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.files import (
    atomic_write_bytes,
    is_within,
    sha256_file,
)
from openagent.infrastructure.util.hashing import sha256_hex
from openagent.infrastructure.persistence.data_paths import (
    migrate_column,
    resolve_stored_path_or_empty,
    storable_path,
)


TEXT_SUFFIXES = {".txt", ".md", ".csv", ".json", ".log", ".html", ".htm", ".xml"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


class MediaAssetInUse(ValueError):
    """Raised when deleting an asset would break a stored Voice reference."""


class MediaManager:
    """Stores local media assets and deterministic local analysis records."""

    def __init__(self, store: OpenAgentStore):
        self.store = store
        self.assets_root = (self.store.data_dir / "media_assets").resolve()
        if not is_within(self.assets_root, self.store.data_dir, allow_equal=False):
            raise ValueError("Media directory is outside the local data directory.")
        self.assets_root.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def initialize(self) -> None:
        self.store.initialize()
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(media_assets)")
            }
            if "owner" not in columns:
                connection.execute(
                    "ALTER TABLE media_assets ADD COLUMN owner TEXT NOT NULL DEFAULT ''"
                )
        # Stored media lives in this data folder; rows record it relative to
        # the folder so a copied or moved data folder reads its own copy.
        with self.store.session() as connection:
            migrate_column(
                connection,
                table="media_assets",
                key="id",
                column="stored_path",
                data_dir=self.store.data_dir,
                managed_dirs=("media_assets",),
            )
        self._recover_pending_deletions()

    def _stored_file(self, stored: Any) -> str:
        """The absolute file a row's stored_path names here, or '' when it is refused."""
        return resolve_stored_path_or_empty(self.store.data_dir, stored)

    def _asset(self, row: Any) -> dict[str, Any]:
        asset = asset_row(row)
        asset["stored_path"] = self._stored_file(row["stored_path"])
        return asset

    def _recover_pending_deletions(self) -> None:
        """Finish or roll back staged asset removal after an interrupted process."""
        root = self.assets_root.resolve()
        for staged in root.glob(".pending-delete-*"):
            asset_id = staged.name.removeprefix(".pending-delete-")
            try:
                with self.store.session() as connection:
                    connection.execute("BEGIN IMMEDIATE")
                    row = connection.execute(
                        "SELECT stored_path FROM media_assets WHERE id = ?",
                        (asset_id,),
                    ).fetchone()
                    if staged.is_symlink() or not staged.is_file():
                        continue
                    if row is None:
                        staged.unlink(missing_ok=True)
                        continue
                    target_raw = self._stored_file(row["stored_path"])
                    if not target_raw:
                        continue
                    target = Path(target_raw).resolve(strict=False)
                    if not is_within(target, root, allow_equal=False):
                        continue
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(staged, target)
                    elif target.is_file() and sha256_file(target) == sha256_file(
                        staged
                    ):
                        staged.unlink(missing_ok=True)
            except OSError:
                # Keep staged bytes for a later startup retry.
                continue

    def delete_asset(
        self, asset_id: str, *, project: str, owner: str = ""
    ) -> dict[str, Any] | None:
        """Delete a scoped asset and its derived media data, retaining the source file."""
        asset_id = str(asset_id).strip()
        project = str(project).strip()
        owner = str(owner).strip()
        if (
            not asset_id
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", asset_id)
            or not project
        ):
            return None

        root = self.assets_root.resolve()
        staged = root / f".pending-delete-{asset_id}"
        original: Path | None = None
        staged_file = False
        asset: dict[str, Any] | None = None
        try:
            with self.store.session() as connection:
                connection.execute("BEGIN IMMEDIATE")
                if owner:
                    row = connection.execute(
                        "SELECT * FROM media_assets WHERE id = ? AND project = ? AND owner = ?",
                        (asset_id, project, owner),
                    ).fetchone()
                else:
                    row = connection.execute(
                        "SELECT * FROM media_assets WHERE id = ? AND project = ?",
                        (asset_id, project),
                    ).fetchone()
                if not row:
                    return None
                # Scope the in-use check by owner too, so one account's delete is
                # neither blocked by nor able to probe another account's voice data.
                # An empty owner is the unenforced single-user desktop.
                if owner:
                    persona_use = connection.execute(
                        "SELECT 1 FROM voice_personas WHERE project = ? AND voiceprint_asset_id = ? "
                        "AND COALESCE(NULLIF(owner, ''), 'local') = ? LIMIT 1",
                        (project, asset_id, owner),
                    ).fetchone()
                    turn_use = connection.execute(
                        "SELECT 1 FROM voice_turns WHERE project = ? AND audio_asset_id = ? "
                        "AND session_id IN (SELECT id FROM voice_sessions WHERE "
                        "COALESCE(NULLIF(json_extract(metadata_json, '$.owner'), ''), 'local') = ?) LIMIT 1",
                        (project, asset_id, owner),
                    ).fetchone()
                else:
                    persona_use = connection.execute(
                        "SELECT 1 FROM voice_personas WHERE project = ? AND voiceprint_asset_id = ? LIMIT 1",
                        (project, asset_id),
                    ).fetchone()
                    turn_use = connection.execute(
                        "SELECT 1 FROM voice_turns WHERE project = ? AND audio_asset_id = ? LIMIT 1",
                        (project, asset_id),
                    ).fetchone()
                if persona_use or turn_use:
                    raise MediaAssetInUse(
                        "This media file is still used by a saved Voice persona or session."
                    )

                stored_path = self._stored_file(row["stored_path"])
                if str(row["stored_path"] or "").strip() and not stored_path:
                    raise ValueError(
                        "Stored media path is outside the local media store."
                    )
                if stored_path:
                    candidate = Path(stored_path)
                    if candidate.is_symlink():
                        raise ValueError(
                            "Stored media path is not a regular local asset."
                        )
                    candidate = candidate.resolve(strict=False)
                    if not is_within(candidate, root, allow_equal=False):
                        raise ValueError(
                            "Stored media path is outside the local media store."
                        )
                    if candidate.exists():
                        if not candidate.is_file():
                            raise ValueError("Stored media path is not a file.")
                        if staged.exists():
                            raise OSError(
                                "A previous removal is still pending recovery."
                            )
                        os.replace(candidate, staged)
                        original = candidate
                        staged_file = True

                asset = {
                    "id": asset_id,
                    "title": str(row["title"]),
                    "project": project,
                    "media_type": str(row["media_type"]),
                    "size_bytes": int(row["size_bytes"]),
                    "source": str(row["source"]),
                }
                connection.execute(
                    "DELETE FROM media_analyses WHERE asset_id = ? AND project = ?",
                    (asset_id, project),
                )
                event_project = account_project(
                    project, "" if row["owner"] in ("", "local") else row["owner"]
                )
                try:
                    connection.execute(
                        "DELETE FROM events WHERE project IN (?, ?) AND "
                        "CASE WHEN json_valid(metadata_json) THEN json_extract(metadata_json, '$.asset_id') END = ?",
                        (project, event_project, asset_id),
                    )
                except Exception as exc:
                    if "json" not in str(exc).lower():
                        raise
                    event_rows = connection.execute(
                        "SELECT id, metadata_json FROM events WHERE project IN (?, ?)",
                        (project, event_project),
                    ).fetchall()
                    for event_row in event_rows:
                        try:
                            metadata = json.loads(event_row["metadata_json"] or "{}")
                        except (TypeError, ValueError):
                            continue
                        if (
                            isinstance(metadata, dict)
                            and str(metadata.get("asset_id", "")) == asset_id
                        ):
                            connection.execute(
                                "DELETE FROM events WHERE id = ?", (event_row["id"],)
                            )
                connection.execute(
                    "DELETE FROM media_assets WHERE id = ? AND project = ?",
                    (asset_id, project),
                )
                audit = attributed(
                    AuditEvent(
                        actor="media",
                        action="media.delete",
                        resource=f"media:{asset_id}",
                        project=project,
                        metadata={
                            "media_type": asset["media_type"],
                            "size_bytes": asset["size_bytes"],
                            "owner": row["owner"] or "local",
                        },
                    )
                )
                connection.execute(
                    "INSERT INTO audit_events (id, actor, action, resource, project, status, metadata_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        audit.id,
                        audit.actor,
                        audit.action,
                        audit.resource,
                        audit.project,
                        audit.status,
                        json.dumps(audit.metadata, sort_keys=True),
                        audit.created_at,
                    ),
                )
        except Exception:
            if staged_file and original is not None and staged.exists():
                try:
                    original.parent.mkdir(parents=True, exist_ok=True)
                    if not original.exists():
                        os.replace(staged, original)
                except OSError:
                    # Startup recovery restores staged bytes if the database
                    # transaction rolled back and the asset row still exists.
                    pass
            raise

        cleanup_pending = False
        if staged_file:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                cleanup_pending = True
        assert asset is not None
        return {
            **asset,
            "stored_bytes_removed": not cleanup_pending,
            "cleanup_pending": cleanup_pending,
        }

    def ingest_file(
        self,
        path: str | Path,
        *,
        project: str = "default",
        title: str = "",
        source: str = "file",
        metadata: dict[str, Any] | None = None,
        copy_to_store: bool = True,
        owner: str = "",
    ) -> dict[str, Any]:
        file_path = Path(path).expanduser().resolve()
        if not file_path.exists() or not file_path.is_file():
            raise ValueError(f"Media file does not exist: {file_path}")
        data = file_path.read_bytes()
        return self.ingest_bytes(
            data,
            filename=file_path.name,
            project=project,
            title=title or file_path.stem,
            source=source,
            source_path=str(file_path),
            metadata=metadata,
            copy_to_store=copy_to_store,
            owner=owner,
        )

    def ingest_bytes(
        self,
        data: bytes,
        *,
        filename: str,
        project: str = "default",
        title: str = "",
        source: str = "upload",
        source_path: str = "",
        metadata: dict[str, Any] | None = None,
        copy_to_store: bool = True,
        owner: str = "",
    ) -> dict[str, Any]:
        if not data:
            raise ValueError("Media data is required.")
        project = project.strip() or "default"
        suffix = Path(filename).suffix.lower()
        metadata = metadata or {}
        hinted_mime_type = str(metadata.get("mime_type", "")).strip()
        mime_type = (
            hinted_mime_type
            or mimetypes.guess_type(filename)[0]
            or "application/octet-stream"
        )
        media_type = classify_media_type(suffix)
        if mime_type.startswith("audio/"):
            media_type = "audio"
        elif mime_type.startswith("video/"):
            media_type = "video"
        elif mime_type.startswith("image/"):
            media_type = "image"
        content_hash = sha256_hex(data)
        now = utc_now()
        # An account's id includes the owner, so one account uploading the same
        # file never replaces (and takes over) another account's record.
        owner_part = (owner,) if owner else ()
        asset_id = stable_id(
            "media-asset", project, filename, content_hash, *owner_part
        )
        stored_path = ""
        if copy_to_store:
            # A suffix such as ".txt:stream" or one with reserved characters would
            # name an NTFS alternate stream or fail the write; keep only plain ones.
            stored_suffix = (
                suffix if re.fullmatch(r"\.[a-z0-9]{1,16}", suffix) else ".bin"
            )
            safe_name = f"{asset_id}{stored_suffix}"
            destination = (self.assets_root / safe_name).resolve()
            if not is_within(destination, self.assets_root):
                raise ValueError(
                    "Resolved media path escaped the media asset directory."
                )
            stored_path = str(destination)
        recorded_path = (
            storable_path(self.store.data_dir, stored_path) if stored_path else ""
        )
        asset = {
            "id": asset_id,
            "project": project,
            "title": title.strip() or Path(filename).stem or "Untitled media",
            "media_type": media_type,
            "mime_type": mime_type,
            "source": source.strip() or "upload",
            "source_path": source_path,
            "stored_path": stored_path,
            "size_bytes": len(data),
            "content_hash": content_hash,
            "metadata": metadata or {},
            "created_at": now,
            "owner": owner,
        }
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if copy_to_store:
                atomic_write_bytes(destination, data)
            connection.execute(
                """
                INSERT INTO media_assets (
                    id, project, title, media_type, mime_type, source, source_path,
                    stored_path, size_bytes, content_hash, metadata_json, created_at, owner
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    media_type = excluded.media_type,
                    mime_type = excluded.mime_type,
                    source = excluded.source,
                    source_path = excluded.source_path,
                    stored_path = CASE WHEN excluded.stored_path != '' THEN excluded.stored_path
                                       ELSE media_assets.stored_path END,
                    size_bytes = excluded.size_bytes,
                    content_hash = excluded.content_hash,
                    metadata_json = excluded.metadata_json
                """,
                (
                    asset["id"],
                    asset["project"],
                    asset["title"],
                    asset["media_type"],
                    asset["mime_type"],
                    asset["source"],
                    asset["source_path"],
                    recorded_path,
                    asset["size_bytes"],
                    asset["content_hash"],
                    json.dumps(asset["metadata"], sort_keys=True),
                    asset["created_at"],
                    asset["owner"],
                ),
            )
        analysis = self.analyze_bytes(asset, data, suffix=suffix)
        self.store.add_event(
            ContextEvent(
                title=f"Media ingested: {asset['title']}",
                content=analysis["summary"],
                type=f"media:{media_type}",
                source=f"media:{asset['source']}",
                project=account_project(
                    project, "" if owner in ("", "local") else owner
                ),
                metadata={
                    "asset_id": asset_id,
                    "analysis_id": analysis["id"],
                    "mime_type": mime_type,
                    "owner": owner or "local",
                },
            )
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="media",
                action="media.ingest",
                resource=f"media:{asset_id}",
                project=project,
                metadata={
                    "media_type": media_type,
                    "size_bytes": len(data),
                    "source": asset["source"],
                    "owner": owner or "local",
                },
            )
        )
        return {**asset, "analysis": analysis}

    def analyze_asset(
        self,
        asset_id: str,
        *,
        project: str = "default",
        owner: str = "",
    ) -> dict[str, Any]:
        asset = self.get_asset(asset_id, project=project, owner=owner)
        if asset is None:
            raise KeyError(f"Unknown media asset '{asset_id}'.")
        stored_path = asset.get("stored_path", "")
        if not stored_path:
            raise ValueError("Asset bytes were not copied into the local media store.")
        data = self._read_verified_asset(asset)
        if data is None:
            raise ValueError(
                "Stored media is missing, outside the local store, or has changed."
            )
        return self.analyze_bytes(asset, data, suffix=Path(stored_path).suffix.lower())

    def _read_verified_asset(self, asset: dict[str, Any]) -> bytes | None:
        stored_path = str(asset.get("stored_path") or "")
        if not stored_path:
            return None
        try:
            path = Path(stored_path).resolve(strict=True)
            if (
                not is_within(path, self.assets_root, allow_equal=False)
                or not path.is_file()
            ):
                return None
            expected_size = int(asset["size_bytes"])
            if expected_size <= 0:
                return None
            with path.open("rb") as source:
                before = os.fstat(source.fileno())
                if not stat.S_ISREG(before.st_mode) or before.st_size != expected_size:
                    return None
                data = source.read(expected_size + 1)
                after = os.fstat(source.fileno())
            current = path.stat()

            def stamp(info: os.stat_result) -> tuple[int, int, int, int]:
                return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

            if (
                len(data) != expected_size
                or stamp(before) != stamp(after)
                or stamp(before) != stamp(current)
                or sha256_hex(data) != str(asset.get("content_hash", ""))
            ):
                return None
            return data
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, OverflowError):
            return None

    def analyze_bytes(
        self, asset: dict[str, Any], data: bytes, *, suffix: str
    ) -> dict[str, Any]:
        findings: dict[str, Any] = {
            "privacy_boundary": "Local deterministic metadata and text extraction only.",
            "content_hash": asset["content_hash"],
        }
        extracted_text = ""
        analyzer = "local-media-metadata"
        if suffix in TEXT_SUFFIXES:
            extracted_text = decode_text(data)
            findings["characters"] = len(extracted_text)
            analyzer = "local-text-reader"
        elif suffix == ".pdf":
            extracted_text = extract_pdf_text(data)
            findings["pdf_text_scan"] = bool(extracted_text)
            findings["text_quality"] = text_quality(extracted_text)
            analyzer = "local-pdf-text-scan"
        elif suffix in IMAGE_SUFFIXES:
            findings.update(image_findings(data, suffix=suffix))
            analyzer = "local-image-header-analysis"
        elif suffix in AUDIO_SUFFIXES:
            findings.update(
                {"audio_format": suffix.lstrip("."), "transcript_available": False}
            )
            analyzer = "local-audio-metadata"
        elif suffix in VIDEO_SUFFIXES:
            findings.update(
                {"video_format": suffix.lstrip("."), "transcript_available": False}
            )
            analyzer = "local-video-metadata"
        summary = summarize_asset(asset, findings, extracted_text)
        analysis_id = stable_id(
            "media-analysis", asset["id"], analyzer, utc_now(), uuid4().hex
        )
        created_at = utc_now()
        analysis = {
            "id": analysis_id,
            "asset_id": asset["id"],
            "project": asset["project"],
            "analyzer": analyzer,
            "summary": summary,
            "extracted_text": extracted_text,
            "findings": findings,
            "created_at": created_at,
        }
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT content_hash FROM media_assets WHERE id = ? AND project = ?",
                (asset["id"], asset["project"]),
            ).fetchone()
            if not row or row["content_hash"] != asset["content_hash"]:
                raise ValueError(
                    "Media asset changed while analysis was being prepared."
                )
            connection.execute(
                """
                INSERT INTO media_analyses (
                    id, asset_id, project, analyzer, summary, extracted_text, findings_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis["id"],
                    analysis["asset_id"],
                    analysis["project"],
                    analysis["analyzer"],
                    analysis["summary"],
                    analysis["extracted_text"],
                    json.dumps(analysis["findings"], sort_keys=True),
                    analysis["created_at"],
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="media",
                action="media.analyze",
                resource=f"media:{asset['id']}",
                project=asset["project"],
                metadata={"analyzer": analyzer, "owner": asset.get("owner") or "local"},
            )
        )
        return analysis

    def get_asset(
        self,
        asset_id: str,
        *,
        project: str | None = None,
        owner: str = "",
    ) -> dict[str, Any] | None:
        clauses = ["id = ?"]
        params: list[Any] = [asset_id]
        if project is not None:
            clauses.append("project = ?")
            params.append(str(project).strip() or "default")
        if owner:
            clauses.append("owner = ?")
            params.append(str(owner).strip())
        with self.store.session() as connection:
            row = connection.execute(
                f"SELECT * FROM media_assets WHERE {' AND '.join(clauses)}",
                tuple(params),
            ).fetchone()
        return self._asset(row) if row else None

    def read_audio_asset(
        self,
        asset_id: str,
        *,
        project: str = "default",
        owner: str = "",
    ) -> tuple[dict[str, Any], bytes] | None:
        """Read one project- and owner-scoped stored audio asset for playback."""
        project = project.strip() or "default"
        clauses = ["id = ?", "project = ?", "media_type = 'audio'"]
        params: list[Any] = [asset_id, project]
        if owner:
            clauses.append("owner = ?")
            params.append(str(owner).strip())
        with self.store.session() as connection:
            row = connection.execute(
                f"SELECT * FROM media_assets WHERE {' AND '.join(clauses)}",
                tuple(params),
            ).fetchone()
        if not row:
            return None
        asset = self._asset(row)
        data = self._read_verified_asset(asset)
        if data is None:
            return None
        return asset, data

    def read_code_asset(
        self,
        asset_id: str,
        *,
        project: str = "default",
        owner: str = "",
        max_bytes: int = 128 * 1024,
    ) -> tuple[dict[str, Any], str] | None:
        """Read a small, owner-scoped source attachment for CodeQ handoff."""
        if type(max_bytes) is not int or not 1 <= max_bytes <= 1024 * 1024:
            raise ValueError("source attachment byte limit is outside admission")
        asset = self.get_asset(asset_id, project=project, owner=owner)
        if not asset:
            return None
        stored_path = str(asset.get("stored_path", "")).strip()
        if not stored_path:
            return None
        path = Path(stored_path)
        suffix = path.suffix.lower()
        if suffix not in {
            ".py",
            ".pyi",
            ".js",
            ".jsx",
            ".ts",
            ".tsx",
            ".mjs",
            ".cjs",
            ".json",
            ".md",
            ".txt",
            ".css",
            ".scss",
            ".html",
            ".htm",
            ".xml",
            ".yaml",
            ".yml",
            ".toml",
            ".ini",
            ".sh",
            ".ps1",
            ".sql",
            ".go",
            ".rs",
            ".java",
            ".kt",
            ".c",
            ".h",
            ".cpp",
            ".hpp",
            ".cs",
            ".rb",
            ".php",
            ".swift",
            ".vue",
            ".svelte",
        }:
            return None
        try:
            if path.is_symlink():
                return None
            resolved = path.resolve(strict=True)
            root = self.assets_root.resolve(strict=True)
            if (
                not is_within(resolved, root, allow_equal=False)
                or not resolved.is_file()
            ):
                return None
            with resolved.open("rb") as source:
                before = os.fstat(source.fileno())
                if not 0 < before.st_size <= max_bytes:
                    return None
                data = source.read(max_bytes + 1)
                after = os.fstat(source.fileno())
            current = resolved.stat()

            def stamp(info):
                return (
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                )

            if (
                len(data) != before.st_size
                or stamp(before) != stamp(after)
                or stamp(before) != stamp(current)
                or sha256_hex(data) != str(asset.get("content_hash", ""))
            ):
                return None
            text = data.decode("utf-8", errors="strict")
        except (OSError, UnicodeError, RuntimeError, ValueError):
            return None
        return asset, text

    def assets(
        self,
        *,
        project: str = "default",
        media_type: str = "",
        limit: int = 50,
        owner: str = "",
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        params: list[Any] = [project]
        if media_type:
            clauses.append("media_type = ?")
            params.append(media_type)
        if owner:
            clauses.append("owner = ?")
            params.append(owner)
        params.append(max(1, min(limit, 200)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM media_assets WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [self._asset(row) for row in rows]

    def analyses(
        self,
        *,
        project: str = "default",
        asset_id: str = "",
        limit: int = 50,
        owner: str = "",
    ) -> list[dict[str, Any]]:
        if owner:
            clauses = ["a.project = ?"]
            params: list[Any] = [project]
            if asset_id:
                clauses.append("a.asset_id = ?")
                params.append(asset_id)
            clauses.append("m.owner = ?")
            params.append(owner)
            params.append(max(1, min(limit, 200)))
            with self.store.session() as connection:
                rows = connection.execute(
                    f"SELECT a.* FROM media_analyses a JOIN media_assets m ON m.id = a.asset_id WHERE {' AND '.join(clauses)} ORDER BY a.created_at DESC LIMIT ?",
                    tuple(params),
                ).fetchall()
        else:
            clauses = ["project = ?"]
            params = [project]
            if asset_id:
                clauses.append("asset_id = ?")
                params.append(asset_id)
            params.append(max(1, min(limit, 200)))
            with self.store.session() as connection:
                rows = connection.execute(
                    f"SELECT * FROM media_analyses WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
                    tuple(params),
                ).fetchall()
        return [analysis_row(row) for row in rows]

    def status(self, *, project: str = "default", owner: str = "") -> dict[str, Any]:
        asset_scope = "project = ?"
        analysis_scope = "project = ?"
        params: list[Any] = [project]
        analysis_params: list[Any] = [project]
        if owner:
            asset_scope += " AND owner = ?"
            analysis_scope += " AND asset_id IN (SELECT id FROM media_assets WHERE project = ? AND owner = ?)"
            params.append(owner)
            analysis_params.append(project)
            analysis_params.append(owner)
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT media_type, count(*) AS count FROM media_assets WHERE {asset_scope} GROUP BY media_type",
                tuple(params),
            ).fetchall()
            analyses = connection.execute(
                f"SELECT count(*) FROM media_analyses WHERE {analysis_scope}",
                tuple(analysis_params),
            ).fetchone()[0]
        return {
            "project": project,
            "assets_by_type": {row["media_type"]: row["count"] for row in rows},
            "analyses": analyses,
            "privacy_boundary": "Files are read locally and optionally copied into the OpenAgent data directory.",
        }


def classify_media_type(suffix: str) -> str:
    if suffix in TEXT_SUFFIXES or suffix == ".pdf":
        return "document"
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in AUDIO_SUFFIXES:
        return "audio"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    return "binary"


def extract_pdf_text(data: bytes) -> str:
    text = extract_document_pdf_text(data).strip()
    return text if text_quality(text)["usable"] else ""


def text_quality(text: str) -> dict[str, Any]:
    value = str(text or "").strip()
    if not value:
        return {
            "usable": False,
            "characters": 0,
            "printable_ratio": 0.0,
            "word_count": 0,
        }
    printable = sum(
        character.isprintable() or character in "\n\r\t" for character in value
    )
    letters = sum(character.isalpha() for character in value)
    controls = sum(
        ord(character) < 32 and character not in "\n\r\t" for character in value
    )
    words = re.findall(r"\b[\w'-]{2,}\b", value, flags=re.UNICODE)
    printable_ratio = printable / len(value)
    letter_ratio = letters / len(value)
    usable = (
        printable_ratio >= 0.92
        and letter_ratio >= 0.20
        and controls == 0
        and len(words) >= 3
    )
    return {
        "usable": usable,
        "characters": len(value),
        "printable_ratio": round(printable_ratio, 4),
        "letter_ratio": round(letter_ratio, 4),
        "word_count": len(words),
    }


def image_findings(data: bytes, *, suffix: str) -> dict[str, Any]:
    width, height = image_dimensions(data)
    image_format = {"image/png": "png", "image/gif": "gif", "image/jpeg": "jpeg"}.get(
        sniff_image_type(data), suffix.lstrip(".")
    )
    # Attempt OCR via tesseract (if installed) or pytesseract
    ocr_text, ocr_available = _try_ocr(data, suffix)
    return {
        "image_format": image_format,
        "width": width,
        "height": height,
        "ocr_available": ocr_available,
        "ocr_text": ocr_text[:2000] if ocr_text else "",
        "vision_summary": (
            f"OCR extracted {len(ocr_text.split())} words from image."
            if ocr_text and ocr_available
            else "Header-level local image understanding. Install tesseract for OCR."
        ),
    }


def _try_ocr(data: bytes, suffix: str) -> tuple[str, bool]:
    """Attempt OCR using tesseract CLI or pytesseract (no engine means no text)."""

    # Try tesseract CLI (most common installation)
    tesseract = shutil.which("tesseract")
    if not tesseract:
        try:
            import pytesseract  # type: ignore

            configured = str(pytesseract.pytesseract.tesseract_cmd or "").strip()
            candidate = Path(configured).expanduser() if configured else None
            tesseract = (
                str(candidate.resolve())
                if candidate and candidate.is_file()
                else shutil.which(configured)
            )
        except (ImportError, AttributeError, OSError):
            tesseract = None
    if tesseract:
        try:
            with tempfile.TemporaryDirectory(
                prefix="openagent-ocr-"
            ) as workspace_value:
                workspace = Path(workspace_value).resolve()
                input_path = workspace / f"input{suffix or '.png'}"
                input_path.write_bytes(data)
                result = run_process(
                    [tesseract, str(input_path), "stdout", "--psm", "3"],
                    cwd=workspace,
                    policy=ProcessPolicy(
                        timeout_seconds=30,
                        max_output_bytes=64_000,
                        allowed_cwd_roots=(workspace,),
                        allowed_executables=(tesseract,),
                    ),
                )
                if result.returncode == 0 and result.stdout.strip():
                    return result.stdout.strip(), True
        except (FileNotFoundError, OSError, PermissionError, ValueError):
            pass

    return "", False


def summarize_asset(
    asset: dict[str, Any], findings: dict[str, Any], extracted_text: str
) -> str:
    if asset["media_type"] == "image":
        width = findings.get("width", 0)
        height = findings.get("height", 0)
        return f"Image asset analyzed locally: {findings.get('image_format')} {width}x{height}."
    if asset["media_type"] == "audio":
        return "Audio asset registered locally with metadata; no external transcription was called."
    if asset["media_type"] == "video":
        return "Video asset registered locally with metadata; no external video analysis was called."
    if extracted_text:
        return f"Document text extracted locally with {len(extracted_text)} characters."
    return f"{asset['media_type'].title()} asset registered locally with metadata."


def asset_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "owner": row["owner"],
        "project": row["project"],
        "title": row["title"],
        "media_type": row["media_type"],
        "mime_type": row["mime_type"],
        "source": row["source"],
        "source_path": row["source_path"],
        "stored_path": row["stored_path"],
        "size_bytes": row["size_bytes"],
        "content_hash": row["content_hash"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
    }


def analysis_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "asset_id": row["asset_id"],
        "project": row["project"],
        "analyzer": row["analyzer"],
        "summary": row["summary"],
        "extracted_text": row["extracted_text"],
        "findings": json.loads(row["findings_json"]),
        "created_at": row["created_at"],
    }
