"""Local backup, restore, and disaster-recovery helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path
from typing import Any
from uuid import uuid4

from openagent.infrastructure.persistence.migrations import MigrationError
from openagent.infrastructure.persistence.models import AuditEvent, utc_now
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.files import atomic_open, is_link

MAX_MANIFEST_BYTES = 1024 * 1024
MAX_MEDIA_FILE_BYTES = 2 * 1024**3
MAX_MEDIA_TOTAL_BYTES = 8 * 1024**3
MAX_DATABASE_BYTES = 8 * 1024**3
MAX_ARCHIVE_ENTRIES = 200_000


def _copy_database(source: Path, target: Path) -> None:
    """Copy a live SQLite database, including what is still in its WAL."""
    with (
        closing(sqlite3.connect(source)) as origin,
        closing(sqlite3.connect(target)) as destination,
    ):
        origin.backup(destination)


def _discard_sidecars(database: Path) -> None:
    for suffix in ("-wal", "-shm", "-journal"):
        database.with_name(database.name + suffix).unlink(missing_ok=True)


def _safe_media_relpath(name: str) -> str | None:
    """Return the path under media/ for an archive entry, or None when it is unsafe."""
    if not name.startswith("media/") or "\\" in name or "\x00" in name:
        return None
    rel = name[len("media/") :]
    parts = rel.split("/")
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
        "COM¹",
        "COM²",
        "COM³",
        "LPT¹",
        "LPT²",
        "LPT³",
    }
    if not rel or any(
        part in ("", ".", "..")
        or part.endswith((" ", "."))
        or any(ord(char) < 32 or char in '<>:"|?*' for char in part)
        or part.split(".", 1)[0].upper() in reserved
        for part in parts
    ):
        return None
    return rel


def _copy_bounded(source: Any, target: Any, limit: int) -> tuple[int, str]:
    """Copy at most ``limit`` bytes (ignoring declared sizes); return size and sha256."""
    digest = hashlib.sha256()
    total = 0
    while True:
        chunk = source.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise ValueError("Backup archive entry exceeds its size bound.")
        digest.update(chunk)
        view = memoryview(chunk)
        while view:
            written = target.write(view)
            if type(written) is not int or written <= 0 or written > len(view):
                raise OSError("Backup archive target made no write progress.")
            view = view[written:]
    return total, digest.hexdigest()


class BackupRestoreManager:
    """Create auditable local backups and validate restores before applying them."""

    def __init__(self, store: OpenAgentStore) -> None:
        self.store = store
        self.backup_dir = self.store.data_dir / "backups"

    def create_backup(
        self, *, project: str = "default", include_media: bool = True
    ) -> dict[str, Any]:
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        created_at = utc_now()
        backup_id = created_at.replace(":", "").replace("+", "Z").replace("-", "")
        # utc_now() has one-second resolution; never overwrite an earlier backup.
        archive_path = (
            self.backup_dir / f"openagent-backup-{backup_id}-{uuid4().hex[:8]}.zip"
        )
        media_dir = self.store.data_dir / "media"
        if not self.store.db_path.is_file():
            raise ValueError(
                "A current OpenAgent database is required for a restorable backup."
            )
        if is_link(media_dir):
            raise ValueError("Backup media root must not be a symlink.")
        media_files: list[tuple[Path, str]] = []
        media_names: set[str] = set()
        media_sha256: dict[str, str] = {}
        media_total = 0
        if include_media and media_dir.exists():
            for current, directories, filenames in os.walk(
                media_dir, topdown=True, followlinks=False
            ):
                current_path = Path(current)
                # Windows junctions are reparse points without Path.is_symlink().
                # Prune them before os.walk can descend into another tree.
                directories[:] = sorted(
                    name for name in directories if not is_link(current_path / name)
                )
                for filename in sorted(filenames):
                    path = current_path / filename
                    if is_link(path) or not path.is_file():
                        continue
                    size = path.stat().st_size
                    media_total += size
                    if (
                        size > MAX_MEDIA_FILE_BYTES
                        or media_total > MAX_MEDIA_TOTAL_BYTES
                        or len(media_files) + 2 >= MAX_ARCHIVE_ENTRIES
                    ):
                        raise ValueError(
                            "Backup media exceeds archive admission bounds."
                        )
                    rel = path.relative_to(media_dir).as_posix()
                    if (
                        _safe_media_relpath("media/" + rel) is None
                        or media_dir.resolve() not in path.resolve().parents
                    ):
                        raise ValueError("Backup media has an unsafe path.")
                    if rel.casefold() in media_names:
                        raise ValueError("Backup media contains conflicting paths.")
                    media_names.add(rel.casefold())
                    media_files.append((path, rel))
        manifest = {
            "backup_id": backup_id,
            "created_at": created_at,
            "project": project,
            "database": self.store.db_path.name,
            "database_sha256": "",
            "include_media": include_media,
            "media_sha256": media_sha256,
            "health": self.store.health(),
            "privacy_boundary": "Backup archive is written to the local OpenAgent data directory.",
        }
        # Written beside the final name and swapped in, so a crash never leaves a partial zip.
        with (
            atomic_open(archive_path, "wb") as handle,
            zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED) as archive,
        ):
            # The database runs in WAL mode: committed rows may not be in the
            # main file yet, so archive a consistent SQLite snapshot.
            with tempfile.TemporaryDirectory(dir=self.backup_dir) as scratch:
                snapshot = Path(scratch) / self.store.db_path.name
                _copy_database(self.store.db_path, snapshot)
                if snapshot.stat().st_size > MAX_DATABASE_BYTES:
                    raise ValueError(
                        "Backup database exceeds archive admission bounds."
                    )
                with (
                    snapshot.open("rb") as source,
                    archive.open(f"database/{self.store.db_path.name}", "w") as target,
                ):
                    _, manifest["database_sha256"] = _copy_bounded(
                        source, target, MAX_DATABASE_BYTES
                    )
            copied_total = 0
            for path, rel in media_files:
                current = path
                linked = False
                while current != media_dir:
                    if is_link(current):
                        linked = True
                        break
                    current = current.parent
                if linked or not path.is_file():
                    raise ValueError("Backup media changed before archive publication.")
                with (
                    path.open("rb") as source,
                    archive.open(f"media/{rel}", "w") as target,
                ):
                    size, digest = _copy_bounded(
                        source,
                        target,
                        min(MAX_MEDIA_FILE_BYTES, MAX_MEDIA_TOTAL_BYTES - copied_total),
                    )
                copied_total += size
                media_sha256[rel] = digest
            encoded_manifest = json.dumps(manifest, indent=2, sort_keys=True).encode(
                "utf-8"
            )
            if len(encoded_manifest) > MAX_MANIFEST_BYTES:
                raise ValueError("Backup manifest exceeds archive admission bounds.")
            archive.writestr("manifest.json", encoded_manifest)
        result = self._backup_record(archive_path)
        self.store.add_audit_event(
            AuditEvent(
                actor="backup-restore",
                action="backup.create",
                resource=f"backup:{archive_path.name}",
                project=project,
                metadata={
                    "include_media": include_media,
                    "bytes": result["size_bytes"],
                },
            )
        )
        return result

    def backups(self) -> list[dict[str, Any]]:
        return [
            self._backup_record(path)
            for path in sorted(
                self.backup_dir.glob("openagent-backup-*.zip"),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            )
        ]

    def restore_dry_run(self, archive_path: str | Path) -> dict[str, Any]:
        path = self._resolve_backup_path(archive_path)
        manifest, names = self._inspect_archive(path)
        conflicts = []
        expected_database = f"database/{self.store.db_path.name}"
        database_entries = [name for name in names if name == expected_database]
        media_entries = [name for name in names if name.startswith("media/")]
        if len(database_entries) != 1:
            conflicts.append("archive_missing_or_duplicate_database")
        if self.store.db_path.exists():
            conflicts.append("current_database_would_be_replaced")
        unsafe = [name for name in media_entries if _safe_media_relpath(name) is None]
        if unsafe:
            conflicts.append("unsafe_media_entries_refused")
        if len(names) > MAX_ARCHIVE_ENTRIES:
            conflicts.append("too_many_archive_entries")
        checksums = manifest.get("media_sha256")
        media_names = [_safe_media_relpath(name) for name in media_entries]
        database_digest = manifest.get("database_sha256")
        if (
            manifest.get("database") != self.store.db_path.name
            or type(database_digest) is not str
            or len(database_digest) != 64
            or any(char not in "0123456789abcdef" for char in database_digest)
            or type(manifest.get("include_media")) is not bool
            or (not manifest["include_media"] and bool(media_entries))
            or type(checksums) is not dict
            or any(
                type(name) is not str
                or type(digest) is not str
                or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
                for name, digest in checksums.items()
            )
            or set(checksums) != set(media_names)
            or len(media_names) != len(set(media_names))
            or len({name.casefold() for name in media_names if name is not None})
            != len(media_names)
            or set(names) != {"manifest.json", expected_database, *media_entries}
            or len(names) != len(set(names))
        ):
            conflicts.append("archive_manifest_or_entry_inventory_mismatch")
        valid = not any(
            item != "current_database_would_be_replaced" for item in conflicts
        )
        return {
            "status": "ready" if valid else "invalid",
            "archive": str(path),
            "manifest": manifest,
            "database_entries": database_entries,
            "media_entries": len(media_entries),
            "conflicts": conflicts,
            "will_write": False,
            "privacy_boundary": "Dry-run reads only the local backup archive and does not modify current data.",
        }

    def restore(
        self, archive_path: str | Path, *, confirm: bool = False
    ) -> dict[str, Any]:
        if not confirm:
            raise ValueError("confirm=true is required to restore a backup.")
        path = self._resolve_backup_path(archive_path)
        dry_run = self.restore_dry_run(path)
        if dry_run["status"] != "ready":
            raise ValueError("Backup archive is not restorable.")
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = utc_now().replace(":", "").replace("+", "Z")
        safety_copy = self.backup_dir / f"pre-restore-{stamp}-{uuid4().hex[:8]}.sqlite3"
        media_restored = 0
        media_dir = self.store.data_dir / "media"
        with tempfile.TemporaryDirectory(dir=self.backup_dir) as scratch:
            extracted = Path(scratch) / self.store.db_path.name
            staged_media = Path(scratch) / "media"
            checksums = dry_run["manifest"].get("media_sha256")
            if type(checksums) is not dict:
                raise ValueError("Backup media checksums are required.")
            with zipfile.ZipFile(path) as archive:
                expected_database = f"database/{self.store.db_path.name}"
                with (
                    archive.open(expected_database) as source,
                    extracted.open("wb") as target,
                ):
                    _, database_digest = _copy_bounded(
                        source, target, MAX_DATABASE_BYTES
                    )
                if database_digest != dry_run["manifest"]["database_sha256"]:
                    raise ValueError("Backup database checksum mismatch.")
                # Stage and verify every media entry before anything is replaced,
                # so a bad entry leaves the current data untouched.
                total = 0
                seen: set[str] = set()
                for info in archive.infolist():
                    if not info.filename.startswith("media/") or info.is_dir():
                        continue
                    rel = _safe_media_relpath(info.filename)
                    if rel is None or rel in seen:
                        raise ValueError(
                            f"Backup archive has an unsafe media entry: {info.filename!r}"
                        )
                    seen.add(rel)
                    if stat.S_ISLNK(info.external_attr >> 16):
                        raise ValueError(
                            f"Backup archive has a symlink media entry: {info.filename!r}"
                        )
                    destination = (staged_media / rel).resolve()
                    if staged_media.resolve() not in destination.parents:
                        raise ValueError(
                            f"Backup archive media entry escapes media/: {info.filename!r}"
                        )
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(info) as source, destination.open("wb") as target:
                        size, digest = _copy_bounded(
                            source,
                            target,
                            min(MAX_MEDIA_FILE_BYTES, MAX_MEDIA_TOTAL_BYTES - total),
                        )
                    total += size
                    if checksums.get(rel) != digest:
                        raise ValueError(
                            f"Backup media checksum mismatch: {info.filename!r}"
                        )
                    media_restored += 1
                if set(checksums) - seen:
                    raise ValueError(
                        "Backup archive is missing media files listed in its manifest."
                    )
            with closing(sqlite3.connect(extracted)) as candidate:
                if candidate.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise ValueError("Backup database failed its integrity check.")
            # Upgrade the staged copy first: one this version cannot open must
            # not replace the current data.
            try:
                OpenAgentStore(extracted)
            except (MigrationError, sqlite3.DatabaseError) as exc:
                raise ValueError(
                    f"Backup database cannot be used by this version: {exc}"
                ) from exc
            damaged = False
            if self.store.db_path.exists():
                try:
                    _copy_database(self.store.db_path, safety_copy)
                except sqlite3.DatabaseError as exc:
                    if type(exc) is not sqlite3.DatabaseError:
                        raise  # locked or I/O trouble, not a damaged file
                    # A damaged database cannot be copied by SQLite: keep its bytes.
                    damaged = True
                    shutil.copy2(self.store.db_path, safety_copy)
                    wal = self.store.db_path.with_name(self.store.db_path.name + "-wal")
                    if wal.exists():
                        shutil.copy2(
                            wal, safety_copy.with_name(safety_copy.name + "-wal")
                        )
            # No reused connection may carry a view of the replaced database forward.
            self.store.close_connections()
            # Overwriting the file bytes would leave a stale WAL to be replayed
            # over the restored data; SQLite's backup API replaces it safely.
            try:
                if damaged:
                    _discard_sidecars(self.store.db_path)
                    os.replace(extracted, self.store.db_path)
                else:
                    _copy_database(extracted, self.store.db_path)
            except BaseException as primary:
                if safety_copy.exists():
                    try:
                        self.store.close_connections()
                        # A failed copy may have left a non-SQLite destination.
                        # Rebuild from the safety snapshot in a fresh file,
                        # then replace the damaged main file after discarding
                        # sidecars from the abandoned destination generation.
                        rollback_stage = Path(scratch) / "rollback.sqlite3"
                        _copy_database(safety_copy, rollback_stage)
                        _discard_sidecars(self.store.db_path)
                        os.replace(rollback_stage, self.store.db_path)
                    except Exception as rollback_error:
                        primary.add_note(f"Database rollback failed: {rollback_error}")
                raise
            if dry_run["manifest"]["include_media"]:
                # Swap the media directory by rename; keep the old one as a safety copy.
                old_media = (
                    self.backup_dir / f"pre-restore-media-{stamp}-{uuid4().hex[:8]}"
                )
                moved_old = False
                try:
                    staged_media.mkdir(exist_ok=True)
                    if media_dir.exists():
                        os.replace(media_dir, old_media)
                        moved_old = True
                    media_dir.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged_media, media_dir)
                except BaseException as primary:
                    if moved_old and not media_dir.exists():
                        try:
                            os.replace(old_media, media_dir)
                        except Exception as rollback_error:
                            primary.add_note(f"Media rollback failed: {rollback_error}")
                    if safety_copy.exists():
                        try:
                            _copy_database(safety_copy, self.store.db_path)
                        except Exception as rollback_error:
                            primary.add_note(
                                f"Database rollback failed: {rollback_error}"
                            )
                    raise
        self.store.close_connections()
        self.store.initialize()
        self.store.add_audit_event(
            AuditEvent(
                actor="backup-restore",
                action="backup.restore",
                resource=f"backup:{path.name}",
                project=str(dry_run["manifest"].get("project", "default")),
                metadata={
                    "safety_copy": str(safety_copy) if safety_copy.exists() else ""
                },
            )
        )
        return {
            "restored": True,
            "media_restored": media_restored,
            "archive": str(path),
            "safety_copy": str(safety_copy) if safety_copy.exists() else "",
        }

    def _resolve_backup_path(self, archive_path: str | Path) -> Path:
        path = Path(archive_path)
        if not path.is_absolute():
            path = self.backup_dir / path
        path = path.resolve()
        if not path.exists() or path.suffix.lower() != ".zip":
            raise FileNotFoundError(f"Backup archive not found: {archive_path}")
        return path

    def _inspect_archive(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) > MAX_ARCHIVE_ENTRIES:
                raise ValueError("Backup archive has too many entries.")
            if names.count("manifest.json") != 1:
                raise ValueError("Backup archive requires one manifest.json.")
            if archive.getinfo("manifest.json").file_size > MAX_MANIFEST_BYTES:
                raise ValueError("Backup manifest is too large.")
            with archive.open("manifest.json") as source:
                encoded = source.read(MAX_MANIFEST_BYTES + 1)
            if len(encoded) > MAX_MANIFEST_BYTES:
                raise ValueError("Backup manifest is too large.")
            manifest = json.loads(encoded.decode("utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Backup manifest must be a JSON object.")
        return manifest, names

    def _backup_record(self, path: Path) -> dict[str, Any]:
        try:
            manifest, names = self._inspect_archive(path)
        except Exception as exc:  # noqa: BLE001 - corrupted archives should still be visible
            manifest = {"error": str(exc)}
            names = []
        return {
            "name": path.name,
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "manifest": manifest,
            "entry_count": len(names),
        }
