"""Local image studio library, transforms, and audit records."""

from __future__ import annotations

import base64
import binascii
import json
import os
import stat
from io import BytesIO
from pathlib import Path
import struct
from typing import Any
from urllib.parse import quote
from uuid import uuid4

from openagent.infrastructure.persistence.models import AuditEvent, utc_now
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.files import atomic_write_bytes, is_within
from openagent.infrastructure.util.sql import like_escape
from openagent.infrastructure.util.hashing import sha256_hex
from openagent.infrastructure.util.limits import IMAGE_CONTENT_MAX_BYTES


MAX_TRANSFORM_PIXELS = 64_000_000
MAX_DENOISE_SIZE = 15
# Largest image the content route will send, and the only types it will name.
MAX_CONTENT_BYTES = IMAGE_CONTENT_MAX_BYTES
SERVED_IMAGE_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"}
)


class ImageStudio:
    """Owns local image assets and deterministic image operation records."""

    def __init__(self, store: OpenAgentStore) -> None:
        self.store = store
        self.media_root = self.store.data_dir / "image_studio"
        if not is_within(self.media_root, self.store.data_dir, allow_equal=False):
            raise ValueError("Image directory is outside the local data directory.")
        self.media_root = self.media_root.resolve()
        self.media_root.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def initialize(self) -> None:
        with self.store.session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS image_assets (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL DEFAULT 'default',
                    owner TEXT NOT NULL DEFAULT 'local',
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL DEFAULT 'application/octet-stream',
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    sha256 TEXT NOT NULL,
                    local_path TEXT NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_image_assets_project_owner
                    ON image_assets(project, owner, updated_at DESC);

                CREATE TABLE IF NOT EXISTS image_operations (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL DEFAULT 'default',
                    owner TEXT NOT NULL DEFAULT 'local',
                    asset_id TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    params_json TEXT NOT NULL DEFAULT '{}',
                    output_path TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'completed',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(asset_id) REFERENCES image_assets(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_image_operations_asset
                    ON image_operations(asset_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS image_albums (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS image_album_assets (
                    album_id TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(album_id, asset_id)
                );
                CREATE TABLE IF NOT EXISTS image_versions (
                    id TEXT PRIMARY KEY,
                    asset_id TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    local_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_image_versions_asset ON image_versions(asset_id, created_at DESC);
                """
            )

    def upload_asset(
        self,
        *,
        filename: str,
        content: bytes,
        project: str = "default",
        owner: str = "local",
        content_type: str = "",
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not content:
            raise ValueError("image content is required")
        if len(content) > MAX_CONTENT_BYTES:
            raise ValueError("image content exceeds the local image size limit")
        safe_name = safe_filename(filename or "image.bin")
        detected_type = sniff_image_type(content)
        if detected_type not in SERVED_IMAGE_TYPES:
            raise ValueError("image type is not supported by the local gallery")
        content_type = content_type or detect_content_type(safe_name, content)
        width, height = image_dimensions(content)
        asset_id = uuid4().hex
        now = utc_now()
        folder = self._asset_folder(project, owner)
        path = folder / f"{asset_id}-{safe_name}"
        atomic_write_bytes(path, content)
        digest = sha256_hex(content)
        try:
            with self.store.session() as connection:
                connection.execute(
                    """
                    INSERT INTO image_assets (
                        id, project, owner, filename, content_type, width, height, size_bytes,
                        sha256, local_path, tags_json, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        asset_id,
                        project,
                        owner,
                        safe_name,
                        content_type,
                        width,
                        height,
                        len(content),
                        digest,
                        str(path),
                        json.dumps(tags or []),
                        json.dumps(metadata or {}, sort_keys=True),
                        now,
                        now,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO image_versions (id, asset_id, operation, local_path, sha256, width, height, created_at)
                    VALUES (?, ?, 'upload', ?, ?, ?, ?, ?)
                    """,
                    (uuid4().hex, asset_id, str(path), digest, width, height, now),
                )
        except BaseException as primary:
            self._remove_uncommitted_file(path, primary)
            raise
        self.store.add_audit_event(
            AuditEvent(
                actor="image-studio",
                action="image.upload",
                resource=f"image:{asset_id}",
                project=project,
                metadata={
                    "owner": owner,
                    "filename": safe_name,
                    "sha256": digest,
                    "size_bytes": len(content),
                },
            )
        )
        return self.get_asset(asset_id, owner=owner)

    def library(
        self,
        *,
        project: str = "default",
        owner: str = "",
        query: str = "",
        tag: str = "",
        limit: int = 100,
    ) -> dict[str, Any]:
        clauses = ["project = ?"]
        args: list[Any] = [project]
        if owner:
            clauses.append("owner = ?")
            args.append(owner)
        if query:
            clauses.append(
                "(filename LIKE ? ESCAPE '!' OR metadata_json LIKE ? ESCAPE '!')"
            )
            needle = f"%{like_escape(query)}%"
            args.extend([needle, needle])
        if tag:
            # Match the whole tag as stored in the JSON list ("cat" must not find "category").
            clauses.append("tags_json LIKE ? ESCAPE '!'")
            args.append(f"%{like_escape(json.dumps(tag))}%")
        sql = (
            "SELECT * FROM image_assets WHERE "
            + " AND ".join(clauses)
            + " ORDER BY updated_at DESC LIMIT ?"
        )
        args.append(max(1, min(int(limit), 500)))
        with self.store.session() as connection:
            rows = connection.execute(sql, args).fetchall()
        assets = [asset_row(row) for row in rows]
        return {
            "assets": assets,
            "count": len(assets),
            "privacy_boundary": "Image files stay in the configured local image_studio media directory.",
        }

    def get_asset(
        self, asset_id: str, *, owner: str = "", project: str | None = None
    ) -> dict[str, Any]:
        with self.store.session() as connection:
            row = self._asset_row(connection, asset_id, owner=owner, project=project)
        return asset_row(row)

    def _internal_asset(
        self, asset_id: str, *, owner: str = "", project: str | None = None
    ) -> dict[str, Any]:
        """The asset including its server path. Never return this to a client."""
        with self.store.session() as connection:
            row = self._asset_row(connection, asset_id, owner=owner, project=project)
        return asset_row(row, internal=True)

    def read_content(
        self, asset_id: str, *, owner: str = "", project: str | None = None
    ) -> tuple[str, bytes] | None:
        """Verified bytes and sniffed image type of one owner-scoped asset, or None.

        None covers every failure (unknown, foreign, missing file, outside the
        media directory, too large, hash mismatch, not a servable image type) so
        callers cannot tell them apart and no path is disclosed.
        """
        try:
            with self.store.session() as connection:
                asset = asset_row(
                    self._asset_row(connection, asset_id, owner=owner, project=project),
                    internal=True,
                )
            local_path = Path(str(asset["local_path"]))
        except (KeyError, OSError, RuntimeError, ValueError):
            return None
        return read_verified_image(local_path, self.media_root, str(asset["sha256"]))

    def operations(
        self, asset_id: str, *, owner: str = "", project: str | None = None
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            asset = self._asset_row(connection, asset_id, owner=owner, project=project)
            rows = connection.execute(
                "SELECT * FROM image_operations WHERE asset_id = ? AND project = ? AND owner = ? ORDER BY created_at DESC",
                (asset_id, asset["project"], asset["owner"]),
            ).fetchall()
        return [operation_row(row) for row in rows]

    def rotate(
        self,
        asset_id: str,
        *,
        degrees: int = 90,
        owner: str = "",
        project: str | None = None,
    ) -> dict[str, Any]:
        degrees = int(degrees) % 360
        if degrees not in {0, 90, 180, 270}:
            raise ValueError("degrees must be one of 0, 90, 180, 270")
        return self.transform(
            asset_id,
            "rotate",
            owner=owner,
            project=project,
            params={"degrees": degrees},
        )

    def replace(
        self,
        asset_id: str,
        *,
        content: bytes,
        filename: str = "",
        content_type: str = "",
        owner: str = "",
        project: str | None = None,
    ) -> dict[str, Any]:
        if not content:
            raise ValueError("replacement image content is required")
        if len(content) > MAX_CONTENT_BYTES:
            raise ValueError("replacement image exceeds the local image size limit")
        if sniff_image_type(content) not in SERVED_IMAGE_TYPES:
            raise ValueError(
                "replacement image type is not supported by the local gallery"
            )
        with self.store.session() as connection:
            row = self._asset_row(connection, asset_id, owner=owner, project=project)
            asset = asset_row(row, internal=True)
            safe_name = safe_filename(filename or str(asset["filename"]))
            # A unique name keeps earlier replacements intact for undo.
            path = self._derived_path(
                Path(str(asset["local_path"])), f"replace-{uuid4().hex[:8]}"
            )
            width, height = image_dimensions(content)
            digest = sha256_hex(content)
            now = utc_now()
            try:
                atomic_write_bytes(path, content)
                updated = connection.execute(
                    """
                    UPDATE image_assets SET filename = ?, content_type = ?, width = ?, height = ?, size_bytes = ?,
                        sha256 = ?, local_path = ?, updated_at = ?
                    WHERE id = ? AND project = ? AND owner = ?
                    """,
                    (
                        safe_name,
                        content_type or detect_content_type(safe_name, content),
                        width,
                        height,
                        len(content),
                        digest,
                        str(path),
                        now,
                        asset_id,
                        asset["project"],
                        asset["owner"],
                    ),
                ).rowcount
                if updated != 1:
                    raise KeyError("image asset not found")
                connection.execute(
                    "INSERT INTO image_versions (id, asset_id, operation, local_path, sha256, width, height, created_at) VALUES (?, ?, 'replace', ?, ?, ?, ?, ?)",
                    (uuid4().hex, asset_id, str(path), digest, width, height, now),
                )
            except BaseException as primary:
                self._remove_uncommitted_file(path, primary)
                raise
        updated = self.get_asset(asset_id, owner=owner, project=project)
        operation = self._record_operation(
            asset_id,
            project=str(updated["project"]),
            owner=str(updated["owner"]),
            operation="replace",
            params={"filename": updated["filename"], "sha256": updated["sha256"]},
            output_path=path,
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="image-studio",
                action="image.replace",
                resource=f"image:{asset_id}",
                project=str(updated["project"]),
                metadata={"owner": updated["owner"], "sha256": updated["sha256"]},
            )
        )
        return {"asset": updated, "operation": operation}

    def upscale(
        self,
        asset_id: str,
        *,
        scale: int = 2,
        owner: str = "",
        project: str | None = None,
    ) -> dict[str, Any]:
        scale = max(1, min(int(scale), 8))
        return self.transform(
            asset_id, "upscale", owner=owner, project=project, params={"scale": scale}
        )

    def create_album(
        self,
        name: str,
        *,
        project: str = "default",
        owner: str = "local",
        description: str = "",
    ) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise ValueError("album name is required")
        album_id = uuid4().hex
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                "INSERT INTO image_albums (id, project, owner, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (album_id, project, owner, name, description, now, now),
            )
        return {
            "id": album_id,
            "project": project,
            "owner": owner,
            "name": name,
            "description": description,
            "created_at": now,
        }

    def albums(
        self, *, project: str = "default", owner: str = ""
    ) -> list[dict[str, Any]]:
        query = "SELECT a.*, COUNT(aa.asset_id) AS asset_count FROM image_albums a LEFT JOIN image_album_assets aa ON aa.album_id = a.id WHERE a.project = ?"
        values: list[Any] = [project]
        if owner:
            query += " AND a.owner = ?"
            values.append(owner)
        query += " GROUP BY a.id ORDER BY a.updated_at DESC"
        with self.store.session() as connection:
            rows = connection.execute(query, values).fetchall()
        return [{**dict(row), "asset_count": int(row["asset_count"])} for row in rows]

    def add_to_album(
        self,
        album_id: str,
        asset_id: str,
        *,
        owner: str = "",
        project: str | None = None,
    ) -> dict[str, Any]:
        asset = self.get_asset(asset_id, owner=owner, project=project)
        with self.store.session() as connection:
            album = connection.execute(
                "SELECT * FROM image_albums WHERE id = ?", (album_id,)
            ).fetchone()
            if album is None:
                raise KeyError("album not found")
            if (owner and album["owner"] != owner) or (
                project is not None and album["project"] != project
            ):
                raise KeyError("album not found")
            if album["project"] != asset["project"] or album["owner"] != asset["owner"]:
                raise KeyError("album or image asset not found")
            connection.execute(
                "INSERT OR IGNORE INTO image_album_assets (album_id, asset_id, created_at) VALUES (?, ?, ?)",
                (album_id, asset_id, utc_now()),
            )
            connection.execute(
                "UPDATE image_albums SET updated_at = ? WHERE id = ? AND project = ? AND owner = ?",
                (utc_now(), album_id, album["project"], album["owner"]),
            )
        return {"album_id": album_id, "asset": asset}

    def edit_metadata(
        self,
        asset_id: str,
        *,
        owner: str = "",
        filename: str = "",
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        favorite: bool | None = None,
        project: str | None = None,
    ) -> dict[str, Any]:
        asset = self.get_asset(asset_id, owner=owner, project=project)
        new_metadata = {**asset["metadata"], **(metadata or {})}
        if favorite is not None:
            new_metadata["favorite"] = bool(favorite)
        clean_tags = list(
            dict.fromkeys(
                str(tag).strip().lower()
                for tag in (tags if tags is not None else asset["tags"])
                if str(tag).strip()
            )
        )
        with self.store.session() as connection:
            updated = connection.execute(
                "UPDATE image_assets SET filename = ?, tags_json = ?, metadata_json = ?, updated_at = ? WHERE id = ? AND project = ? AND owner = ?",
                (
                    safe_filename(filename) if filename else asset["filename"],
                    json.dumps(clean_tags),
                    json.dumps(new_metadata, sort_keys=True),
                    utc_now(),
                    asset_id,
                    asset["project"],
                    asset["owner"],
                ),
            ).rowcount
            if updated != 1:
                raise KeyError("image asset not found")
        return self.get_asset(asset_id, owner=owner, project=project)

    def batch_tag(
        self,
        asset_ids: list[str],
        tags: list[str],
        *,
        owner: str = "",
        replace: bool = False,
        project: str | None = None,
    ) -> dict[str, Any]:
        clean_ids = list(
            dict.fromkeys(str(item).strip() for item in asset_ids if str(item).strip())
        )
        clean_tags = list(
            dict.fromkeys(str(tag).strip().lower() for tag in tags if str(tag).strip())
        )
        if not clean_ids:
            raise ValueError("asset_ids must contain at least one image.")
        if not clean_tags and not replace:
            raise ValueError("tags must contain at least one tag.")
        updated = []
        for asset_id in clean_ids:
            asset = self.get_asset(asset_id, owner=owner, project=project)
            next_tags = (
                clean_tags
                if replace
                else list(dict.fromkeys([*asset["tags"], *clean_tags]))
            )
            updated.append(
                self.edit_metadata(
                    asset_id, owner=owner, project=project, tags=next_tags
                )
            )
        project = updated[0]["project"]
        self.store.add_audit_event(
            AuditEvent(
                actor="image-studio",
                action="image.tags.batch",
                resource=f"images:{len(updated)}",
                project=project,
                metadata={
                    "owner": owner,
                    "asset_ids": clean_ids,
                    "tags": clean_tags,
                    "replace": replace,
                },
            )
        )
        return {
            "updated": updated,
            "count": len(updated),
            "tags": clean_tags,
            "replace": replace,
        }

    def deduplicate(
        self, *, project: str = "default", owner: str = ""
    ) -> dict[str, Any]:
        library = self.library(project=project, owner=owner, limit=500)["assets"]
        groups: dict[str, list[dict[str, Any]]] = {}
        for asset in library:
            groups.setdefault(asset["sha256"], []).append(asset)
        duplicates = [items for items in groups.values() if len(items) > 1]
        return {
            "groups": duplicates,
            "duplicate_assets": sum(len(items) - 1 for items in duplicates),
        }

    def versions(
        self, asset_id: str, *, owner: str = "", project: str | None = None
    ) -> list[dict[str, Any]]:
        return [
            public_version(row)
            for row in self._version_rows(asset_id, owner=owner, project=project)
        ]

    def _version_rows(
        self, asset_id: str, *, owner: str = "", project: str | None = None
    ) -> list[dict[str, Any]]:
        asset = self.get_asset(asset_id, owner=owner, project=project)
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT v.* FROM image_versions v JOIN image_assets a ON a.id = v.asset_id "
                "WHERE v.asset_id = ? AND a.project = ? AND a.owner = ? ORDER BY v.rowid DESC",
                (asset_id, asset["project"], asset["owner"]),
            ).fetchall()
        return [dict(row) for row in rows]

    def undo(
        self, asset_id: str, *, owner: str = "", project: str | None = None
    ) -> dict[str, Any]:
        asset = self.get_asset(asset_id, owner=owner, project=project)
        versions = self._version_rows(asset_id, owner=owner, project=project)
        if len(versions) < 2:
            raise ValueError("No prior image version is available.")
        current, previous = versions[0], versions[1]
        path = Path(previous["local_path"])
        verified = read_verified_image(path, self.media_root, str(previous["sha256"]))
        if verified is None:
            raise ValueError("Prior image version is missing or invalid.")
        content_type, content = verified
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            latest = connection.execute(
                "SELECT id FROM image_versions WHERE asset_id = ? ORDER BY rowid DESC LIMIT 1",
                (asset_id,),
            ).fetchone()
            if not latest or latest["id"] != current["id"]:
                raise ValueError("Image changed while undo was being prepared.")
            connection.execute(
                "DELETE FROM image_versions WHERE id = ? AND asset_id = ?",
                (current["id"], asset_id),
            )
            updated = connection.execute(
                "UPDATE image_assets SET local_path = ?, content_type = ?, sha256 = ?, width = ?, height = ?, size_bytes = ?, updated_at = ? WHERE id = ? AND project = ? AND owner = ?",
                (
                    str(path),
                    content_type,
                    previous["sha256"],
                    previous["width"],
                    previous["height"],
                    len(content),
                    utc_now(),
                    asset_id,
                    asset["project"],
                    asset["owner"],
                ),
            ).rowcount
            if updated != 1:
                raise KeyError("image asset not found")
        return {
            "asset": self.get_asset(asset_id, owner=owner, project=project),
            "restored_version": public_version(previous),
        }

    def transform(
        self,
        asset_id: str,
        operation: str,
        *,
        owner: str = "",
        params: dict[str, Any] | None = None,
        mask: bytes | None = None,
        project: str | None = None,
    ) -> dict[str, Any]:
        from PIL import Image, ImageEnhance, ImageFilter, ImageOps

        params = params or {}
        supported = {
            "rotate",
            "upscale",
            "inpaint",
            "remove-background",
            "restore",
            "style",
            "sharpen",
            "denoise",
        }
        if operation not in supported:
            raise ValueError(f"Unsupported image operation '{operation}'.")
        if operation == "rotate" and int(params.get("degrees", 90)) % 360 not in {
            0,
            90,
            180,
            270,
        }:
            raise ValueError("degrees must be one of 0, 90, 180, 270")
        asset = self._internal_asset(asset_id, owner=owner, project=project)
        source = Path(asset["local_path"])
        verified = read_verified_image(source, self.media_root, str(asset["sha256"]))
        if verified is None:
            raise ValueError("Source image is missing or invalid.")
        try:
            image = Image.open(BytesIO(verified[1]))
        except OSError as exc:
            raise ValueError("Source image is damaged and cannot be decoded.") from exc
        if image.width * image.height > MAX_TRANSFORM_PIXELS:
            raise ValueError("Image is too large to transform locally.")
        try:
            image = image.convert("RGBA")
        except OSError as exc:
            raise ValueError("Source image is damaged and cannot be decoded.") from exc
        if operation == "rotate":
            image = image.rotate(-int(params.get("degrees", 90)), expand=True)
        elif operation == "upscale":
            scale = max(1, min(int(params.get("scale", 2)), 8))
            if image.width * image.height * scale * scale > MAX_TRANSFORM_PIXELS:
                raise ValueError("Upscaled image would be too large.")
            image = image.resize(
                (image.width * scale, image.height * scale), Image.Resampling.LANCZOS
            )
        elif operation == "inpaint":
            if not mask:
                raise ValueError("inpainting requires a local mask image")
            if len(mask) > MAX_CONTENT_BYTES:
                raise ValueError("Mask image is too large.")
            with Image.open(BytesIO(mask)) as mask_source:
                if mask_source.width * mask_source.height > MAX_TRANSFORM_PIXELS:
                    raise ValueError("Mask image is too large.")
                mask_image = mask_source.convert("L").resize(image.size)
            replacement = image.filter(
                ImageFilter.GaussianBlur(radius=max(2, int(params.get("radius", 8))))
            )
            image = Image.composite(replacement, image, mask_image)
        elif operation == "remove-background":
            pixels = image.load()
            background = image.getpixel((0, 0))[:3]
            threshold = max(5, min(int(params.get("threshold", 36)), 180))
            for y in range(image.height):
                for x in range(image.width):
                    color = pixels[x, y]
                    distance = (
                        sum(
                            (int(color[index]) - int(background[index])) ** 2
                            for index in range(3)
                        )
                        ** 0.5
                    )
                    if distance <= threshold:
                        pixels[x, y] = (*color[:3], 0)
        elif operation == "restore":
            image = (
                ImageOps.autocontrast(image.convert("RGB"))
                .filter(ImageFilter.MedianFilter(3))
                .filter(ImageFilter.UnsharpMask(2, 150, 3))
                .convert("RGBA")
            )
        elif operation == "style":
            preset = str(params.get("preset", "vivid"))
            if preset == "mono":
                image = ImageOps.grayscale(image).convert("RGBA")
            elif preset == "warm":
                rgb = image.convert("RGB")
                red, green, blue = rgb.split()
                image = Image.merge(
                    "RGB",
                    (
                        red.point(lambda v: min(255, int(v * 1.08))),
                        green,
                        blue.point(lambda v: int(v * 0.88)),
                    ),
                ).convert("RGBA")
            else:
                image = ImageEnhance.Color(
                    ImageEnhance.Contrast(
                        image,
                    ).enhance(1.08)
                ).enhance(1.25)
        elif operation == "sharpen":
            image = image.filter(ImageFilter.UnsharpMask(2, 180, 2))
        elif operation == "denoise":
            # The filter's cost grows with the square of the window, so the caller cannot name any size.
            size = max(3, min(int(params.get("size", 3)), MAX_DENOISE_SIZE)) | 1
            image = image.filter(ImageFilter.MedianFilter(size))
        output = self._derived_path(
            source, f"{operation}-{uuid4().hex[:8]}"
        ).with_suffix(".png")
        try:
            image.save(output, format="PNG", optimize=True)
        except BaseException as primary:
            self._remove_uncommitted_file(output, primary)
            raise
        return self._commit_derivative(
            asset, operation, params, output, image.width, image.height
        )

    def _commit_derivative(
        self,
        asset: dict[str, Any],
        operation: str,
        params: dict[str, Any],
        output: Path,
        width: int,
        height: int,
    ) -> dict[str, Any]:
        try:
            output_size = output.stat().st_size
            if not 0 < output_size <= MAX_CONTENT_BYTES:
                raise ValueError("transformed image exceeds the local image size limit")
            digest = sha256_hex(output.read_bytes())
            now = utc_now()
            with self.store.session() as connection:
                updated = connection.execute(
                    "UPDATE image_assets SET local_path = ?, content_type = 'image/png', width = ?, height = ?, size_bytes = ?, sha256 = ?, updated_at = ? WHERE id = ? AND project = ? AND owner = ? AND sha256 = ? AND local_path = ?",
                    (
                        str(output),
                        width,
                        height,
                        output_size,
                        digest,
                        now,
                        asset["id"],
                        asset["project"],
                        asset["owner"],
                        asset["sha256"],
                        asset["local_path"],
                    ),
                ).rowcount
                if updated != 1:
                    raise ValueError(
                        "Image changed while the operation was being prepared."
                    )
                connection.execute(
                    "INSERT INTO image_versions (id, asset_id, operation, local_path, sha256, width, height, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        uuid4().hex,
                        asset["id"],
                        operation,
                        str(output),
                        digest,
                        width,
                        height,
                        now,
                    ),
                )
        except BaseException as primary:
            self._remove_uncommitted_file(output, primary)
            raise
        operation_record = self._record_operation(
            asset["id"],
            project=asset["project"],
            owner=asset["owner"],
            operation=operation,
            params=params,
            output_path=output,
        )
        return {
            "asset": self.get_asset(
                asset["id"], owner=asset["owner"], project=asset["project"]
            ),
            "operation": operation_record,
        }

    @staticmethod
    def _remove_uncommitted_file(path: Path, primary: BaseException) -> None:
        """Remove bytes that failed to acquire their owning database row."""
        try:
            path.unlink(missing_ok=True)
        except OSError as cleanup:
            primary.add_note(f"Uncommitted image file cleanup failed: {cleanup}")

    def decode_base64(self, value: str) -> bytes:
        try:
            return base64.b64decode(value.encode("ascii"), validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("content_base64 must be valid base64") from exc

    def _asset_folder(self, project: str, owner: str) -> Path:
        folder = (
            self.media_root
            / safe_filename(project or "default")
            / safe_filename(owner or "local")
        ).resolve()
        if not is_within(folder, self.media_root, allow_equal=False):
            raise ValueError("Image directory is outside the local image store.")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _derived_path(self, source: Path, label: str) -> Path:
        source = source.resolve()
        if not is_within(source, self.media_root, allow_equal=False):
            raise ValueError("Image path is outside the local image store.")
        # Derive from a bounded stem: names that grow with every edit eventually
        # exceed the filesystem's name/path limits.
        return source.with_name(f"{source.stem[:48]}-{label}{source.suffix or '.bin'}")

    def _record_operation(
        self,
        asset_id: str,
        *,
        project: str,
        owner: str,
        operation: str,
        params: dict[str, Any],
        output_path: Path,
    ) -> dict[str, Any]:
        operation_id = uuid4().hex
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO image_operations (
                    id, project, owner, asset_id, operation, params_json, output_path, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'completed', ?)
                """,
                (
                    operation_id,
                    project,
                    owner,
                    asset_id,
                    operation,
                    json.dumps(params, sort_keys=True),
                    str(output_path),
                    utc_now(),
                ),
            )
            row = connection.execute(
                "SELECT * FROM image_operations WHERE id = ?", (operation_id,)
            ).fetchone()
        self.store.add_audit_event(
            AuditEvent(
                actor="image-studio",
                action=f"image.{operation}",
                resource=f"image:{asset_id}",
                project=project,
                metadata={
                    "owner": owner,
                    "operation_id": operation_id,
                    "output_path": str(output_path),
                },
            )
        )
        return operation_row(row)

    def _asset_row(
        self,
        connection: Any,
        asset_id: str,
        *,
        owner: str = "",
        project: str | None = None,
    ) -> Any:
        clauses = ["id = ?"]
        values: list[Any] = [asset_id]
        if project is not None:
            clauses.append("project = ?")
            values.append(project)
        if owner:
            clauses.append("owner = ?")
            values.append(owner)
        row = connection.execute(
            "SELECT * FROM image_assets WHERE " + " AND ".join(clauses), values
        ).fetchone()
        if row is None:
            raise KeyError("image asset not found")
        return row


def read_verified_image(
    path: Path, root: Path, sha256: str
) -> tuple[str, bytes] | None:
    """Sniffed image type and bytes of a stored file, or None; the one image-serving check.

    None covers a missing file, one outside ``root``, an oversize file, a hash that is not
    ``sha256`` and a type that is not servable, so callers cannot tell them apart.
    """
    try:
        resolved = path.resolve(strict=True)
        if not is_within(resolved, root, allow_equal=False) or not resolved.is_file():
            return None
        with resolved.open("rb") as source:
            before = os.fstat(source.fileno())
            if (
                not stat.S_ISREG(before.st_mode)
                or not 0 < before.st_size <= MAX_CONTENT_BYTES
            ):
                return None
            data = source.read(before.st_size + 1)
            after = os.fstat(source.fileno())
        current = resolved.stat()

        def stamp(info: os.stat_result) -> tuple[int, int, int, int]:
            return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

        if (
            len(data) != before.st_size
            or stamp(before) != stamp(after)
            or stamp(before) != stamp(current)
        ):
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    if not data or sha256_hex(data) != sha256:
        return None
    content_type = sniff_image_type(data)
    return (content_type, data) if content_type in SERVED_IMAGE_TYPES else None


def public_version(version: dict[str, Any]) -> dict[str, Any]:
    """A version row without the server path of its file."""
    return {key: value for key, value in version.items() if key != "local_path"}


def asset_row(row: Any, *, internal: bool = False) -> dict[str, Any]:
    """An asset as JSON. ``internal`` keeps the server file path for in-process callers only."""
    asset = {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "filename": row["filename"],
        "content_type": row["content_type"],
        "width": int(row["width"]),
        "height": int(row["height"]),
        "size_bytes": int(row["size_bytes"]),
        "sha256": row["sha256"],
        "thumbnail_url": f"/api/gallery/{quote(str(row['id']), safe='')}/content"
        f"?project={quote(str(row['project']), safe='')}&v={str(row['sha256'])[:12]}",
        "tags": json.loads(row["tags_json"] or "[]"),
        "metadata": json.loads(row["metadata_json"] or "{}"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    if internal:
        asset["local_path"] = row["local_path"]
    return asset


def operation_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "asset_id": row["asset_id"],
        "operation": row["operation"],
        "params": json.loads(row["params_json"] or "{}"),
        "status": row["status"],
        "created_at": row["created_at"],
    }


def safe_filename(value: str) -> str:
    cleaned = "".join(
        ch if ch.isalnum() or ch in "._-" else "_" for ch in value.strip()
    )
    return cleaned.strip("._") or "asset"


def sniff_image_type(content: bytes) -> str:
    """The image type the bytes themselves declare, or an empty string."""
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return "image/webp"
    if content.startswith(b"BM"):
        return "image/bmp"
    return ""


def detect_content_type(filename: str, content: bytes) -> str:
    lower = filename.lower()
    if content.startswith(b"\x89PNG\r\n\x1a\n") or lower.endswith(".png"):
        return "image/png"
    if content.startswith(b"\xff\xd8") or lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if content.startswith(b"GIF8") or lower.endswith(".gif"):
        return "image/gif"
    if lower.endswith(".webp"):
        return "image/webp"
    if content.startswith(b"BM") or lower.endswith(".bmp"):
        return "image/bmp"
    return "application/octet-stream"


def image_dimensions(content: bytes) -> tuple[int, int]:
    if content.startswith(b"\x89PNG\r\n\x1a\n") and len(content) >= 24:
        return struct.unpack(">II", content[16:24])
    if content.startswith(b"\xff\xd8"):
        index = 2
        while index + 9 < len(content):
            if content[index] != 0xFF:
                index += 1
                continue
            marker = content[index + 1]
            length = int.from_bytes(content[index + 2 : index + 4], "big")
            if marker in {0xC0, 0xC1, 0xC2, 0xC3} and index + 9 < len(content):
                height = int.from_bytes(content[index + 5 : index + 7], "big")
                width = int.from_bytes(content[index + 7 : index + 9], "big")
                return width, height
            index += max(length + 2, 2)
    # GIF, WebP, BMP and the other JPEG frame types: Pillow reads the header only.
    try:
        from PIL import Image

        with Image.open(BytesIO(content)) as image:
            return image.size
    except Exception:
        return 0, 0
