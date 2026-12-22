"""One home for atomic file writes, file hashing and filename sanitising."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4


@contextmanager
def atomic_open(
    path: str | os.PathLike[str], mode: str = "wb", *, encoding: str = "utf-8"
) -> Iterator[Any]:
    """Write *path* through a sibling temporary file and swap it in.

    The temporary file is created exclusively next to the target (so the swap
    stays on one volume), flushed and fsynced, then moved with ``os.replace``.
    A crash or an exception in the body never leaves a truncated target, and
    the temporary file is always removed. ``mode`` is ``"wb"`` or ``"w"``.
    """
    if mode not in {"wb", "w"}:
        raise ValueError("atomic_open mode must be 'wb' or 'w'")
    target = Path(path)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    failed = False
    created = False
    try:
        with open(
            temporary,
            "xb" if mode == "wb" else "x",
            **({} if mode == "wb" else {"encoding": encoding}),
        ) as handle:
            created = True
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        failed = True
        raise
    finally:
        try:
            if created:
                temporary.unlink(missing_ok=True)
        except OSError:
            if not failed:
                raise


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Atomically replace *path* with *data* (fsynced)."""
    with atomic_open(path, "wb") as handle:
        handle.write(data)


def atomic_write_text(
    path: str | os.PathLike[str], text: str, *, encoding: str = "utf-8"
) -> None:
    """Atomically replace *path* with *text* (fsynced)."""
    with atomic_open(path, "w", encoding=encoding) as handle:
        handle.write(text)


def atomic_write_json(
    path: str | os.PathLike[str], payload: Any, **dump_kwargs: Any
) -> None:
    """Atomically replace *path* with ``json.dump(payload, **dump_kwargs)``.

    The JSON is streamed to the temporary file, so a large payload is never
    held as one string.
    """
    with atomic_open(path, "w") as handle:
        json.dump(payload, handle, **dump_kwargs)


def sha256_file(path: str | os.PathLike[str], *, chunk_size: int = 1024 * 1024) -> str:
    """Hex SHA-256 of a file, read in bounded chunks."""
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_filename(
    value: str,
    *,
    extra: str = "",
    strip: str = "._",
    fallback: str = "",
    max_tail: int | None = None,
) -> str:
    """Reduce *value* to plain ASCII filename characters.

    Runs of anything but letters, digits, ``_ . -`` (and the *extra* characters)
    become one ``_``. ``:`` and path separators never survive, so the result
    cannot name an NTFS alternate stream or leave its folder. *strip* is
    trimmed from both ends, the last *max_tail* characters are kept, and
    *fallback* is returned when nothing is left.
    """
    allowed_extra = "".join(
        ch
        for ch in extra
        if ch.isascii() and ch.isprintable() and ch not in '<>:"/\\|?*'
    )
    text = re.sub(
        r"[^A-Za-z0-9_." + re.escape(allowed_extra) + r"-]+", "_", value
    ).strip(strip)
    if max_tail is not None:
        if type(max_tail) is not int or max_tail < 0:
            raise ValueError("max_tail must be a nonnegative integer")
        text = text[-max_tail:] if max_tail else ""
    return text or fallback


def is_within(
    path: str | os.PathLike[str],
    root: str | os.PathLike[str],
    *,
    allow_equal: bool = True,
) -> bool:
    """True when *path* lies inside *root* after both are resolved.

    Symbolic links and ``..`` are resolved (not strictly) before the comparison,
    so a link or traversal that leaves *root* is rejected. ``allow_equal=False``
    requires *path* to be strictly below *root*.
    """
    resolved, base = Path(path).resolve(), Path(root).resolve()
    if resolved == base:
        return allow_equal
    return base in resolved.parents


def is_link(path: str | os.PathLike[str]) -> bool:
    """Whether ``path`` is a symbolic link, junction or other reparse point leading elsewhere.

    ``Path.is_symlink`` is False for a Windows junction, and ``os.walk`` enters one,
    so a tree walk that must stay inside a folder checks entries with this instead.
    """
    try:
        details = os.lstat(path)
    except OSError:
        return False
    # Name-surrogate tags only: cloud-storage placeholders are ordinary files.
    return stat.S_ISLNK(details.st_mode) or bool(
        getattr(details, "st_reparse_tag", 0) & 0x20000000
    )


def read_or_create_secret(path: str | os.PathLike[str], make: Any = None) -> str:
    """Return the secret stored in *path*, creating it once if absent.

    The one implementation of "a key kept in its own owner-only file". A new
    secret is written to a private temporary file (mode 0o600) and linked into
    place, so the file appears complete or not at all; if two starters race,
    the link of the loser fails and both read the winner's value. ``make``
    produces the secret text (default: 48 random url-safe bytes).
    """
    import secrets

    target = Path(path)
    try:
        details = os.lstat(target)
    except FileNotFoundError:
        temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        descriptor = os.open(
            str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
        try:
            with os.fdopen(descriptor, "w", encoding="ascii") as handle:
                handle.write(make() if make else secrets.token_urlsafe(48))
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, target)
            except FileExistsError:
                pass
        finally:
            temporary.unlink(missing_ok=True)
        details = os.lstat(target)
    if is_link(target) or not stat.S_ISREG(details.st_mode):
        raise RuntimeError(f"secret file {target.name} must be a regular file")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(str(target), flags)
    with os.fdopen(descriptor, "rb") as handle:
        opened = os.fstat(handle.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise RuntimeError(f"secret file {target.name} must be a regular file")
        if (opened.st_dev, opened.st_ino) != (details.st_dev, details.st_ino):
            raise RuntimeError(f"secret file {target.name} changed while being opened")
        raw = handle.read(16_385)
    if len(raw) > 16_384:
        raise RuntimeError(f"secret file {target.name} exceeds its size limit")
    try:
        value = raw.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"secret file {target.name} is not ASCII text") from exc
    if not value:
        raise RuntimeError(f"secret file {target.name} is empty")
    return value


def prune_files(
    directory: str | os.PathLike[str],
    pattern: str = "*",
    *,
    keep: int = 200,
    max_total_bytes: int | None = None,
) -> int:
    """Delete the oldest files in *directory* matching *pattern* beyond a cap.

    Keeps at most the *keep* newest files (by modification time) and, when
    *max_total_bytes* is given, drops further old files until the total fits;
    the newest file always survives. Links and folders are never touched.
    Returns the number of files deleted.
    """
    entries: list[tuple[float, int, Path]] = []
    for path in Path(directory).glob(pattern):
        try:
            if is_link(path) or not path.is_file():
                continue
            details = path.stat()
        except OSError:
            continue
        entries.append((details.st_mtime, details.st_size, path))
    entries.sort(key=lambda item: (item[0], item[2].name), reverse=True)
    total = 0
    deleted = 0
    for index, (_, size, path) in enumerate(entries):
        # Count only files that remain. A removed old file cannot keep the
        # running total over budget and cause every later file to be removed.
        over_count = index >= max(1, int(keep))
        over_bytes = (
            max_total_bytes is not None and total + size > max_total_bytes and index > 0
        )
        if over_count or over_bytes:
            try:
                path.unlink()
                deleted += 1
            except OSError:
                total += size
        else:
            total += size
    return deleted


def file_stamp(info: os.stat_result, *, with_ctime: bool = False) -> tuple[int, ...]:
    """Identity of a file from its ``stat`` result, to detect it changing between reads.

    ``(device, inode, size, mtime_ns)``, plus ``ctime_ns`` when ``with_ctime`` is set.
    """
    stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    return stamp + (info.st_ctime_ns,) if with_ctime else stamp
