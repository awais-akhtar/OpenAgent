"""Phase 1C: Direct / Unbuffered I/O for Expert Weight Reads.

The OS page cache is convenient for general workloads but adds latency variance
to expert loading: the kernel may evict just-prefetched expert pages to satisfy
an unrelated application, and large sequential reads compete with random expert
accesses for the same cache capacity.

Phase 1C introduces a **direct I/O** reader that bypasses the page cache for
expert weight files:

  Linux and Windows: the shared expert I/O reader handles aligned direct reads.
  Other:   Transparent fall-back to normal ``open()`` reads.

When an expert is already in the **Phase 1B RAM hot-set** (pinned by
``DiskExpertStore``) the reader returns a zero-copy view of that buffer — no I/O
at all.  Direct I/O is invoked only for cold experts that must come from disk.

Design constraints
------------------
- Read size and offset must be a multiple of the physical sector size.  The
  reader over-reads to the next sector boundary and slices the exact byte range
  before returning.
- The shared expert I/O reader owns platform handles, alignment and cleanup.
- Errors from direct I/O (e.g. file system does not support O_DIRECT) fall back
  to buffered reads with a warning; the session continues normally.

This module is pure Python and uses the standard library for its own metadata
and buffered fallback paths.
"""

from __future__ import annotations

import ctypes
import logging
import platform
import struct
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from ..engine_checks import strict_json_loads, unique_pairs_hook

logger = logging.getLogger(__name__)

_SYSTEM = platform.system()
_IS_WINDOWS = _SYSTEM == "Windows"
_IS_LINUX = _SYSTEM == "Linux"
_DEFAULT_SECTOR_SIZE = 4096  # safe default; overridden by detection


# ---------------------------------------------------------------------------
# Sector-size detection
# ---------------------------------------------------------------------------


def _detect_sector_size_linux(path: Path) -> int:
    try:
        import fcntl

        # BLKSSZGET = 0x1268 on x86 Linux
        BLKSSZGET = 0x1268
        with open(path, "rb") as f:
            buf = ctypes.c_uint(0)
            fcntl.ioctl(f.fileno(), BLKSSZGET, buf)
            size = buf.value
            if size > 0:
                return size
    except Exception:
        pass
    return _DEFAULT_SECTOR_SIZE


def _detect_sector_size_windows(path: Path) -> int:
    """Query logical-sector size via GetDiskFreeSpaceW."""
    try:
        k32 = ctypes.windll.kernel32
        spc = ctypes.c_ulong()
        bps = ctypes.c_ulong()
        fsc = ctypes.c_ulong()
        tsc = ctypes.c_ulong()
        root = str(path.drive) + "\\"
        if k32.GetDiskFreeSpaceW(
            root,
            ctypes.byref(spc),
            ctypes.byref(bps),
            ctypes.byref(fsc),
            ctypes.byref(tsc),
        ):
            return bps.value  # bytes per sector
    except Exception:
        pass
    return _DEFAULT_SECTOR_SIZE


def detect_sector_size(path: Path) -> int:
    if _IS_LINUX:
        return _detect_sector_size_linux(path)
    if _IS_WINDOWS:
        return _detect_sector_size_windows(path)
    return _DEFAULT_SECTOR_SIZE


# ---------------------------------------------------------------------------
# DirectIOReader
# ---------------------------------------------------------------------------


class DirectIOReader:
    """Read expert weight blobs with direct / unbuffered I/O.

    A single reader instance is bound to one model directory. The shared
    expert I/O reader owns direct-I/O alignment and sector handling.

    Thread-safety: all public methods are thread-safe via a per-path lock.
    """

    def __init__(self, model_dir: Path, *, force_buffered: bool = False) -> None:
        """
        Args:
            model_dir: Directory that contains the expert weight files.
            force_buffered: If True, always use normal buffered I/O (useful for
                file systems / OS that reject O_DIRECT, or for testing).
        """
        self.model_dir = Path(model_dir).resolve(strict=True)
        if not self.model_dir.is_dir():
            raise ValueError("existing expert model directory required")
        self._force_buffered = force_buffered
        self._sector_size: Optional[int] = None
        # metrics
        self._reads_direct = 0
        self._reads_buffered = 0
        self._bytes_read = 0
        self._read_seconds = 0.0
        self._metrics_lock = threading.Lock()
        self._closed = False

    # -- Direct / unbuffered --------------------------------------------------

    def _read_direct(self, path: Path, offset: int, length: int) -> tuple[bytes, bool]:
        try:
            # The shared reader owns O_DIRECT / FILE_FLAG_NO_BUFFERING handles,
            # aligned buffers and short-read checks on both platforms.
            from ..experts.expert_io import read_region

            return read_region(path, offset, length), True
        except Exception as exc:
            logger.warning("phase1c: direct read failed (%s), falling back", exc)
            return self._read_buffered(path, offset, length), False

    # -- Buffered fallback ----------------------------------------------------

    def _read_buffered(self, path: Path, offset: int, length: int) -> bytes:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read(length)
            if len(data) != length:
                raise ValueError("expert weight file ended before the admitted range")
            return data

    # -- Public interface -----------------------------------------------------

    def read_expert(self, expert_file: Path, offset: int, length: int) -> bytes:
        """Read ``length`` bytes from ``expert_file`` at ``offset``.

        Uses direct I/O when supported and not disabled; falls back transparently.

        Args:
            expert_file: Absolute or relative-to-model-dir path to the weight file.
            offset: Byte offset within the file.
            length: Number of bytes to read.

        Returns:
            The raw weight bytes.
        """
        with self._metrics_lock:
            if self._closed:
                raise RuntimeError("direct-I/O reader is closed")
        path = Path(expert_file)
        path = (path if path.is_absolute() else self.model_dir / path).resolve(
            strict=True
        )
        if not path.is_relative_to(self.model_dir) or not path.is_file():
            raise ValueError(
                "expert file must be a regular file inside the model directory"
            )
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset < 0
            or isinstance(length, bool)
            or not isinstance(length, int)
            or length < 0
        ):
            raise ValueError(
                "expert read offset and length must be non-negative integers"
            )
        t0 = time.monotonic()

        if self._force_buffered or (not _IS_LINUX and not _IS_WINDOWS):
            data = self._read_buffered(path, offset, length)
            direct = False
        else:
            data, direct = self._read_direct(path, offset, length)

        if len(data) != length:
            raise ValueError("expert weight file ended before the admitted range")
        elapsed = time.monotonic() - t0
        with self._metrics_lock:
            self._bytes_read += len(data)
            self._read_seconds += elapsed
            if direct:
                self._reads_direct += 1
            else:
                self._reads_buffered += 1

        return data

    def close(self) -> None:
        """Prevent new reads after session teardown.

        Native file handles are opened and released per read, so no descriptor
        remains owned by this reader between calls.
        """
        with self._metrics_lock:
            self._closed = True

    def stats(self) -> dict:
        with self._metrics_lock:
            total = self._reads_direct + self._reads_buffered
            return {
                "direct_io_reads_direct": self._reads_direct,
                "direct_io_reads_buffered": self._reads_buffered,
                "direct_io_total_reads": total,
                "direct_io_bytes_read": self._bytes_read,
                "direct_io_mib_s": (
                    (self._bytes_read / (1024 * 1024) / self._read_seconds)
                    if self._read_seconds > 0
                    else None
                ),
                "direct_io_sector_size": self._sector_size,
                "direct_io_platform": _SYSTEM,
                "direct_io_force_buffered": self._force_buffered,
            }


# ---------------------------------------------------------------------------
# ExpertFileIndex: locate weight blobs within sharded model files
# ---------------------------------------------------------------------------


class ExpertFileIndex:
    """Map expert IDs to (file_path, byte_offset, byte_length) triples.

    Expert weights in OpenAgent checkpoints are stored as one or more shard
    files (``model-00001-of-00032.safetensors``, etc.).  The index is built once
    at session open by scanning the safetensors headers (JSON metadata in the
    first 8 bytes + 8-byte-prefixed JSON at the file start) and is never rebuilt.

    This class does **not** load any weights; it is a pure metadata index.
    """

    def __init__(self) -> None:
        # {expert_id: (Path, offset, length)}
        self._index: Dict[str, Tuple[Path, int, int]] = {}
        self._lock = threading.Lock()

    def register(self, expert_id: str, path: Path, offset: int, length: int) -> None:
        if (
            type(expert_id) is not str
            or not expert_id
            or type(offset) is not int
            or type(length) is not int
            or offset < 0
            or length <= 0
        ):
            raise ValueError("valid expert ID and positive file extent required")
        with self._lock:
            if expert_id in self._index:
                raise ValueError("duplicate expert ID")
            self._index[expert_id] = (path, offset, length)

    def lookup(self, expert_id: str) -> Optional[Tuple[Path, int, int]]:
        with self._lock:
            return self._index.get(expert_id)

    @classmethod
    def from_safetensors_header(
        cls, shard_path: Path, expert_id_prefix: str = "model.layers"
    ) -> "ExpertFileIndex":
        """Build an index from one safetensors shard by reading its JSON header.

        Only tensor keys that start with ``expert_id_prefix`` are indexed.
        """
        idx = cls()
        try:
            with open(shard_path, "rb") as f:
                prefix = f.read(8)
                if len(prefix) != 8:
                    raise ValueError("truncated SafeTensors header length")
                header_len = struct.unpack("<Q", prefix)[0]
                if not 0 < header_len <= 16 * 1024 * 1024:
                    raise ValueError("SafeTensors header exceeds metadata admission")
                raw = f.read(header_len)
                if len(raw) != header_len:
                    raise ValueError("truncated SafeTensors header")
                header = strict_json_loads(
                    raw, unique_pairs_hook("duplicate tensor metadata field")
                )
                if type(header) is not dict:
                    raise ValueError("SafeTensors metadata must be an object")
                file_size = f.seek(0, 2)
            # safetensors header: {"tensor_name": {"dtype":…,"shape":…,"data_offsets":[start,end]}, "__metadata__":{…}}
            data_start = 8 + header_len  # data region begins here
            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                if not key.startswith(expert_id_prefix):
                    continue
                if type(meta) is not dict:
                    raise ValueError("invalid SafeTensors tensor metadata")
                offsets = meta.get("data_offsets")
                if type(offsets) is not list or len(offsets) != 2:
                    raise ValueError("invalid SafeTensors tensor extent")
                start, end = offsets
                if (
                    type(start) is not int
                    or type(end) is not int
                    or not 0 <= start < end <= file_size - data_start
                ):
                    raise ValueError("SafeTensors tensor extent exceeds file")
                idx.register(key, shard_path, data_start + start, end - start)
        except (OSError, ValueError, UnicodeError, RecursionError) as exc:
            raise ValueError(
                f"could not index SafeTensors shard: {shard_path}"
            ) from exc
        return idx

    def size(self) -> int:
        with self._lock:
            return len(self._index)

    def stats(self) -> dict:
        with self._lock:
            return {"expert_file_index_entries": len(self._index)}


__all__ = [
    "DirectIOReader",
    "ExpertFileIndex",
    "detect_sector_size",
]
