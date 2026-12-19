"""Linux liburing/O_DIRECT reads of immutable files; no fallback or installs.

The explicitly configured native library must be built separately.
"""

from __future__ import annotations

import ctypes
import errno
import os
import sys
import threading


class UringIOUnsupported(OSError):
    """Platform, dependencies, kernel or target rejects this backend."""


_lock = threading.Lock()
_library = None
_REJECTED = {errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL, errno.EPERM}


def _load_library():
    global _library
    if not sys.platform.startswith("linux"):
        raise UringIOUnsupported("io_uring requires Linux; unavailable on Windows")
    with _lock:
        if _library is not None:
            return _library
        directory = os.environ.get("OPENAGENT_NATIVE_LIBRARY_DIR", "").strip()
        if not directory:
            raise UringIOUnsupported(
                "explicit native library directory required for io_uring"
            )
        try:
            from ..native_libraries import NativeLibraries

            library = ctypes.CDLL(NativeLibraries(directory).path("uring_reader"))
            library.oa_uring_probe.argtypes = []
            library.oa_uring_probe.restype = ctypes.c_int
            library.oa_uring_read.argtypes = [
                ctypes.c_char_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            library.oa_uring_read.restype = ctypes.c_int
        except (OSError, ValueError, AttributeError) as exc:
            raise UringIOUnsupported(f"liburing bridge unavailable: {exc}") from exc
        _library = library
        return library


def capability_report() -> dict:
    """Load the configured library and probe ring creation."""
    try:
        rc = _load_library().oa_uring_probe()
        if rc != 0:
            raise UringIOUnsupported(
                -rc, f"io_uring kernel probe failed: {os.strerror(-rc)}"
            )
    except UringIOUnsupported as exc:
        return {
            "available": False,
            "reason": str(exc),
            "backend": "liburing",
            "direct_io": True,
        }
    return {"available": True, "reason": "", "backend": "liburing", "direct_io": True}


def read_region(path: str | os.PathLike[str], offset: int, size: int) -> bytes:
    """Return up to size bytes at offset, stopping at the initial EOF."""
    if type(offset) is not int or type(size) is not int:
        raise TypeError("offset and size must be integers")
    if offset < 0 or size < 0:
        raise ValueError("offset and size must be non-negative")
    if offset + size > (1 << 63) - 1 or size > sys.maxsize:
        raise OverflowError("range exceeds native signed offset/address limits")
    encoded = os.fsencode(path)
    if b"\x00" in encoded:
        raise ValueError("embedded null byte in path")
    library = _load_library()
    # Never allocate more than the file can supply: a caller-controlled size
    # must not become an unbounded buffer before EOF is known.
    size = min(size, max(0, os.stat(encoded).st_size - offset))
    buffer = ctypes.create_string_buffer(max(1, size))
    received = ctypes.c_uint64()
    rc = library.oa_uring_read(encoded, offset, size, buffer, ctypes.byref(received))
    if rc < 0:
        code = -rc
        exception = UringIOUnsupported if code in _REJECTED else OSError
        raise exception(code, os.strerror(code), os.fspath(path))
    if rc != 0 or received.value > size:
        raise OSError(errno.EIO, "invalid liburing bridge result")
    return ctypes.string_at(buffer, received.value)
