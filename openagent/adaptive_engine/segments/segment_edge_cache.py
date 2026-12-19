"""Checksummed transport of complete adapter-owned Segment/Edge continuation blobs."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import struct

from ..engine_checks import canonical_json_bytes, strict_json_loads
from .snapshot_io import CHUNK_BYTES, read_exact, unique_fields, write_bytes

_MAGIC = b"OASEKV01"
_HEADER_LIMIT = 65536


@contextmanager
def _access(model, limit):
    from .segment_edge_runtime import SegmentEdgeExecution

    if type(model) is not SegmentEdgeExecution:
        raise TypeError("exact SegmentEdgeExecution required")
    if type(limit) is not int or limit < 44:
        raise ValueError("explicit native cache transport limit required")
    with model._lock:
        model._check()
        model._cache_transport = True
        try:
            yield
        finally:
            model._cache_transport = False


def write_segment_edge_cache(model, output, *, max_bytes):
    with _access(model, max_bytes):
        files = model._capture()
        primary_error = None
        try:
            header = {
                "version": 1,
                "identity": model.identity,
                "context": model.context,
                "position": model._position,
                "sizes": [state.size for state in files],
                "digests": [state.digest.hex() for state in files],
            }
            encoded = canonical_json_bytes(header)
            extent = 44 + len(encoded) + sum(header["sizes"])
            if len(encoded) > _HEADER_LIMIT or extent > max_bytes:
                raise MemoryError("Segment/Edge frame exceeds admission")
            digest = hashlib.sha256()
            for data in (_MAGIC, struct.pack("<I", len(encoded)), encoded):
                digest.update(data)
                write_bytes(output, data)
            for state in files:
                state.file.seek(0)
                remaining = state.size
                check = hashlib.sha256()
                while remaining:
                    data = read_exact(state.file, min(CHUNK_BYTES, remaining))
                    remaining -= len(data)
                    check.update(data)
                    digest.update(data)
                    write_bytes(output, data)
                if not hmac.compare_digest(check.digest(), state.digest):
                    raise ValueError("adapter snapshot scratch contents changed")
            write_bytes(output, digest.digest())
            return extent
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                model._dispose(files)
            except BaseException as cleanup:
                if primary_error is None:
                    raise
                primary_error.add_note(
                    "Segment/Edge snapshot cleanup pending: " + str(cleanup)
                )


def restore_segment_edge_cache(model, source, *, max_bytes):
    from .segment_edge_runtime import _StateFile

    with _access(model, max_bytes):
        prefix = read_exact(source, 12)
        if prefix[:8] != _MAGIC:
            raise ValueError("invalid Segment/Edge cache magic")
        length = struct.unpack("<I", prefix[8:])[0]
        if not 0 < length <= min(_HEADER_LIMIT, max_bytes - 44):
            raise ValueError("Segment/Edge metadata exceeds admission")
        encoded = read_exact(source, length)
        header = strict_json_loads(encoded, unique_fields)
        if type(header) is not dict or set(header) != {
            "version",
            "identity",
            "context",
            "position",
            "sizes",
            "digests",
        }:
            raise ValueError("invalid Segment/Edge cache metadata")
        if (
            type(header["version"]) is not int
            or header["version"] != 1
            or header["identity"] != model.identity
            or type(header["context"]) is not int
            or header["context"] != model.context
            or type(header["position"]) is not int
            or not 0 <= header["position"] <= model.context
            or type(header["sizes"]) is not list
            or len(header["sizes"]) != len(model._segments)
            or any(type(size) is not int or size < 0 for size in header["sizes"])
            or type(header["digests"]) is not list
            or len(header["digests"]) != len(model._segments)
            or any(
                type(value) is not str
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
                for value in header["digests"]
            )
        ):
            raise ValueError("Segment/Edge cache identity or inventory differs")
        payload = sum(header["sizes"])
        if payload + 44 + length > max_bytes:
            raise MemoryError("Segment/Edge cache wire exceeds admission")
        rollback = model._capture()
        files = []
        primary_error = None
        try:
            retained = sum(
                state.size
                for inventory in model._states.values()
                for state in inventory
            )
            retained += sum(state.size for state in (model._initial or ()))
            if (
                retained + sum(state.size for state in rollback) + payload
                > model._snapshot_limit
            ):
                raise MemoryError(
                    "Segment/Edge restore scratch storage exceeds admission"
                )
            digest = hashlib.sha256(prefix + encoded)
            for size, expected in zip(header["sizes"], header["digests"], strict=True):
                state = _StateFile(size)
                files.append(state)
                check = hashlib.sha256()
                remaining = size
                while remaining:
                    data = read_exact(source, min(CHUNK_BYTES, remaining))
                    remaining -= len(data)
                    if state.file.write(data) != len(data):
                        raise OSError("short Segment/Edge scratch write")
                    check.update(data)
                    digest.update(data)
                if not hmac.compare_digest(check.hexdigest(), expected):
                    raise ValueError("Segment/Edge adapter blob checksum differs")
                state.size = size
                state.digest = check.digest()
                state.file.flush()
            if (
                not hmac.compare_digest(bytes(read_exact(source, 32)), digest.digest())
                or source.read(1) != b""
            ):
                raise ValueError("Segment/Edge frame checksum or EOF differs")
            try:
                model._restore_files(files)
            except BaseException as error:
                try:
                    model._restore_files(rollback)
                    model._quarantined = False
                except BaseException as recovery:
                    error.add_note(
                        "Segment/Edge cache rollback failed: " + str(recovery)
                    )
                raise
            model._position = header["position"]
            return model._position
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                model._dispose(files + rollback)
            except BaseException as cleanup:
                if primary_error is None:
                    raise
                primary_error.add_note(
                    "Segment/Edge restore scratch cleanup pending: " + str(cleanup)
                )
