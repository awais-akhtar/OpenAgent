"""Binary transport helpers shared by engine snapshot codecs."""

from __future__ import annotations

import numpy as np

from ..engine_checks import (
    canonical_json_bytes as canonical_json_bytes,
    unique_pairs_hook,
    write_all,
)

CHUNK_BYTES = 1024 * 1024


def write_bytes(output, data):
    write_all(output, data, chunk_bytes=CHUNK_BYTES)


def read_exact(source, size):
    if type(size) is not int or size < 0:
        raise ValueError("nonnegative binary read size required")
    result = bytearray()
    while len(result) < size:
        requested = min(size - len(result), CHUNK_BYTES)
        part = source.read(requested)
        if not isinstance(part, bytes) or not part or len(part) > requested:
            raise ValueError("truncated or invalid binary input")
        result.extend(part)
    return result


unique_fields = unique_pairs_hook("duplicate header field")


def array_chunks(array):
    # buffered iteration also bounds conversion of noncontiguous cache slices.
    iterator = np.nditer(
        array,
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=["readonly"],
        op_dtypes=["<f4"],
        order="C",
        buffersize=CHUNK_BYTES // 4,
    )
    for chunk in iterator:
        if not np.isfinite(chunk).all():
            raise ValueError("nonfinite KV array")
        yield chunk.tobytes(order="C")
