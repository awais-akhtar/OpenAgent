"""Generate the local PWA fallback icon."""

import binascii
from functools import lru_cache
import struct
import zlib


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    data = kind + payload
    return (
        struct.pack(">I", len(payload))
        + data
        + struct.pack(">I", binascii.crc32(data) & 0xFFFFFFFF)
    )


@lru_cache(maxsize=4)
def _generated_icon_png(size: int) -> bytes:
    """Generate a small local PNG icon so the PWA manifest never points at missing assets."""

    size = max(16, min(int(size), 512))
    rows: list[bytes] = []
    center = size / 2
    radius = size * 0.34
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            dx = x - center
            dy = y - center
            distance = (dx * dx + dy * dy) ** 0.5
            if distance <= radius:
                row.extend((248, 250, 252))
            else:
                mix = int(26 + 42 * (x + y) / max(1, size * 2))
                row.extend((8, mix, 38 + mix // 2))
        rows.append(bytes(row))
    raw = b"".join(rows)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(raw, 9))
        + _png_chunk(b"IEND", b"")
    )
