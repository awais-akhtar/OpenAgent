"""One home for hashing text, bytes and JSON values."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def sha256_hex(value: str | bytes) -> str:
    """Lowercase hex SHA-256 of *value* (text is encoded as UTF-8)."""
    data = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any, *, compact: bool = True, **dumps_kwargs: Any) -> str:
    """Hex SHA-256 of *value* serialised with sorted keys by default.

    ``compact`` uses ``(",", ":")`` separators; ``compact=False`` keeps the
    ``json.dumps`` default separators. The two forms hash differently, so a
    caller whose digests are already stored keeps the form it always used.
    Extra keyword arguments (``default``, ``ensure_ascii``, ``allow_nan``) go
    to ``json.dumps``.
    """
    dumps_kwargs.setdefault("separators", (",", ":") if compact else None)
    dumps_kwargs.setdefault("sort_keys", True)
    return sha256_hex(json.dumps(value, **dumps_kwargs))
