"""The per-install secret and the keys derived from it.

One random 32-byte secret is generated the first time it is needed and kept in
an owner-only file in the data directory (through the shared
``read_or_create_secret``). Every use derives its own key from it with
HMAC-SHA256 over a purpose label, so a key made for one job (package integrity,
passkey decoys) is useless for another.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from pathlib import Path

from openagent.infrastructure.util.files import read_or_create_secret

SECRET_FILE = ".install-secret-key"


def install_key(data_dir: str | os.PathLike[str], purpose: str) -> bytes:
    """A 32-byte key for *purpose*, stable across restarts of this install."""
    master = read_or_create_secret(
        Path(data_dir) / SECRET_FILE, make=lambda: secrets.token_bytes(32).hex()
    )
    return hmac.new(
        bytes.fromhex(master), purpose.encode("utf-8"), hashlib.sha256
    ).digest()


def constant_time_floor(started: float, minimum: float) -> None:
    """Sleep until *minimum* seconds have passed since ``time.monotonic()`` value *started*.

    Used to pad a fast and a slow branch to the same response time.
    """
    remaining = minimum - (time.monotonic() - started)
    if remaining > 0:
        time.sleep(remaining)
