"""Text helpers for reading structured replies out of model output."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .redaction import redact_text

_FENCED_JSON_OBJECT = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE
)


def fenced_json_text(value: str) -> str:
    """The object inside a ```json fence, or the whole reply stripped when there is none."""
    fenced = _FENCED_JSON_OBJECT.search(value)
    return fenced.group(1) if fenced else value.strip()


_ABSOLUTE_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\|/(?:home|Users|tmp|var|etc|opt|root|mnt|usr|private|srv|proc)/)"
    # Backslash-terminated folders may contain spaces ("C:\\Users\\Jane Doe\\").
    r"[\\/]*(?:[^\s'\"<>|*?\\/:]+(?: [^\s'\"<>|*?\\/:]+)*\\+)*[^\s'\"<>|*?]*"
)
_PATH_SEPARATORS_RE = re.compile(r"[\\/]")
_ERROR_LOG = logging.getLogger("openagent.routes")


def scrub_paths(text: str) -> str:
    """Cut every absolute filesystem path in *text* down to its final name."""
    return _ABSOLUTE_PATH_RE.sub(
        lambda m: _PATH_SEPARATORS_RE.split(m.group(0).rstrip("\\/"))[-1] or "path",
        text,
    )


# Payload keys whose value is a filesystem location.
_PATH_KEYS = frozenset(
    {
        "database",
        "path",
        "archive",
        "data_dir",
        "db_path",
        "root",
        "dir",
        "directory",
        "home",
        "model_path",
        "model_root",
        "model_files",
        "server_path",
        "cli_path",
    }
)


def scrub_payload_paths(value: object, key: str = "") -> object:
    """A response payload with every absolute filesystem path cut down to its final name.

    Covers values under path keys, any value that starts as an absolute path, and
    paths quoted inside an ``error`` or ``reason`` message. Other text (URLs included) is kept.
    """
    if isinstance(value, dict):
        return {name: scrub_payload_paths(item, name) for name, item in value.items()}
    if isinstance(value, list):
        return [scrub_payload_paths(item, key) for item in value]
    if not isinstance(value, str) or not value:
        return value
    if key in ("error", "reason"):
        return scrub_paths(value)
    if _ABSOLUTE_PATH_RE.match(value) or (
        key in _PATH_KEYS and Path(value).is_absolute()
    ):
        return _PATH_SEPARATORS_RE.split(value.rstrip("\\/"))[-1] or "path"
    return value


def _printable(exc: BaseException) -> str:
    """``str(exc)`` for a log line; an exception whose formatter fails must not hide the original failure."""
    try:
        return str(exc)
    except BaseException:
        return "details unavailable"


def public_error_text(
    exc: BaseException,
    fallback: str,
    *,
    keep: tuple[type[BaseException], ...] = (ValueError, LookupError),
) -> str:
    """The text a client may see for ``exc``.

    Validation errors (``keep``) are written for the user, so their message is
    returned with absolute filesystem paths cut down to the final name. Any
    other exception (OSError, RuntimeError, provider errors) can carry paths or
    internals, so the client gets ``fallback`` and the detail goes to the log.
    """
    if isinstance(exc, keep):
        return scrub_paths(redact_text(_printable(exc)))[:2048]
    _ERROR_LOG.warning(
        "request failed: %s: %s",
        type(exc).__name__,
        scrub_paths(redact_text(_printable(exc))),
    )
    return fallback


def stored_error_text(
    exc: BaseException,
    fallback: str,
    *,
    keep: tuple[type[BaseException], ...] = (ValueError, LookupError),
) -> str:
    """``public_error_text`` for an error that is saved in a record: secrets hidden too."""
    return redact_text(public_error_text(exc, fallback, keep=keep))
