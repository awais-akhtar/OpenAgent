"""Shared request-parsing helpers for the route modules.

``openagent.routes`` re-exports the names that existed before this module, so
``from . import as_int`` keeps working. Helpers that refuse input raise
``ValueError``; the route turns that into a 400.
"""

from __future__ import annotations

import base64
import errno
from http import HTTPStatus
from typing import Collection

from openagent.infrastructure.util.text import public_error_text


class RequestBody(dict):
    """A JSON request body in which an explicit ``null`` reads as the caller's text default.

    ``str(body.get("name", ""))`` must give ``""``, never the word "None". Without a
    text default (``get("name")``, ``body["name"]``, ``"name" in body``) the null is
    still visible, for the routes where it means "clear", and a number read with a
    numeric default still refuses it.
    """

    def get(self, key: object, default: object = None) -> object:
        value = super().get(key, default)
        return default if value is None and isinstance(default, str) else value


MAX_PROJECT_NAME = (
    100  # a project names folders on disk, under a path that has its own limit
)


def client_error(exc: BaseException) -> tuple[HTTPStatus, str] | None:
    """The status and safe text for an error the caller's own values caused, else None.

    The server's last resort, for what a route did not already answer itself.
    """
    if isinstance(exc, OverflowError):
        return HTTPStatus.BAD_REQUEST, "A number in the request is too large."
    if isinstance(exc, KeyError) and "not found" in key_error_text(exc).lower():
        return HTTPStatus.NOT_FOUND, public_error_text(
            ValueError(key_error_text(exc)), "Not found."
        )
    # Windows 123 (bad name) and 206 (path too long); elsewhere ENAMETOOLONG.
    if isinstance(exc, OSError) and (
        getattr(exc, "winerror", None) in (123, 206) or exc.errno == errno.ENAMETOOLONG
    ):
        return (
            HTTPStatus.BAD_REQUEST,
            "A name in the request cannot be used as a file name.",
        )
    return None


def object_list(items: object, field: str) -> list[dict]:
    """``items`` as a list of objects (null is empty); ValueError for anything else."""
    if items is None:
        return []
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"{field} must be a list of objects.")
    return items


def as_int(value: object, default: int) -> int:
    """Parse a route value as an integer, falling back on invalid input."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def as_float(value: object, default: float) -> float:
    """Parse a route value as a finite float, falling back on invalid input (NaN, infinity, boolean, text)."""
    try:
        return finite_float(value, "value")
    except ValueError:
        return default


def strict_int(value: object, field: str) -> int:
    """A required request integer; null, boolean, fractional, infinite or text values raise ValueError (a 400)."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{field} must be an integer.")
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{field} must be an integer.") from None


def finite_float(value: object, field: str, message: str | None = None) -> float:
    """A request number; null, boolean, NaN, infinite or text values raise ValueError (a 400).

    ``message`` overrides the default error text for routes whose contract words it differently.
    """
    text = message or f"{field} must be a finite number."
    if isinstance(value, bool):
        raise ValueError(text)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(text) from None
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(text)
    return number


def choice(
    value: object, allowed: Collection[str], name: str, message: str | None = None
) -> str:
    """Return ``value`` lower-cased and stripped when it is one of ``allowed``; otherwise raise ValueError."""
    text = str(value).strip().lower()
    if text not in allowed:
        raise ValueError(
            message or f"{name} must be one of: {', '.join(sorted(allowed))}."
        )
    return text


def decode_base64_payload(value: str, max_bytes: int, label: str = "Payload") -> bytes:
    """Strictly decode base64, refusing a payload whose decoded size could pass ``max_bytes``.

    The length check runs before decoding so an oversized body is never expanded in memory.
    Raises ValueError (``binascii.Error`` is a ValueError) on oversize or invalid base64.
    """
    if len(value) > (max_bytes // 3 + 1) * 4:
        raise ValueError(
            f"{label} payload exceeds the {max_bytes // (1024 * 1024)} MiB limit."
        )
    decoded = base64.b64decode(value, validate=True)
    if len(decoded) > max_bytes:
        raise ValueError(
            f"{label} payload exceeds the {max_bytes // (1024 * 1024)} MiB limit."
        )
    return decoded


def decode_audio_base64(value: str, max_bytes: int) -> bytes:
    """Strictly decode base64 audio under ``max_bytes`` (see ``decode_base64_payload``)."""
    return decode_base64_payload(value, max_bytes, "Audio")


def optional_typed(payload: dict, key: str, expected: type) -> object:
    """``payload[key]`` when present and not null; ValueError unless it is a ``list`` or ``dict`` (as ``expected``)."""
    value = payload.get(key)
    if value is not None and not isinstance(value, expected):
        raise ValueError(
            f"{key} must be {'a list' if expected is list else 'an object'}"
        )
    return value


def key_error_text(exc: BaseException) -> str:
    """KeyError's str() wraps the message in quotes; report the plain text."""
    if (
        isinstance(exc, KeyError)
        and len(exc.args) == 1
        and isinstance(exc.args[0], str)
    ):
        return exc.args[0]
    return str(exc)


def error_result(
    status: HTTPStatus,
    error: object,
    *,
    fallback: str | None = None,
    keep: tuple[type[BaseException], ...] | None = None,
    **extra: object,
):
    """The one ``{"error": text}`` JsonRouteResult builder.

    ``error`` is a message, or an exception whose ``str()`` is the message. With
    ``fallback`` the text goes through ``public_error_text`` instead (``keep`` types
    show their message, any other exception shows ``fallback`` and is logged), so a
    broad ``except`` cannot leak paths. ``extra`` adds keys after ``error``.
    """
    from . import JsonRouteResult  # late: openagent.routes imports this module

    if isinstance(error, BaseException):
        if fallback is None:
            text = str(error)
        elif keep is None:
            text = public_error_text(error, fallback)
        else:
            text = public_error_text(error, fallback, keep=keep)
    else:
        text = str(error)
    return JsonRouteResult({"error": text, **extra}, status)


def bad_request(error: object, **kwargs: object):
    """400 with ``error_result`` text."""
    return error_result(HTTPStatus.BAD_REQUEST, error, **kwargs)


def not_found(error: object, **kwargs: object):
    """404 with ``error_result`` text."""
    return error_result(HTTPStatus.NOT_FOUND, error, **kwargs)


def forbidden(error: object, **kwargs: object):
    """403 with ``error_result`` text."""
    return error_result(HTTPStatus.FORBIDDEN, error, **kwargs)


def conflict(error: object, **kwargs: object):
    """409 with ``error_result`` text."""
    return error_result(HTTPStatus.CONFLICT, error, **kwargs)
