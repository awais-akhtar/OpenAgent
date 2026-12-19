"""Ownership check shared by the model-serve manager and the ultra-model service."""
from __future__ import annotations

from functools import wraps
from typing import Any, Mapping


def serialized_session_operation(method):
    """Serialize session state and process-handle changes within one manager."""
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


def session_not_found(
    sessions: Mapping[str, Any],
    metadata: Mapping[str, Mapping[str, Any]],
    session_id: str,
    project: str,
    owner: str,
) -> dict[str, Any] | None:
    """The one refusal for an unknown session and for another owner's session.

    Both answer with the identical error, so a caller cannot learn that a
    session id exists in a space it does not own. Returns None when the
    session exists and belongs to the caller's project and owner.
    """
    meta = metadata.get(session_id, {})
    if session_id not in sessions or meta.get("project") != project or meta.get("owner") != owner:
        return {"error": f"Session {session_id} not found"}
    return None
