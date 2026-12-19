"""Follow a durable event log as a live Server-Sent Events stream.

Agent jobs and workflow runs both append events to a table with a stable
per-event ID. The stream replays what is stored after the caller's cursor, then
keeps delivering new events as they are written until the subject finishes, the
caller disconnects, or the bounded duration ends. A client resumes by passing the
last event ID it received as ``after``; each frame also carries that ID in the
SSE ``id:`` field.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import time
from typing import Any

from . import ServerSentEvent
from .request_parsing import public_error_text

POLL_SECONDS = 0.5
# A comment frame keeps proxies from closing an idle stream, and its write is how
# the server notices that the client has gone away.
KEEPALIVE_SECONDS = 15.0
# One request holds a server thread, so the stream ends after this long with
# ``reconnect: true`` and the caller resumes from ``next_cursor``.
MAX_SECONDS = 300.0
PAGE_LIMIT = 100


def follow_events(
    *,
    subject: dict[str, str],
    cursor: str,
    fetch: Callable[[str, int], list[dict[str, Any]]],
    status: Callable[[], str],
    is_terminal: Callable[[str], bool],
) -> Iterator[ServerSentEvent]:
    """Yield ``stream_started``, every event after ``cursor``, then ``stream_ended``.

    ``fetch(cursor, limit)`` returns events after the cursor in order; each has an
    ``id``. ``status()`` is read before each fetch, so an event written just before
    the subject finished is still delivered before the stream ends.
    """
    started = time.monotonic()
    last_write = started
    sent = 0
    state = ""
    reconnect = False
    try:
        yield ServerSentEvent(
            data={"event": "stream_started", **subject, "cursor": cursor, "live": True},
            event="message",
        )
        while True:
            state = status()
            page = fetch(cursor, PAGE_LIMIT)
            for item in page:
                cursor = str(item["id"])
                sent += 1
                last_write = time.monotonic()
                yield ServerSentEvent(data=item, event="message", id=cursor)
            if is_terminal(state) and not page:
                break
            now = time.monotonic()
            if now - started >= MAX_SECONDS:
                reconnect = True
                break
            if len(page) >= PAGE_LIMIT:
                continue
            if now - last_write >= KEEPALIVE_SECONDS:
                last_write = now
                yield ServerSentEvent(data="", comment="keepalive")
            time.sleep(POLL_SECONDS)
        yield ServerSentEvent(
            data={
                "event": "stream_ended",
                **subject,
                "status": state,
                "next_cursor": cursor,
                "event_count": sent,
                "reconnect": reconnect,
                "has_more": reconnect,
                "done": True,
            },
            event="message",
            terminal=True,
        )
    except Exception as exc:  # noqa: BLE001 - reported to the client, which falls back to polling
        yield ServerSentEvent(
            data={
                "event": "stream_error",
                "type": "error",
                "error": public_error_text(exc, "The event stream failed."),
                **subject,
            },
            event="error",
            terminal=True,
        )
