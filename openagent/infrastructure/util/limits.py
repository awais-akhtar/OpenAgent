"""Size units and the byte limits that more than one module shares."""

from __future__ import annotations

from .numbers import env_int_clamped

KIB = 1024
MIB = 1024 * KIB
GIB = 1024 * MIB

# Longest delay or repeat interval a schedule accepts (ten years); far larger ones overflow the calendar.
SCHEDULE_INTERVAL_MAX_SECONDS = 10 * 366 * 86400

# One streamed voice recording, as capped by the websocket and by the runtime that accumulates it.
VOICE_STREAM_MAX_BYTES = 32 * MIB
# One response body read from an external model service.
MODEL_RESPONSE_MAX_BYTES = 32 * MIB
# One stored image the gallery routes will accept or send (Image Studio and Personal OS share it).
IMAGE_CONTENT_MAX_BYTES = 25 * MIB

# Largest output token count sent to an external model service, also the cap when the caller names none.
MODEL_OUTPUT_TOKENS_MAX = 8192
# How long closing a local model runtime waits for the running generation to stop before closing anyway.
MODEL_CLOSE_WAIT_SECONDS = 5.0

# Browser probe evidence: newest screenshots kept, total bytes, console errors per run.
BROWSER_ARTIFACTS_KEEP = 200
BROWSER_ARTIFACTS_MAX_BYTES = 500 * 1024 * 1024
BROWSER_CONSOLE_ERRORS_MAX = 100

# An error response sent before the request body was read: how much of the body is read and thrown away
# first (so closing the connection cannot reset it and cost the client the response), and for how long.
UNREAD_BODY_DISCARD_BYTES = 64 * KIB
UNREAD_BODY_DISCARD_TIMEOUT_SECONDS = 2.0

# Pending connections the local server accepts before refusing new ones. Python's default of 5 is too small
# for a UI that opens many requests at once, and refused or reset connections look like random failures.
SERVER_LISTEN_BACKLOG = 512

# Connections the local server serves at once (one thread each, open event streams included). Above it a new
# connection is answered 503 at once; OPENAGENT_MAX_CONNECTIONS changes it.
SERVER_MAX_CONNECTIONS = 128
# Refused connections kept briefly so their 503 is not lost to a reset while the request is still arriving,
# and for how long.
SERVER_REFUSED_PARKED_MAX = 64
SERVER_REFUSED_LINGER_SECONDS = 1.0

# Idle database connections the server keeps for reuse. Opening one reads the whole schema, which is what
# limited throughput under concurrency.
SQLITE_IDLE_CONNECTIONS_MAX = 32
# Connections that stay open let overlapping readers stop the write-ahead log from ever restarting; above this
# size the server checkpoints and truncates it.
SQLITE_WAL_TRUNCATE_BYTES = 64 * MIB

# The in-memory knowledge graph keeps this many nodes and edges per project; only the oldest above it are evicted.
KNOWLEDGE_GRAPH_MAX_NODES_PER_PROJECT = 20_000
KNOWLEDGE_GRAPH_MAX_EDGES_PER_PROJECT = 100_000


# Largest folder CodeQ opens as a project (heavy folders such as node_modules are not counted). The whole
# folder is scanned and copied, so a larger one is refused rather than opened in part.
def codeq_scan_limits() -> tuple[int, int]:
    """``(files, bytes)``; OPENAGENT_CODEQ_MAX_FILES and OPENAGENT_CODEQ_MAX_BYTES change them."""
    return (
        env_int_clamped(
            "OPENAGENT_CODEQ_MAX_FILES", 20_000, 1, 50_000
        ),  # the index holds no more
        env_int_clamped("OPENAGENT_CODEQ_MAX_BYTES", GIB, 1, 1024 * GIB),
    )
