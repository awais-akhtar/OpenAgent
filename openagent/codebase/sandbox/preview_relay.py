"""The owner's end of the relay to a contained preview.

For each port the preview reports, listen on this computer's loopback address - as
"localhost" with the same port number where that is possible, otherwise at 127.0.0.1
on another port - and carry every connection through the preview's ``preview_agent``. The agent runs
beside untrusted code, so what it sends is only ever treated as bytes for the one
connection it names; anything malformed ends the relay.
"""

from __future__ import annotations

import os
import queue
import socket
import threading
import time
from urllib.parse import urlsplit, urlunsplit

from .preview_agent import CHUNK, CLOSED, DATA, END, HEADER, OPEN
from .preview_loopback import OPEN_PORTS

MAX_PORTS = 8
MAX_CONNECTIONS = 128
# A browser that stops reading loses its connection instead of using up memory.
MAX_WAITING_FRAMES = 1024
MAX_CONNECTION_BYTES = (
    32 << 20
)  # received from the preview, not yet taken by the browser
MAX_TOTAL_BYTES = 96 << 20  # the same, over all connections
# A connection with one direction ended is dropped after this long without traffic.
HALF_CLOSED_IDLE_SECONDS = 60.0
# The same number is taken only in the development-server ranges: a preview chooses it,
# and other programs of this computer may expect a service of theirs on other ports.
# 8080 is where this application looks for a local model server.
RESERVED_PORTS = frozenset({8080})


def _bound(family: int, host: str, port: int) -> socket.socket:
    """A socket nobody else can bind beside; raises OSError when the address is in use."""
    item = socket.socket(family, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            item.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        item.bind((host, port))
    except OSError:
        item.close()
        raise
    return item


def _held(family: int, hosts: tuple[str, ...], port: int) -> bool:
    """Whether some program uses ``port``: Windows lets a loopback address be bound beside
    another program's listener on all addresses (and the reverse), so each is tried."""
    for host in hosts:
        try:
            _bound(family, host, port).close()  # bound, never listening
        except OSError:
            return True
    return False


def _development_port(port: int) -> bool:
    return port not in RESERVED_PORTS and any(
        low <= port <= high for low, high in OPEN_PORTS if high < 49152
    )


def ports_in_use() -> frozenset[int]:
    """The development-server ports some program holds now; asked before a preview starts."""
    return frozenset(
        port
        for low, high in OPEN_PORTS
        if high < 49152
        for port in range(low, high + 1)
        if _held(socket.AF_INET, ("127.0.0.1", "0.0.0.0"), port)
        or (socket.has_ipv6 and _held(socket.AF_INET6, ("::", "::1"), port))
    )


def _same_port_listener(port: int) -> socket.socket | None:
    """A listener on ``[::1]:port``, or None when that number is not to be taken.

    A container shares this computer's ports, so the preview's own server already
    holds the number at 127.0.0.1, where nothing outside can reach it. What is left
    is the other address of "localhost". It is taken only while IPv4 is held (the
    preview is then not about to ask for the number itself) and IPv6 is unused.
    """
    if (
        not socket.has_ipv6
        or not _development_port(port)
        or not _held(socket.AF_INET, ("127.0.0.1", "0.0.0.0"), port)
        or _held(socket.AF_INET6, ("::", "::1"), port)
    ):
        return None
    try:
        listener = _bound(socket.AF_INET6, "::1", port)
    except OSError:
        return None
    try:
        listener.listen(64)
    except OSError:
        listener.close()
        return None
    return listener


class _Connection:
    def __init__(self, client: socket.socket) -> None:
        self.client = client
        self.waiting: queue.Queue = queue.Queue(MAX_WAITING_FRAMES)
        self.finished = 0  # directions that have ended
        self.held = 0  # bytes waiting for the browser
        self.ended = False  # the preview said it will send no more
        self.used = time.monotonic()

    def close(self) -> None:
        try:
            self.client.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.client.close()
        try:
            self.waiting.put_nowait(None)
        except queue.Full:
            pass  # sending to the closed socket fails, which ends the thread


class PreviewRelay:
    def __init__(
        self, to_preview: int, from_preview: int, others: frozenset[int] = frozenset()
    ) -> None:
        """Takes ownership of the two pipe descriptors.

        ``others`` are ports other programs held before the preview started: their
        numbers are never taken, so "localhost" keeps meaning their services.
        """
        self._others = others
        try:
            self._writer = os.fdopen(to_preview, "wb", buffering=0)
        except Exception:
            os.close(to_preview)
            os.close(from_preview)
            raise
        try:
            self._reader = os.fdopen(from_preview, "rb")
        except Exception:
            self._writer.close()
            os.close(from_preview)
            raise
        self._lock = threading.RLock()
        self._sending = threading.Lock()
        self._listeners: dict[int, socket.socket] = {}
        self._connections: dict[int, _Connection] = {}
        self._count = 0
        self._held = 0
        self.closed = False
        self._stopped = threading.Event()
        try:
            threading.Thread(
                target=self._receive, name="codeq-preview-relay", daemon=True
            ).start()
            threading.Thread(
                target=self._expire, name="codeq-preview-relay-idle", daemon=True
            ).start()
        except Exception:
            self.close()
            self._reader.close()
            raise

    # ── addresses ─────────────────────────────────────────────────────────────
    def expose(self, port: int) -> int:
        """The loopback port of this computer that leads to ``port`` in the preview; 0 if none."""
        with self._lock:
            if self.closed or not 0 < port < 65536:
                return 0
            if port not in self._listeners:
                if len(self._listeners) >= MAX_PORTS:
                    return 0
                same = None if port in self._others else _same_port_listener(port)
                listener = same or socket.create_server(("127.0.0.1", 0))
                self._listeners[port] = listener
                threading.Thread(
                    target=self._accept, args=(listener, port), daemon=True
                ).start()
            return self._listeners[port].getsockname()[1]

    def url(self, url: str) -> str:
        """``url`` as the owner's browser reaches it; empty when it cannot be relayed."""
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError:
            return ""
        local = self.expose(port) if port else 0
        if not local:
            return ""
        with self._lock:
            listener = self._listeners.get(port)
        if listener is None:
            return ""
        host = "localhost" if listener.family == socket.AF_INET6 else "127.0.0.1"
        return urlunsplit(parts._replace(netloc=f"{host}:{local}"))

    # ── traffic ───────────────────────────────────────────────────────────────
    def _send(self, number: int, kind: int, data: bytes = b"") -> None:
        frame = memoryview(HEADER.pack(number, kind, len(data)) + data)
        with self._sending:
            if self.closed:
                raise OSError("the preview relay is closed")
            while frame:
                frame = frame[self._writer.write(frame) :]

    def _accept(self, listener: socket.socket, port: int) -> None:
        while True:
            try:
                client, _ = listener.accept()
            except OSError:
                return
            client.settimeout(None)
            with self._lock:
                if self.closed or len(self._connections) >= MAX_CONNECTIONS:
                    client.close()
                    continue
                self._count += 1
                number = self._count
                connection = self._connections[number] = _Connection(client)
            threading.Thread(
                target=self._upload, args=(number, connection, port), daemon=True
            ).start()

    def _upload(self, number: int, connection: _Connection, port: int) -> None:
        try:
            self._send(number, OPEN, port.to_bytes(2, "big"))
            threading.Thread(
                target=self._download, args=(number, connection), daemon=True
            ).start()
            while data := connection.client.recv(CHUNK):
                connection.used = time.monotonic()
                self._send(number, DATA, data)
            self._send(number, END)
            self._finished(number)
        except (OSError, ValueError):
            self._drop(number)

    def _download(self, number: int, connection: _Connection) -> None:
        try:
            while (data := connection.waiting.get()) is not None:
                if data == b"":
                    connection.client.shutdown(socket.SHUT_WR)
                    self._finished(number)
                    return
                connection.client.sendall(data)
                connection.used = time.monotonic()
                with self._lock:
                    # A dropped connection's bytes were already given back.
                    if self._connections.get(number) is connection:
                        connection.held -= len(data)
                        self._held -= len(data)
        except OSError:
            self._drop(number)

    def _finished(self, number: int) -> None:
        with self._lock:
            connection = self._connections.get(number)
            if connection is None:
                return
            connection.finished += 1
            if connection.finished < 2:
                return
        self._drop(number)

    def _drop(self, number: int) -> None:
        with self._lock:
            connection = self._connections.pop(number, None)
            if connection is not None:
                self._held -= connection.held
        if connection is None:
            return
        connection.close()
        try:
            self._send(number, CLOSED)
        except (OSError, ValueError):
            pass

    def _receive(self) -> None:
        def read_frame_part(size: int) -> bytes:
            # Pipe reads can return fewer bytes than requested before EOF.
            data = bytearray()
            while len(data) < size:
                chunk = self._reader.read(size - len(data))
                if not chunk:
                    break
                data.extend(chunk)
            return bytes(data)

        try:
            while len(head := read_frame_part(HEADER.size)) == HEADER.size:
                number, kind, size = HEADER.unpack(head)
                # The agent never sends more than it reads at once.
                if (
                    size > CHUNK
                    or kind not in (DATA, END, CLOSED)
                    or (kind != DATA and size)
                ):
                    break
                data = read_frame_part(size)
                if len(data) != size:
                    break
                with self._lock:
                    connection = self._connections.get(number)
                if connection is None:
                    continue
                if kind == CLOSED:
                    self._drop(number)
                elif (kind == END or data) and not connection.ended:
                    item = b"" if kind == END else data
                    with self._lock:
                        over = (
                            connection.held + len(item) > MAX_CONNECTION_BYTES
                            or self._held + len(item) > MAX_TOTAL_BYTES
                        )
                        if not over and self._connections.get(number) is connection:
                            connection.held += len(item)
                            self._held += len(item)
                    connection.ended = kind == END
                    connection.used = time.monotonic()
                    try:
                        if over:
                            self._drop(number)
                        else:
                            connection.waiting.put_nowait(item)
                    except queue.Full:
                        self._drop(number)
        except (OSError, ValueError):
            pass
        finally:
            self.close()
            self._reader.close()

    def _expire(self) -> None:
        while not self._stopped.wait(min(1.0, HALF_CLOSED_IDLE_SECONDS / 4)):
            now = time.monotonic()
            with self._lock:
                stale = [
                    number
                    for number, item in self._connections.items()
                    if (item.ended or item.finished)
                    and now - item.used > HALF_CLOSED_IDLE_SECONDS
                ]
            for number in stale:
                self._drop(number)

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
            self._stopped.set()
            self._held = 0
            listeners, self._listeners = list(self._listeners.values()), {}
            connections, self._connections = list(self._connections.values()), {}
        for item in (*listeners, *connections):
            item.close()
        # A sender blocked on a full pipe is released when the preview's processes end.
        if self._sending.acquire(timeout=2):
            try:
                self._writer.close()
            except OSError:
                pass
            finally:
                self._sending.release()
