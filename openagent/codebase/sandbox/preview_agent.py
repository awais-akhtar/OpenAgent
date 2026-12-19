"""Carry the owner's browser connections to the preview server inside its container.

Runs inside the AppContainer (standard library only). Nothing outside the container
can connect to a server inside it, so the application sends each connection over
this program's standard input and reads the answers from its standard output.

Frame: connection (u32), kind (u8), length (u32), bytes. Kinds: 1 open (the bytes
are the port, u16), 2 data, 3 the sender will send no more, 4 closed.
"""

from __future__ import annotations

import os
import queue
import socket
import struct
import threading

HEADER = struct.Struct(">IBI")
OPEN, DATA, END, CLOSED = 1, 2, 3, 4
CHUNK = 65536
MAX_FRAME = 1 << 20


def main(reader=None, writer=None) -> None:
    reader = reader or os.fdopen(0, "rb")
    writer = writer or os.fdopen(1, "wb", buffering=0)
    lock = threading.Lock()
    connections: dict[int, tuple[queue.Queue, list]] = {}

    def send(number: int, kind: int, data: bytes = b"") -> None:
        frame = memoryview(HEADER.pack(number, kind, len(data)) + data)
        with lock:
            while frame:
                frame = frame[writer.write(frame) :]

    def serve(number: int, port: int, outgoing: queue.Queue, held: list) -> None:
        server = None
        for host in ("127.0.0.1", "::1"):
            try:
                server = socket.create_connection((host, port), timeout=10)
                break
            except OSError:
                continue
        if server is None:
            send(number, CLOSED)
            return
        server.settimeout(None)
        held.append(server)
        if connections.get(number, (None, None))[1] is not held:
            # The owner closed this connection while it was being opened.
            server.close()
            return

        def deliver() -> None:
            while True:
                data = outgoing.get()
                try:
                    if data is None:
                        server.shutdown(socket.SHUT_WR)
                        return
                    server.sendall(data)
                except OSError:
                    return

        threading.Thread(target=deliver, daemon=True).start()
        try:
            while data := server.recv(CHUNK):
                send(number, DATA, data)
            send(number, END)
        except OSError:
            send(number, CLOSED)
        finally:
            outgoing.put(None)
            server.close()
            # A connection that ended by itself must not stay registered.
            if connections.get(number, (None, None))[1] is held:
                connections.pop(number, None)

    def read_frame_part(size: int) -> bytes:
        data = bytearray()
        while len(data) < size:
            chunk = reader.read(size - len(data))
            if not chunk:
                break
            data.extend(chunk)
        return bytes(data)

    while len(head := read_frame_part(HEADER.size)) == HEADER.size:
        number, kind, size = HEADER.unpack(head)
        if size > MAX_FRAME:
            return
        data = read_frame_part(size)
        if len(data) != size:
            return
        if kind == OPEN and len(data) == 2:
            connections[number] = (queue.Queue(), [])
            threading.Thread(
                target=serve,
                args=(number, int.from_bytes(data, "big"), *connections[number]),
                daemon=True,
            ).start()
        elif (entry := connections.get(number)) is not None:
            outgoing, held = entry
            if kind == DATA:
                outgoing.put(data)
            elif kind == END:
                outgoing.put(None)
            else:
                connections.pop(number, None)
                outgoing.put(None)
                for server in held:
                    server.close()


if __name__ == "__main__":
    main()
    os._exit(0)
