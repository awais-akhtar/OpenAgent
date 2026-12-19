"""HTTP request rejection and disconnect cancellation."""

from http import HTTPStatus
import select
import socket
import threading


class RequestRejected(ValueError):
    """A request cannot be parsed safely and should receive a JSON error."""

    def __init__(
        self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST
    ) -> None:
        super().__init__(message)
        self.status = status


class _RequestCancellationSignal:
    """Callable request predicate with a thread-safe worker-visible event."""

    def __init__(self, event: threading.Event) -> None:
        self.worker_event = event

    def __call__(self) -> bool:
        return self.worker_event.is_set()


class _RequestDisconnectWatcher:
    """Cooperatively signal inference cancellation when its HTTP peer closes.

    The watcher only peeks at the socket and never consumes request bytes.
    It is scoped to synchronous inference endpoints, after normal routing and
    auth gates have passed; ordinary keep-alive data is not treated as EOF.
    """

    def __init__(self, connection) -> None:
        self._connection = connection
        self._cancelled = threading.Event()
        self.cancellation_signal = _RequestCancellationSignal(self._cancelled)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._watch, name="inference-disconnect", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def _watch(self) -> None:
        while not self._stop.is_set():
            try:
                readable, _, _ = select.select([self._connection], [], [], 0.05)
            except (OSError, ValueError):
                self._cancelled.set()
                return
            if not readable:
                continue
            try:
                data = self._connection.recv(1, socket.MSG_PEEK)
            except (BlockingIOError, InterruptedError):
                continue
            except OSError:
                self._cancelled.set()
                return
            if not data:
                self._cancelled.set()
                return
            # Bytes can still be arriving for the request body or a pipelined
            # request. Do not consume or misclassify them as a disconnect.
            self._stop.wait(0.05)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.2)
