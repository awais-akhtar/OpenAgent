"""Retryable bounded shutdown for resources with potentially blocking close calls."""

from dataclasses import dataclass, field
import threading

from ..adaptive_engine.failure_reporting import add_failure_note, failure_detail


@dataclass
class _CloseAttempt:
    done: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


class BoundedClosers:
    """Keep timed-out close workers owned until they finish or can be retried."""

    def __init__(self):
        self._lock = threading.Lock()
        self._attempts = {}

    def close_all(self, resources):
        failures = []
        with self._lock:
            for name, callback, timeout in resources:
                attempt = self._attempts.get(name)
                if attempt is None:
                    attempt = _CloseAttempt()

                    def run(callback=callback, attempt=attempt):
                        try:
                            callback()
                        except BaseException as error:
                            attempt.error = error
                        finally:
                            attempt.done.set()

                    thread = threading.Thread(
                        target=run, name=f"openagent-close-{name}", daemon=True
                    )
                    thread.start()
                    self._attempts[name] = attempt
                if not attempt.done.wait(timeout):
                    failures.append(TimeoutError(f"{name} close is still running"))
                elif attempt.error is not None:
                    failures.append(attempt.error)
                    del self._attempts[name]  # A subsequent close may retry.
            if failures:
                primary = failures[0]
                for failure in failures[1:]:
                    add_failure_note(
                        primary, "additional close failure: " + failure_detail(failure)
                    )
                raise primary
