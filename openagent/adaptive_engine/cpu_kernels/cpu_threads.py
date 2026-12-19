"""Scoped BLAS limits for dedicated operator processes."""

from contextlib import contextmanager
from importlib.util import find_spec
import os


def interactive_blas_threads():
    """Threads for token-by-token inference, or None when they cannot be limited.

    Small matrix products stall when the BLAS pool also spans the slow cores of a
    hybrid processor; half the logical processors, at most eight, avoids that.
    """
    if find_spec("threadpoolctl") is None:
        return None
    return min(8, max(1, (os.cpu_count() or 2) // 2))


@contextmanager
def blas_thread_scope(threads=None):
    """Do not use concurrently with unrelated BLAS users in the same process."""
    if threads is None:
        yield
        return
    if type(threads) is not int or threads <= 0:
        raise ValueError("BLAS threads must be a positive integer")
    try:
        from threadpoolctl import threadpool_limits
    except ImportError as exc:
        raise RuntimeError(
            "BLAS controls require the engine extra (threadpoolctl)"
        ) from exc
    with threadpool_limits(limits=threads, user_api="blas"):
        yield
