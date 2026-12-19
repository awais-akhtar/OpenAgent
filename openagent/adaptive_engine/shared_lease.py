"""Lease counting for per-checkpoint shared stores (expert pool, prefix KV cache).

A registry hands out one lease per session on one shard per checkpoint and
destroys the shard when the last lease closes.
"""

from __future__ import annotations

import logging
import threading

from .failure_reporting import retain_cleanup_failure
from typing import Any, Callable, Set

logger = logging.getLogger(__name__)


class LeaseCountedShard:
    """Shard half.  The subclass sets ``_lock`` and ``_lease_count = 0``."""

    def acquire(self) -> None:
        with self._lock:
            self._lease_count += 1

    def release(self) -> int:
        """Decrement lease count; return new count."""
        with self._lock:
            self._lease_count = max(0, self._lease_count - 1)
            return self._lease_count

    @property
    def lease_count(self) -> int:
        with self._lock:
            return self._lease_count


class LeaseRegistry:
    """checkpoint_id -> shard map.  Subclasses supply the shard and lease types."""

    _KIND = "shared"

    def __init__(self) -> None:
        self._shards: dict = {}
        self._lock = threading.Lock()

    def _open_lease(
        self,
        checkpoint_id: str,
        create: Callable[[], Any],
        matches: Callable[[Any], bool],
        mismatch: str,
        lease_type: type,
    ) -> Any:
        with self._lock:
            shard = self._shards.get(checkpoint_id)
            if shard is None:
                shard = create()
                self._shards[checkpoint_id] = shard
                logger.info(
                    "phase2: new %s store for %s...", self._KIND, checkpoint_id[:16]
                )
            elif not matches(shard):
                raise ValueError(mismatch)
            shard.acquire()
            try:
                return lease_type(shard, self)
            except BaseException as primary:
                if shard.release() == 0:
                    self._shards.pop(checkpoint_id)
                    try:
                        self._clear_shard(shard)
                    except BaseException as cleanup:
                        retain_cleanup_failure(
                            primary,
                            lambda: self._clear_shard(shard),
                            cleanup,
                            "failed lease construction left shard cleanup pending: ",
                        )
                raise

    def _clear_shard(self, shard: Any) -> None:
        """Drop a retired shard's contents."""
        raise NotImplementedError

    def _release(self, shard: Any) -> None:
        with self._lock:
            if self._shards.get(shard.checkpoint_id) is not shard:
                raise ValueError(
                    f"{self._KIND} release belongs to a foreign or retired shard"
                )
            remaining = shard.release()
            if remaining == 0:
                try:
                    self._clear_shard(shard)
                except BaseException:
                    # Keep this lease counted while its close can be retried;
                    # another opener must not inherit an unowned shard.
                    shard.acquire()
                    raise
                self._shards.pop(shard.checkpoint_id, None)
        if remaining == 0:
            logger.info(
                "phase2: %s store destroyed (no more leases): %s...",
                self._KIND,
                shard.checkpoint_id[:16],
            )


class ShardLease:
    """Per-session handle: owns its pins and releases them with the lease."""

    _KIND = "shared"
    _MISSING = "cannot pin a missing item"

    def __init__(self, shard: Any, registry: LeaseRegistry) -> None:
        self._shard = shard
        self._registry = registry
        self._closed = False
        self._lock = threading.RLock()
        # Keys this lease pinned, so close() can unpin them
        self._pinned: Set[str] = set()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"{self._KIND} lease is closed")

    def pin(self, key: str) -> None:
        with self._lock:
            self._check_open()
            if key in self._pinned:
                return
            if not self._shard.pin(key):
                raise KeyError(self._MISSING)
            self._pinned.add(key)

    def unpin(self, key: str) -> None:
        with self._lock:
            self._check_open()
            if key not in self._pinned:
                return
            self._shard.unpin(key)
            self._pinned.discard(key)

    def metrics(self) -> dict:
        return self._shard.metrics()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            for key in list(self._pinned):
                self._shard.unpin(key)
                # Keep only pins that still need release if a later unpin
                # fails and the caller retries close().
                self._pinned.discard(key)
            self._registry._release(self._shard)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
