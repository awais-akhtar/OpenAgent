"""Experimental asynchronous expert reads and standalone scheduling utilities.

The reader pool implements concurrent, prioritized per-expert reads. The
coalescer and adaptive-concurrency helper are independent utilities; they are
not wired into the pool and should not be interpreted as active optimizations.

NOT IN THE PRODUCTION PATH: the production Phase 1B mechanisms are
``expert_store.DiskExpertStore`` / ``expert_runtime.SparseExpertRuntime``
bound by ``phase1b_adapter.Phase1BOptimizedSession``.  This module is an
experimental component library; its threads own an explicit stop event and
a joined shutdown, and it never fabricates expert payloads.

"""

import asyncio
import threading
import time
from typing import Dict, List, Optional, Set, Tuple, Callable
from dataclasses import dataclass, field
import logging
import math

logger = logging.getLogger(__name__)


# ============================================================================
# A20: Advanced Async Pool — Multi-threaded I/O with prioritization
# ============================================================================


def _resolve_future(future, value):
    if not future.done():
        future.set_result(value)


def _fail_future(future, error):
    if not future.done():
        future.set_exception(error)


def _post_to_loop(future, callback, value):
    try:
        future.get_loop().call_soon_threadsafe(callback, future, value)
    except RuntimeError:
        # The awaiting loop already closed; nobody is left to receive it.
        logger.debug("async I/O result dropped: event loop is closed")


@dataclass
class IORequest:
    """Advanced I/O request with priority and coalescing."""

    expert_id: str
    priority: float  # 0.0 (low) to 1.0 (critical)
    requested_at: float = field(default_factory=time.time)
    future: Optional[asyncio.Future] = None
    bytes_requested: int = 0
    coalesced_with: Set[str] = field(default_factory=set)


class AdvancedAsyncIOPool:
    """
    Experimental async pool for concurrent, prioritized expert reads:

    1. **Concurrent reads**: N worker threads, each with dedicated I/O
    2. **Priority queue**: Critical experts (prefetch near-miss) go first
    3. **Metrics**: Track I/O time, throughput, failures, and queue depth
    """

    def __init__(
        self,
        num_workers: int = 4,
        max_queue_depth: int = 64,
        coalesce_threshold_bytes: int = 4096,
        reader: Optional[Callable[[str], bytes]] = None,
    ):
        for value, name in (
            (num_workers, "num_workers"),
            (max_queue_depth, "max_queue_depth"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(coalesce_threshold_bytes, bool)
            or not isinstance(coalesce_threshold_bytes, int)
            or coalesce_threshold_bytes < 0
        ):
            raise ValueError("coalesce_threshold_bytes must be a non-negative integer")
        if reader is not None and not callable(reader):
            raise TypeError("expert reader must be callable")
        self.reader = reader
        self.num_workers = num_workers
        self.max_queue_depth = max_queue_depth
        self.coalesce_threshold_bytes = coalesce_threshold_bytes

        # Priority queue (higher priority = earlier)
        self.priority_queue = []  # List[IORequest]
        self.pending = {}  # {expert_id: IORequest}

        # Worker threads
        self.worker_threads = []
        self.stop_workers = threading.Event()

        # Metrics
        self.total_reads = 0
        self.total_bytes_read = 0
        self.total_io_time_ms = 0.0
        self.coalesced_count = 0

        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self.failed_reads = 0

    def start_workers(self):
        """Start N worker threads for async I/O."""
        if self.reader is None:
            raise RuntimeError("async expert I/O requires an explicit reader")
        try:
            with self._wake:
                if self.worker_threads:
                    return
                self.stop_workers.clear()
                for i in range(self.num_workers):
                    thread = threading.Thread(
                        target=self._worker_loop,
                        args=(i,),
                        name=f"openagent-async-io-{i}",
                        daemon=True,
                    )
                    thread.start()
                    self.worker_threads.append(thread)
        except BaseException as error:
            try:
                self.shutdown()
            except BaseException as cleanup:
                error.add_note(f"async I/O worker startup cleanup failed: {cleanup}")
            raise
        logger.info(f"Started {self.num_workers} async I/O workers")

    def _worker_loop(self, worker_id: int):
        """Worker thread: process I/O requests from queue."""
        logger.debug(f"Worker {worker_id} started")

        while not self.stop_workers.is_set():
            request = self._get_next_request(timeout=0.1)
            if request is None:
                continue
            self._process_request(request, worker_id)

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop every worker and wait for it; raise if any survives."""
        with self._wake:
            self.stop_workers.set()
            self._wake.notify_all()
            pending = list(self.pending.values())
            self.pending.clear()
            self.priority_queue.clear()
        for request in pending:
            if request.future is not None and not request.future.done():
                _post_to_loop(
                    request.future,
                    _fail_future,
                    RuntimeError("async I/O pool shut down"),
                )
        survivors = []
        for thread in self.worker_threads:
            thread.join(timeout)
            if thread.is_alive():
                survivors.append(thread.name)
        if survivors:
            raise RuntimeError(
                "async I/O workers did not stop: " + ", ".join(survivors)
            )
        self.worker_threads = []

    def _get_next_request(self, timeout: float) -> Optional[IORequest]:
        """Get next request from priority queue."""
        with self._wake:
            if not self.priority_queue and not self.stop_workers.is_set():
                self._wake.wait(timeout)
            if not self.priority_queue or self.stop_workers.is_set():
                return None

            # Sort by priority (descending)
            self.priority_queue.sort(key=lambda r: r.priority, reverse=True)
            request = self.priority_queue.pop(0)
            return request

    def _process_request(self, request: IORequest, worker_id: int):
        """Process single I/O request."""
        start = time.perf_counter()
        try:
            expert_data = self._disk_read(request.expert_id)
            request.bytes_requested = len(expert_data)
            with self._lock:
                self.total_reads += 1
                self.total_bytes_read += request.bytes_requested
            outcome, value = _resolve_future, expert_data
        except Exception as e:
            with self._lock:
                self.failed_reads += 1
            logger.error(f"I/O failed for {request.expert_id}: {e}")
            outcome, value = _fail_future, e
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            with self._lock:
                self.total_io_time_ms += elapsed
                self.pending.pop(request.expert_id, None)
        if request.future is not None and not request.future.done():
            _post_to_loop(request.future, outcome, value)

    def _disk_read(self, expert_id: str) -> bytes:
        """Read one expert through the configured reader."""
        if self.reader is None:
            raise RuntimeError("async expert I/O requires an explicit reader")
        data = self.reader(expert_id)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("expert reader must return bytes")
        return bytes(data)

    async def async_load_expert(
        self,
        expert_id: str,
        priority: float = 0.5,
    ) -> bytes:
        """
        Load expert asynchronously with priority.

        Args:
            expert_id: Which expert
            priority: 0.0 (low) to 1.0 (critical)

        Returns:
            Expert data
        """
        if type(expert_id) is not str or not expert_id:
            raise ValueError("nonempty expert identifier required")
        if (
            type(priority) not in (int, float)
            or not math.isfinite(priority)
            or not 0 <= priority <= 1
        ):
            raise ValueError("finite expert priority between zero and one required")
        loop = asyncio.get_running_loop()
        if not self.worker_threads or self.stop_workers.is_set():
            raise RuntimeError("async I/O pool is not running")
        with self._wake:
            # Re-check under the lock: a request queued after shutdown never resolves.
            if self.stop_workers.is_set():
                raise RuntimeError("async I/O pool is not running")
            existing = self.pending.get(expert_id)
            if existing is not None and existing.future is not None:
                future = existing.future
                if future.get_loop() is not loop:
                    raise RuntimeError(
                        "pending expert read belongs to another event loop"
                    )
            else:
                if len(self.priority_queue) >= self.max_queue_depth:
                    raise RuntimeError("async I/O queue is full")
                future = loop.create_future()
                request = IORequest(
                    expert_id=expert_id, priority=priority, future=future
                )
                self.pending[expert_id] = request
                self.priority_queue.append(request)
                self._wake.notify()
        return await asyncio.shield(future)

    def get_throughput_mbps(self) -> float:
        """Calculate I/O throughput in MB/s."""
        with self._lock:
            if self.total_io_time_ms == 0:
                return 0.0

            total_mb = self.total_bytes_read / (1024 * 1024)
            total_sec = self.total_io_time_ms / 1000

            return total_mb / total_sec if total_sec > 0 else 0.0

    def get_coalescing_rate(self) -> float:
        """Get percentage of reads coalesced."""
        with self._lock:
            if self.total_reads == 0:
                return 0.0
            return self.coalesced_count / self.total_reads

    def get_metrics(self) -> Dict:
        """Get advanced async metrics."""
        with self._lock:
            return {
                "total_reads": self.total_reads,
                "total_bytes_read": self.total_bytes_read,
                "total_io_time_ms": self.total_io_time_ms,
                "failed_reads": self.failed_reads,
                "coalesced_reads": self.coalesced_count,
                "throughput_mbps": self.get_throughput_mbps(),
                "coalescing_rate": self.get_coalescing_rate(),
                "queue_depth": len(self.priority_queue),
                "num_workers": self.num_workers,
            }


# ============================================================================
# A21: I/O Coalescing — Combine adjacent reads
# ============================================================================


class IOCoalescer:
    """
    Intelligently combine small I/O requests into larger ones.

    Example:
    - Request: experts at positions 0, 4, 8 (bytes)
    - Single read: positions 0-8 (one I/O instead of 3)
    - Savings: 2 I/Os avoided
    """

    def __init__(self, max_coalesce_gap_bytes: int = 1024):
        if (
            isinstance(max_coalesce_gap_bytes, bool)
            or not isinstance(max_coalesce_gap_bytes, int)
            or max_coalesce_gap_bytes < 0
        ):
            raise ValueError("max_coalesce_gap_bytes must be a non-negative integer")
        self.max_coalesce_gap_bytes = max_coalesce_gap_bytes
        self._lock = threading.RLock()

    def coalesce_requests(
        self,
        requests: List[Tuple[str, int, int]],  # (expert_id, offset, size)
    ) -> List[Tuple[int, int]]:  # Coalesced (offset, size)
        """
        Coalesce overlapping or nearby I/O requests.

        Args:
            requests: List of (expert_id, offset, size)

        Returns:
            List of coalesced (offset, size) ranges
        """
        if not requests:
            return []

        for expert_id, offset, size in requests:
            if not isinstance(expert_id, str) or not expert_id:
                raise ValueError("expert_id must be a non-empty string")
            if (
                isinstance(offset, bool)
                or not isinstance(offset, int)
                or offset < 0
                or isinstance(size, bool)
                or not isinstance(size, int)
                or size <= 0
            ):
                raise ValueError(
                    "request offsets must be non-negative and sizes positive"
                )
        if len({request[0] for request in requests}) != 1:
            raise ValueError(
                "coalescing requires requests from one expert backing file"
            )

        with self._lock:
            # Sort by offset
            sorted_reqs = sorted(requests, key=lambda x: x[1])

            coalesced = []
            current_offset = sorted_reqs[0][1]
            current_end = current_offset + sorted_reqs[0][2]

            for _, offset, size in sorted_reqs[1:]:
                # Check if we should coalesce
                gap = offset - current_end
                if gap <= self.max_coalesce_gap_bytes:
                    # Coalesce
                    current_end = max(current_end, offset + size)
                else:
                    # Gap too large, save current and start new
                    coalesced.append((current_offset, current_end - current_offset))
                    current_offset = offset
                    current_end = offset + size

            # Save last range
            coalesced.append((current_offset, current_end - current_offset))

            return coalesced


# ============================================================================
# A22: Adaptive Concurrency — Auto-tune worker count
# ============================================================================


class AdaptiveConcurrency:
    """
    Automatically adjust number of concurrent I/O workers based on:
    - Queue depth (high queue = add workers)
    - I/O latency (high latency = add workers)
    - CPU usage (high CPU = reduce workers)
    """

    def __init__(
        self,
        initial_workers: int = 4,
        min_workers: int = 2,
        max_workers: int = 16,
    ):
        bounds = (initial_workers, min_workers, max_workers)
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in bounds
        ):
            raise ValueError("worker limits must be positive integers")
        if not min_workers <= initial_workers <= max_workers:
            raise ValueError("worker limits must satisfy min <= initial <= max")
        self.current_workers = initial_workers
        self.min_workers = min_workers
        self.max_workers = max_workers

        self.queue_depth_history = []
        self.io_latency_history = []

        self._lock = threading.RLock()

    def update(
        self,
        queue_depth: int,
        avg_io_latency_ms: float,
        cpu_percent: float,
    ) -> int:
        """
        Calculate new worker count based on current state.

        Returns:
            Recommended number of workers
        """
        if (
            type(queue_depth) is not int
            or queue_depth < 0
            or type(avg_io_latency_ms) not in (int, float)
            or not math.isfinite(avg_io_latency_ms)
            or avg_io_latency_ms < 0
            or type(cpu_percent) not in (int, float)
            or not math.isfinite(cpu_percent)
            or not 0 <= cpu_percent <= 100
        ):
            raise ValueError(
                "finite nonnegative I/O metrics and bounded CPU percentage required"
            )
        with self._lock:
            self.queue_depth_history.append(queue_depth)
            self.io_latency_history.append(avg_io_latency_ms)

            # Keep only last 10 samples
            if len(self.queue_depth_history) > 10:
                self.queue_depth_history.pop(0)
            if len(self.io_latency_history) > 10:
                self.io_latency_history.pop(0)

            # Calculate trend
            avg_queue = sum(self.queue_depth_history) / len(self.queue_depth_history)
            avg_latency = sum(self.io_latency_history) / len(self.io_latency_history)

            # Decision logic
            if avg_queue > 32 and avg_latency > 50:
                # Queue backing up, slow I/O = add workers
                self.current_workers = min(self.max_workers, self.current_workers + 1)

            elif avg_queue < 8 and avg_latency < 20:
                # Queue empty, fast I/O = remove workers
                self.current_workers = max(self.min_workers, self.current_workers - 1)

            # Cap by CPU usage
            if cpu_percent > 80:
                self.current_workers = max(self.min_workers, self.current_workers - 1)

            return self.current_workers


# ============================================================================
# Integrated Advanced Async Execution
# ============================================================================


class AdvancedAsyncExecution:
    """
    Lifecycle wrapper around the experimental prioritized async pool.
    """

    def __init__(self, reader: Optional[Callable[[str], bytes]] = None):
        if reader is None or not callable(reader):
            raise ValueError(
                "AdvancedAsyncExecution requires an explicit expert reader"
            )
        self.async_pool = AdvancedAsyncIOPool(num_workers=4, reader=reader)
        self.async_pool.start_workers()

        self.coalescer = IOCoalescer()
        self.adaptive_concurrency = AdaptiveConcurrency()

    def get_all_metrics(self) -> Dict:
        """Get comprehensive async metrics."""
        return {
            "async_pool": self.async_pool.get_metrics(),
            "concurrency": {
                "current_workers": self.adaptive_concurrency.current_workers,
                "min_workers": self.adaptive_concurrency.min_workers,
                "max_workers": self.adaptive_concurrency.max_workers,
            },
        }

    def close(self) -> None:
        self.async_pool.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("✓ Advanced Async I/O (A20-A22) loaded")
    print("✓ Ready for zero-blocking I/O performance")
