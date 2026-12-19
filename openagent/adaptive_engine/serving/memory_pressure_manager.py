"""Phase 2 Memory Manager — real-time memory pressure monitoring and preemption.

Monitors RAM, VRAM, and KV cache memory across all concurrent sessions.  When
usage crosses configurable thresholds it triggers:

1. **KV eviction** — removes LRU unpinned prefix entries from the shared KV cache.
2. **Expert eviction** — evicts LRU unpinned experts from the shared expert store.
3. **Request preemption** — pauses low-priority decode sequences at a forward
   step boundary. The current Phase 2 bridge does not release or persist the
   request's physical KV state, and the scheduler does not wait for pressure to
   clear before resuming paused work.

The manager runs as a background daemon thread and is wired into
``Phase2MultiSessionService`` automatically.

Architecture
------------
``MemorySnapshot``         -- point-in-time reading of system memory
``MemoryThresholds``       -- configurable pressure levels
``SystemMemoryProbe``      -- reads RSS, virtual, GPU VRAM via platform APIs
``Phase2MemoryManager``    -- background monitor + preemption controller
"""

from __future__ import annotations

import gc
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from ..failure_reporting import failure_detail

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional platform probes
# ---------------------------------------------------------------------------

try:
    import psutil

    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False

try:
    import pyopencl as cl

    _HAS_OPENCL = True
except ImportError:
    _HAS_OPENCL = False


# ---------------------------------------------------------------------------
# MemorySnapshot
# ---------------------------------------------------------------------------


@dataclass
class MemorySnapshot:
    """Point-in-time reading of memory usage."""

    timestamp: float = field(default_factory=time.monotonic)
    ram_used_bytes: int = 0
    ram_total_bytes: int = 0
    vram_used_bytes: Optional[int] = None
    vram_total_bytes: int = 0
    kv_cached_bytes: int = 0
    expert_ram_count: int = 0
    process_rss: int = 0

    @property
    def ram_fraction(self) -> float:
        return self.ram_used_bytes / max(1, self.ram_total_bytes)

    @property
    def vram_fraction(self) -> Optional[float]:
        if self.vram_used_bytes is None or self.vram_total_bytes <= 0:
            return None
        return self.vram_used_bytes / self.vram_total_bytes


# ---------------------------------------------------------------------------
# MemoryThresholds
# ---------------------------------------------------------------------------


@dataclass
class MemoryThresholds:
    """Configurable pressure levels that trigger management actions."""

    # Fractions of total RAM/VRAM that trigger each action
    ram_soft_pressure: float = 0.75  # start evicting cold experts/KV
    ram_hard_pressure: float = 0.88  # preempt decode sequences
    vram_soft_pressure: float = 0.80
    vram_hard_pressure: float = 0.92
    # Absolute KV cache bytes before eviction
    kv_soft_bytes: int = 2 << 30  # 2 GB
    kv_hard_bytes: int = 3 << 30  # 3 GB
    # Poll interval
    poll_interval_s: float = 2.0

    def __post_init__(self) -> None:
        for soft_name, hard_name in (
            ("ram_soft_pressure", "ram_hard_pressure"),
            ("vram_soft_pressure", "vram_hard_pressure"),
        ):
            soft = getattr(self, soft_name)
            hard = getattr(self, hard_name)
            if (
                type(soft) not in (int, float)
                or type(hard) not in (int, float)
                or not math.isfinite(soft)
                or not math.isfinite(hard)
                or not 0 <= soft <= hard <= 1
            ):
                raise ValueError(
                    "memory pressure fractions must be finite and ordered in [0, 1]"
                )
        for name in ("kv_soft_bytes", "kv_hard_bytes"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= 2**63 - 1:
                raise ValueError("KV pressure limits must be bounded nonnegative bytes")
        if self.kv_soft_bytes > self.kv_hard_bytes:
            raise ValueError("soft KV pressure must not exceed hard pressure")
        if (
            type(self.poll_interval_s) not in (int, float)
            or not math.isfinite(self.poll_interval_s)
            or not 0 < self.poll_interval_s <= 3600
        ):
            raise ValueError(
                "memory polling interval must be finite and within one hour"
            )


# ---------------------------------------------------------------------------
# SystemMemoryProbe
# ---------------------------------------------------------------------------


class SystemMemoryProbe:
    """Read current system and process memory usage."""

    def __init__(self) -> None:
        self._proc: Any = None
        if _HAS_PSUTIL:
            try:
                self._proc = psutil.Process(os.getpid())
            except Exception:
                pass

    def snapshot(
        self,
        kv_cached_bytes: int = 0,
        expert_ram_count: int = 0,
    ) -> MemorySnapshot:
        snap = MemorySnapshot(
            kv_cached_bytes=kv_cached_bytes,
            expert_ram_count=expert_ram_count,
        )

        if _HAS_PSUTIL:
            try:
                vm = psutil.virtual_memory()
                snap.ram_used_bytes = vm.used
                snap.ram_total_bytes = vm.total
                if self._proc is not None:
                    snap.process_rss = self._proc.memory_info().rss
            except Exception:
                pass

        # OpenCL VRAM probe (Intel Arc / any GPU)
        if _HAS_OPENCL:
            try:
                for plat in cl.get_platforms():
                    for dev in plat.get_devices(device_type=cl.device_type.GPU):
                        total = dev.get_info(cl.device_info.GLOBAL_MEM_SIZE)
                        snap.vram_total_bytes = max(snap.vram_total_bytes, total)
                        # OpenCL exposes capacity here, not current usage.
                        # Leave usage unknown instead of reporting a fabricated value.
                        break
                    else:
                        continue
                    break
            except Exception:
                pass

        return snap


# ---------------------------------------------------------------------------
# Phase2MemoryManager
# ---------------------------------------------------------------------------


class Phase2MemoryManager:
    """Background daemon that monitors memory and drives eviction/preemption.

    Wire it to the service::

        manager = Phase2MemoryManager(thresholds=MemoryThresholds())
        manager.set_expert_store(expert_lease)
        manager.set_kv_cache(kv_lease)
        manager.set_preemption_callback(scheduler.preempt_one)
        manager.start()
        # ... run sessions ...
        manager.stop()

    All callbacks are optional; the manager degrades gracefully to a pure
    metrics collector when they are not wired.
    """

    def __init__(
        self,
        thresholds: Optional[MemoryThresholds] = None,
        name: str = "phase2-memory-manager",
    ) -> None:
        self._thresholds = thresholds or MemoryThresholds()
        self._probe = SystemMemoryProbe()
        self._name = name

        # Wired resources (all optional)
        self._expert_store: Any = None
        self._kv_cache: Any = None
        self._preempt_cb: Optional[Callable[[], Any]] = None

        # State
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False

        # Telemetry
        self._snapshots: List[MemorySnapshot] = []
        self._max_snapshots = 120  # keep last 4 minutes at 2s interval
        self._evictions_expert = 0
        self._evictions_kv = 0
        self._preemptions = 0
        self._gc_runs = 0

    # ---- wiring -------------------------------------------------------------

    def set_expert_store(self, lease: Any) -> None:
        with self._lock:
            self._expert_store = lease

    def set_kv_cache(self, lease: Any) -> None:
        with self._lock:
            self._kv_cache = lease

    def set_preemption_callback(self, cb: Callable[[], Any]) -> None:
        if not callable(cb):
            raise TypeError("preemption callback must be callable")
        with self._lock:
            self._preempt_cb = cb

    # ---- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_ev.clear()
            thread = threading.Thread(target=self._run, daemon=True, name=self._name)
            self._thread = thread
            try:
                thread.start()
            except BaseException:
                self._thread = None
                self._running = False
                raise
        logger.info(
            "phase2: MemoryManager started (poll=%.1fs)",
            self._thresholds.poll_interval_s,
        )

    def stop(self, timeout: float = 5.0) -> None:
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or timeout < 0
        ):
            raise ValueError(
                "finite nonnegative memory manager shutdown timeout required"
            )
        self._stop_ev.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.ident is not None:
            if thread is threading.current_thread():
                raise RuntimeError("memory manager cannot join its own monitor thread")
            thread.join(timeout=timeout)
            if thread.is_alive():
                raise TimeoutError(
                    "memory manager did not stop before the shutdown deadline"
                )
        with self._lock:
            self._running = False
        logger.info("phase2: MemoryManager stopped")

    # ---- background loop ----------------------------------------------------

    def _run(self) -> None:
        while not self._stop_ev.wait(timeout=self._thresholds.poll_interval_s):
            try:
                self._tick()
            except Exception as exc:
                logger.warning(
                    "phase2: MemoryManager tick error: %s", failure_detail(exc)
                )

    def _tick(self) -> None:
        with self._lock:
            expert_store = self._expert_store
            kv_cache = self._kv_cache

        expert_ram = expert_store.metrics().get("ram_experts", 0) if expert_store else 0
        kv_bytes = kv_cache.metrics().get("kv_bytes_cached", 0) if kv_cache else 0

        snap = self._probe.snapshot(
            kv_cached_bytes=kv_bytes,
            expert_ram_count=expert_ram,
        )

        with self._lock:
            self._snapshots.append(snap)
            if len(self._snapshots) > self._max_snapshots:
                self._snapshots.pop(0)

        # Soft pressure — evict cold experts and KV entries
        kv_bytes_after_eviction = snap.kv_cached_bytes
        if (
            snap.ram_fraction >= self._thresholds.ram_soft_pressure
            or snap.kv_cached_bytes >= self._thresholds.kv_soft_bytes
        ):
            self._evict_experts(n=4)
            self._evict_kv(n=4)
            if kv_cache is not None:
                kv_bytes_after_eviction = kv_cache.metrics().get(
                    "kv_bytes_cached", kv_bytes_after_eviction
                )
            logger.debug("phase2: soft pressure — evicted cold expert and KV entries")

        if (
            snap.vram_fraction is not None
            and snap.vram_fraction >= self._thresholds.vram_soft_pressure
        ):
            logger.debug("phase2: soft VRAM pressure noted")

        # Hard pressure — preempt a decode sequence
        if (
            snap.ram_fraction >= self._thresholds.ram_hard_pressure
            or kv_bytes_after_eviction >= self._thresholds.kv_hard_bytes
        ):
            self._preempt()
            self._run_gc()

        if (
            snap.vram_fraction is not None
            and snap.vram_fraction >= self._thresholds.vram_hard_pressure
        ):
            self._run_gc()

    def _evict_kv(self, n: int = 4) -> None:
        """Release unpinned prefixes through the owning lease."""
        with self._lock:
            lease = self._kv_cache
        if lease is None:
            return
        evicted = lease.evict_unpinned(n)
        with self._lock:
            self._evictions_kv += evicted

    def _evict_experts(self, n: int = 4) -> None:
        """Release unpinned host experts through the owning lease."""
        with self._lock:
            lease = self._expert_store
        if lease is None:
            return
        evicted = lease.evict_unpinned_ram(n)
        with self._lock:
            self._evictions_expert += evicted

    def _preempt(self) -> None:
        with self._lock:
            cb = self._preempt_cb
        if cb is None:
            return
        try:
            req = cb()
            if req is not None:
                with self._lock:
                    self._preemptions += 1
                logger.debug(
                    "phase2: preempted request %s", getattr(req, "request_id", "?")
                )
        except Exception as exc:
            logger.warning("phase2: preemption callback error: %s", failure_detail(exc))

    def _run_gc(self) -> None:
        gc.collect()
        with self._lock:
            self._gc_runs += 1

    # ---- telemetry ----------------------------------------------------------

    def latest_snapshot(self) -> Optional[MemorySnapshot]:
        with self._lock:
            return self._snapshots[-1] if self._snapshots else None

    def metrics(self) -> dict:
        with self._lock:
            snap = self._snapshots[-1] if self._snapshots else MemorySnapshot()
            return {
                "mem_ram_used_bytes": snap.ram_used_bytes,
                "mem_ram_total_bytes": snap.ram_total_bytes,
                "mem_ram_fraction": round(snap.ram_fraction, 3),
                "mem_vram_used_bytes": snap.vram_used_bytes,
                "mem_vram_fraction": (
                    round(snap.vram_fraction, 3)
                    if snap.vram_fraction is not None
                    else None
                ),
                "mem_kv_cached_bytes": snap.kv_cached_bytes,
                "mem_process_rss": snap.process_rss,
                "mem_kv_evictions": self._evictions_kv,
                "mem_expert_evictions": self._evictions_expert,
                "mem_preemptions": self._preemptions,
                "mem_gc_runs": self._gc_runs,
                "mem_snapshots_kept": len(self._snapshots),
                "mem_psutil_available": _HAS_PSUTIL,
            }


__all__ = [
    "MemorySnapshot",
    "MemoryThresholds",
    "SystemMemoryProbe",
    "Phase2MemoryManager",
]
