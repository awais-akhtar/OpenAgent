"""Phase 1B+: JIT Weight Pinning
Just-In-Time expert pinning to VRAM/RAM based on routing decisions.

Implements dynamic expert placement that pins experts to memory RIGHT BEFORE
they're needed, maximizing cache efficiency and minimizing unnecessary transfers.

Target: >0.85 tok/s (Phase 1C)

NOT IN THE PRODUCTION PATH: the production Phase 1B mechanisms are
``expert_store.DiskExpertStore`` / ``expert_runtime.SparseExpertRuntime``
bound by ``phase1b_adapter.Phase1BOptimizedSession``.  This module is an
experimental component library; its threads own an explicit stop event and
a joined shutdown, and it never fabricates expert payloads.
"""

import time
import threading
import math
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# A16: JIT Weight Pinning — Pin experts at compute time, not ahead
# ============================================================================


@dataclass
class JITPinRequest:
    """Request to pin expert to memory immediately."""

    expert_id: str
    target_tier: str  # 'vram', 'ram'
    urgency: float  # 0.0 (low) to 1.0 (critical - needed now)
    requested_at: float = field(default_factory=time.time)
    pinned_at: Optional[float] = None


class JITWeightPinner:
    """
    Just-In-Time weight pinning: pin experts RIGHT BEFORE compute.

    Philosophy:
    - Don't pre-load everything (wastes memory)
    - Don't load on-demand (adds latency)
    - Pin just-in-time (balances memory + speed)

    Strategy:
    1. Router makes decision: "layer 0 needs expert 5"
    2. JIT check: is expert 5 already in target tier?
       - YES: use immediately (instant)
       - NO: pin now from disk (overlapped)
    3. While pinning: compute on other experts (async)
    4. By time we need expert 5: it's ready

    Speedup: Expert available with <1ms overhead (usually 0ms)
    """

    def __init__(
        self,
        expert_store,  # TieredExpertStore
        max_pin_queue: int = 32,
        pin_timeout_ms: int = 50,
        loader=None,  # callable(expert_id) -> bytes; required to pin
    ):
        if loader is not None and not callable(loader):
            raise TypeError("expert payload loader must be callable")
        if (
            type(max_pin_queue) is not int
            or max_pin_queue <= 0
            or type(pin_timeout_ms) is not int
            or pin_timeout_ms <= 0
        ):
            raise ValueError("positive pin queue and timeout required")
        self.expert_store = expert_store
        self.loader = loader
        self.max_pin_queue = max_pin_queue
        self.pin_timeout_ms = pin_timeout_ms

        # Pin queue (FIFO)
        self.pin_queue = []  # List[JITPinRequest]
        self.pinning_in_progress = {}  # {expert_id: Future}

        # Metrics
        self.total_pins_requested = 0
        self.total_pins_completed = 0
        self.pins_just_in_time = 0  # Pinned before needed
        self.pins_late = 0  # Needed before pinning complete

        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._stop = threading.Event()
        self.pin_errors = 0
        self.pin_thread = None

    def start_pin_thread(self):
        """Start background pinning thread."""
        if self.pin_thread is not None:
            return
        if self.loader is None:
            raise RuntimeError("JIT pinning requires an explicit expert payload loader")
        self._stop.clear()
        self.pin_thread = threading.Thread(
            target=self._pin_loop,
            name="openagent-jit-pinner",
            daemon=True,
        )
        self.pin_thread.start()
        logger.info("JIT pinning thread started")

    def _pin_loop(self):
        """Background thread: process pin requests."""
        while not self._stop.is_set():
            request = self._get_next_pin_request(timeout=0.1)
            if request is None:
                continue
            self._pin_expert(request)

    def stop_pin_thread(self, timeout: float = 5.0) -> None:
        """Stop the pinning thread and wait for it; raise if it survives."""
        thread = self.pin_thread
        self._stop.set()
        with self._wake:
            self._wake.notify_all()
        if thread is None:
            return
        thread.join(timeout)
        if thread.is_alive():
            raise RuntimeError("JIT pinning thread did not stop")
        self.pin_thread = None

    def _get_next_pin_request(self, timeout: float) -> Optional[JITPinRequest]:
        """Get next pin request from queue."""
        with self._wake:
            if not self.pin_queue and not self._stop.is_set():
                self._wake.wait(timeout)
            if not self.pin_queue or self._stop.is_set():
                return None

            # Prioritize by urgency (highest first)
            self.pin_queue.sort(key=lambda r: r.urgency, reverse=True)
            request = self.pin_queue.pop(0)
            return request

    def _pin_expert(self, request: JITPinRequest):
        """Pin expert to target tier."""
        expert_id = request.expert_id
        target_tier = request.target_tier

        try:
            expert_data = self.expert_store.ram_hot_store.get(expert_id)
            if expert_data is None:
                expert_data = self.loader(expert_id)
            if not isinstance(expert_data, (bytes, bytearray, memoryview)) or not len(
                expert_data
            ):
                raise ValueError("expert payload loader returned no bytes")

            # Pin to target tier
            if target_tier == "ram":
                self.expert_store.pin_to_ram(expert_id, expert_data)

            with self._lock:
                request.pinned_at = time.time()
                self.total_pins_completed += 1

                # Check if pinned in time
                if (
                    request.pinned_at - request.requested_at
                    < self.pin_timeout_ms / 1000
                ):
                    self.pins_just_in_time += 1
                else:
                    self.pins_late += 1

        except Exception as e:
            with self._lock:
                self.pin_errors += 1
            logger.error(f"Failed to pin {expert_id}: {e}")

    def request_pin(
        self,
        expert_ids: Set[str],
        layer_id: int,
        target_tier: str = "ram",
        urgency: float = 0.5,
    ):
        """
        Request JIT pin for experts in layer.

        Args:
            expert_ids: Experts to pin
            layer_id: Which layer (for priority)
            target_tier: Pin to 'ram' or 'vram'
            urgency: 0.0 (low) to 1.0 (critical)
        """
        if self.loader is None:
            raise RuntimeError("JIT pinning requires an explicit expert payload loader")
        if target_tier != "ram":
            raise ValueError("JIT pinning currently supports RAM only")
        if (
            type(urgency) not in (int, float)
            or not math.isfinite(urgency)
            or not 0 <= urgency <= 1
            or type(layer_id) is not int
            or layer_id < 0
            or not isinstance(expert_ids, (set, frozenset))
            or any(
                type(expert_id) is not str or not expert_id for expert_id in expert_ids
            )
        ):
            raise ValueError("valid expert IDs, layer and urgency required")
        with self._wake:
            if len(expert_ids) > self.max_pin_queue - len(self.pin_queue):
                raise RuntimeError("JIT pin queue capacity exceeded")

            for expert_id in expert_ids:
                request = JITPinRequest(
                    expert_id=expert_id,
                    target_tier=target_tier,
                    urgency=urgency,
                )
                self.pin_queue.append(request)
                self.total_pins_requested += 1
            self._wake.notify_all()

    def get_pin_rate(self) -> float:
        """Get percentage of experts pinned just-in-time."""
        with self._lock:
            total = self.pins_just_in_time + self.pins_late
            if total == 0:
                return 0.0
            return self.pins_just_in_time / total

    def get_metrics(self) -> Dict:
        """Get JIT pinning metrics."""
        with self._lock:
            total = self.pins_just_in_time + self.pins_late
            return {
                "total_pins_requested": self.total_pins_requested,
                "total_pins_completed": self.total_pins_completed,
                "pins_just_in_time": self.pins_just_in_time,
                "pins_late": self.pins_late,
                "jit_rate": self.pins_just_in_time / total if total > 0 else 0.0,
                "queue_size": len(self.pin_queue),
            }


# ============================================================================
# A17: Smart Pinning Strategy — Predict + pin proactively
# ============================================================================


class SmartPinningStrategy:
    """
    Predict which experts will be needed and pin them intelligently.

    Combines:
    - Router predictions (next layer experts)
    - Learning cache (hot experts)
    - Layer depth (deeper layers more likely to reuse)

    Result: Experts almost always ready when needed
    """

    def __init__(self, jit_pinner: JITWeightPinner, learning_cache):
        self.jit_pinner = jit_pinner
        self.learning_cache = learning_cache

    def predict_and_pin(
        self,
        current_layer: int,
        router_predictions: Dict[int, Set[str]],
    ):
        """
        Predict future experts and pin them now.

        Logic:
        1. Router predicts next 2 layers
        2. Learning cache identifies hot experts
        3. Combine predictions with urgency
        4. Pin to RAM (most likely) or VRAM (most critical)
        """
        # Combine predictions with learning
        to_pin = set()

        for offset, predicted_experts in router_predictions.items():
            if offset > 2:
                continue  # Only care about next 2 layers

            to_pin.update(predicted_experts or set())

            # Add hot experts from learning cache
            next_layer = current_layer + offset
            hot_experts = self.learning_cache.get_hot_experts(next_layer, top_k=8)
            for expert_id, _ in hot_experts:
                to_pin.add(expert_id)

        # Pin with urgency based on offset
        if to_pin:
            urgency = 1.0 - (len(to_pin) / 20.0)  # More experts = lower urgency
            self.jit_pinner.request_pin(
                expert_ids=to_pin,
                layer_id=current_layer,
                target_tier="ram",
                urgency=max(0.3, min(1.0, urgency)),
            )


# ============================================================================
# A18: Adaptive Pin Budget — Manage VRAM/RAM usage
# ============================================================================


class AdaptivePinBudget:
    """
    Dynamically manage how many experts stay pinned based on:
    - Available memory
    - Access patterns
    - Performance metrics

    Goal: Always use available memory efficiently
    """

    def __init__(
        self,
        expert_store,
        max_ram_experts: int = 16,
        max_vram_experts: int = 4,
        min_free_memory_mb: int = 512,
    ):
        self.expert_store = expert_store
        self.max_ram_experts = max_ram_experts
        self.max_vram_experts = max_vram_experts
        self.min_free_memory_mb = min_free_memory_mb

        # Current state
        self.current_ram_experts = 0
        self.current_vram_experts = 0

        self._lock = threading.RLock()

    def check_and_adjust(self) -> bool:
        """
        Check memory usage and adjust pin budget.

        Returns:
            True if adjustments made, False if stable
        """
        try:
            import psutil
        except ImportError:
            return False

        vm = psutil.virtual_memory()
        available_mb = vm.available / (1024 * 1024)

        adjustments_made = False

        with self._lock:
            # If memory running low, reduce pins
            if available_mb < self.min_free_memory_mb:
                if self.max_ram_experts > 4:
                    self.max_ram_experts -= 2
                    adjustments_made = True
                    logger.info(f"Reduced RAM pin budget to {self.max_ram_experts}")

            # If memory abundant, increase pins
            elif available_mb > self.min_free_memory_mb * 3:
                if self.max_ram_experts < 32:
                    self.max_ram_experts += 2
                    adjustments_made = True
                    logger.info(f"Increased RAM pin budget to {self.max_ram_experts}")

        return adjustments_made

    def get_budget(self) -> Dict:
        """Get current pin budgets."""
        with self._lock:
            return {
                "max_ram_experts": self.max_ram_experts,
                "max_vram_experts": self.max_vram_experts,
                "min_free_memory_mb": self.min_free_memory_mb,
            }


# ============================================================================
# A19: Integrated JIT Execution — Unified with A12-A15
# ============================================================================


class JITOptimizedExecution:
    """
    Unified execution with all optimizations:
    - TieredExpertStore (A12)
    - BatchUnion (A13)
    - Prefetch (A14)
    - JIT pinning (NEW)
    - Smart strategy (NEW)
    - Adaptive budget (NEW)
    """

    def __init__(
        self,
        base_session,
        model_family: str,
        expert_store,
        prefetcher,
        learning_cache,
        loader,
    ):
        self.base_session = base_session
        self.model_family = model_family
        self.expert_store = expert_store
        self.prefetcher = prefetcher
        self.learning_cache = learning_cache

        # JIT components
        self.jit_pinner = JITWeightPinner(expert_store, loader=loader)
        self.jit_pinner.start_pin_thread()

        self.smart_strategy = SmartPinningStrategy(self.jit_pinner, learning_cache)
        self.pin_budget = AdaptivePinBudget(expert_store)

        # Metrics
        self.forward_count = 0
        self.total_tokens_processed = 0
        self.total_forward_ms = 0.0

        self._lock = threading.RLock()

    def forward(self, input_tokens: List[int]) -> tuple:
        """
        Forward with all optimizations including JIT pinning.

        Flow:
        1. Predict next layers (prefetch)
        2. JIT pin predicted experts to RAM (smart strategy)
        3. Router decides actual experts
        4. Experts already pinned (instant)
        5. Compute
        6. Record routing (learning)
        """
        start_time = time.perf_counter()

        # Step 1: Predict next layers
        current_layer = getattr(self.base_session, "current_layer", 0)
        predictions = self.prefetcher.predict_next_experts(input_tokens, current_layer)

        # Step 2: JIT pin predicted experts
        self.smart_strategy.predict_and_pin(current_layer, predictions)

        # Step 3-5: Base forward (experts already ready)
        logits = self.base_session.forward(input_tokens)

        # Step 6: Record routing
        if self.learning_cache and hasattr(self.base_session, "routing_decisions"):
            routing = self.base_session.routing_decisions
            self.learning_cache.record_routing(routing)

        # Adjust pin budget based on memory
        self.pin_budget.check_and_adjust()

        end_time = time.perf_counter()
        forward_ms = (end_time - start_time) * 1000

        with self._lock:
            self.forward_count += 1
            self.total_tokens_processed += len(input_tokens)
            self.total_forward_ms += forward_ms

        metadata = {
            "forward_ms": forward_ms,
            "tok_per_sec": len(input_tokens) / (end_time - start_time)
            if (end_time - start_time) > 0
            else 0,
            "jit_pin_rate": self.jit_pinner.get_pin_rate(),
            "prefetch_hit_rate": self.prefetcher.get_hit_rate()
            if self.prefetcher
            else 0.0,
            "pin_budget": self.pin_budget.get_budget(),
        }

        return logits, metadata

    def close(self):
        self.jit_pinner.stop_pin_thread()

    def get_metrics(self) -> Dict:
        """Get detailed metrics."""
        with self._lock:
            avg_forward_ms = (
                self.total_forward_ms / self.forward_count
                if self.forward_count > 0
                else 0.0
            )
            total_tokens = self.total_tokens_processed
            total_forward_ms = self.total_forward_ms

        return {
            "model_family": self.model_family,
            "forward_count": self.forward_count,
            "avg_forward_ms": avg_forward_ms,
            "avg_tok_per_sec": (
                total_tokens / (total_forward_ms / 1000) if total_forward_ms > 0 else 0
            ),
            "jit_pinning": self.jit_pinner.get_metrics(),
            "prefetch_hit_rate": self.prefetcher.get_hit_rate()
            if self.prefetcher
            else None,
            "learning_cache_layers": len(self.learning_cache.routing_history)
            if self.learning_cache
            else None,
        }
