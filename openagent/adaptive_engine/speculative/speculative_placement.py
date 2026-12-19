"""Phase 1D: Speculative Expert Pre-Placement.

The Phase 1B/1C prefetch controllers submit I/O hints *after* a layer completes
its routing decision.  Speculative placement goes one step further: it predicts
which experts will be needed *before* the routing token arrives, using a Markov
chain trained over the session's own routing history, and pre-moves those experts
to a warmer tier (disk → RAM or RAM → VRAM) so they are already staged when the
router makes its decision.

Architecture
------------
``RoutingMarkovChain``
    Learns transition probabilities between routing patterns across tokens.
    A "pattern" is the sorted tuple of expert IDs fired in one layer.  The
    chain tracks P(next_pattern | current_pattern) with smoothed counts.

``TierPlacementScheduler``
    Converts a placement prediction into concrete placement requests against
    the underlying tiered store.  Requests are fire-and-forget: a rejected
    hint never blocks the caller.

``SpeculativePlacementEngine``
    Combines the Markov chain with the scheduler.  Exposes an
    ``on_token_routed(layer_id, expert_ids)`` hook the production session
    calls after each token's routing decision; the engine updates the chain
    and fires placement hints for the predicted next pattern.

State persistence
-----------------
The Markov chain is saved per checkpoint alongside the Phase 1C affinity map.
On a cold start the chain is empty; it warms up within the first few hundred
tokens and asymptotes quickly for repetitive prompts.

All public methods are thread-safe.  No threads are started.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from ..engine_checks import (
    atomic_write_json,
    canonical_json_bytes,
    strict_json_loads,
    sync_directory,
    unique_pairs_hook,
)

logger = logging.getLogger(__name__)

PHASE1D_MARKOV_STATE_FORMAT = "openagent.phase1d-routing-markov.v1"
PHASE1D_MARKOV_MAX_PATTERNS = 4096  # cap memory use
PHASE1D_MARKOV_MAX_SUCCESSORS = 64
PHASE1D_MARKOV_TOP_K = 8  # top-K successors to prefetch
PHASE1D_MARKOV_SMOOTH_ALPHA = 0.5  # Laplace smoothing pseudo-count
PHASE1D_PLACEMENT_MIN_CONF = 0.10  # minimum P(successor) to fire hint


# ---------------------------------------------------------------------------
# RoutingMarkovChain
# ---------------------------------------------------------------------------


@dataclass
class PatternTransition:
    """Counts of observed transitions from one routing pattern to another."""

    total: int = 0
    successors: Dict[str, int] = field(default_factory=dict)  # pattern_key → count


def _pattern_key(expert_ids: Sequence[str]) -> str:
    """Canonical string key for a routing pattern (sorted, comma-joined)."""
    if (
        not isinstance(expert_ids, (list, tuple))
        or not 1 <= len(expert_ids) <= 128
        or any(
            type(value) is not str
            or not value
            or len(value) > 128
            or "," in value
            or ":" in value
            for value in expert_ids
        )
    ):
        raise ValueError("bounded unambiguous expert IDs required")
    key = ",".join(sorted(expert_ids))
    if len(key) > 4096:
        raise ValueError("routing pattern exceeds admission")
    return key


class RoutingMarkovChain:
    """First-order Markov chain over per-layer routing patterns.

    State: (layer_id, pattern_key) — the set of experts that fired in the
    most recent token for a given layer.

    Transition: from state S to state S' when the same layer fires a
    different expert set in the next token.

    The chain is trained online and never requires a training corpus.
    """

    def __init__(self) -> None:
        # {(layer_id, pattern_key): PatternTransition}
        self._transitions: Dict[Tuple[int, str], PatternTransition] = {}
        # last observed pattern per layer
        self._last_pattern: Dict[int, str] = {}
        self._lock = threading.RLock()
        self._total_updates = 0

    def record(self, layer_id: int, expert_ids: Sequence[str]) -> None:
        """Observe one routing event and update the chain."""
        if type(layer_id) is not int or not 0 <= layer_id < 65536:
            raise ValueError("bounded layer identifier required")
        key = _pattern_key(expert_ids)
        with self._lock:
            if layer_id in self._last_pattern:
                prev = self._last_pattern[layer_id]
                state = (layer_id, prev)
                if state not in self._transitions:
                    # Evict oldest state if at capacity
                    if len(self._transitions) >= PHASE1D_MARKOV_MAX_PATTERNS:
                        oldest = next(iter(self._transitions))
                        del self._transitions[oldest]
                    self._transitions[state] = PatternTransition()
                t = self._transitions[state]
                t.total += 1
                if (
                    key not in t.successors
                    and len(t.successors) >= PHASE1D_MARKOV_MAX_SUCCESSORS
                ):
                    oldest = next(iter(t.successors))
                    t.total -= t.successors.pop(oldest)
                t.successors[key] = t.successors.get(key, 0) + 1
            self._last_pattern[layer_id] = key
            self._total_updates += 1

    def predict(
        self,
        layer_id: int,
        expert_ids: Sequence[str],
        top_k: int = PHASE1D_MARKOV_TOP_K,
    ) -> List[Tuple[str, float]]:
        """Return (pattern_key, probability) pairs for the most likely next patterns.

        Args:
            layer_id: Which layer to predict for.
            expert_ids: Current firing pattern (used as the Markov state).
            top_k: Maximum number of successors to return.

        Returns:
            Sorted list of (pattern_key, prob) descending by probability.
            Empty list if no data available yet.
        """
        key = _pattern_key(expert_ids)
        if (
            type(layer_id) is not int
            or not 0 <= layer_id < 65536
            or type(top_k) is not int
            or not 1 <= top_k <= PHASE1D_MARKOV_MAX_SUCCESSORS
        ):
            raise ValueError("bounded layer and prediction count required")
        state = (layer_id, key)
        with self._lock:
            t = self._transitions.get(state)
            if t is None or t.total == 0:
                return []
            total, successors = t.total, tuple(t.successors.items())
        alpha = PHASE1D_MARKOV_SMOOTH_ALPHA
        vocab = len(successors)
        denom = total + alpha * vocab
        predictions = []
        for succ_key, count in successors:
            prob = (count + alpha) / denom
            if prob >= PHASE1D_PLACEMENT_MIN_CONF:
                predictions.append((succ_key, prob))
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_k]

    def expert_ids_from_key(self, pattern_key: str) -> List[str]:
        """Decode a pattern key back to a list of expert IDs."""
        if not pattern_key:
            return []
        return pattern_key.split(",")

    # -- persistence ----------------------------------------------------------

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "format": PHASE1D_MARKOV_STATE_FORMAT,
                "transitions": {
                    f"{lid}:{pk}": {
                        "total": t.total,
                        "successors": dict(t.successors),
                    }
                    for (lid, pk), t in self._transitions.items()
                },
                "total_updates": self._total_updates,
            }

    @classmethod
    def from_dict(cls, data: dict) -> "RoutingMarkovChain":
        obj = cls()
        if type(data) is not dict:
            raise ValueError("routing Markov state must be an object")
        if data.get("format") != PHASE1D_MARKOV_STATE_FORMAT:
            logger.warning(
                "phase1d markov: unknown format %s, starting fresh", data.get("format")
            )
            return obj
        transitions = data.get("transitions")
        updates = data.get("total_updates")
        if (
            set(data) != {"format", "transitions", "total_updates"}
            or type(transitions) is not dict
            or len(transitions) > PHASE1D_MARKOV_MAX_PATTERNS
            or type(updates) is not int
            or updates < 0
        ):
            raise ValueError("invalid bounded routing Markov state")
        for compound_key, td in transitions.items():
            if (
                type(compound_key) is not str
                or len(compound_key) > 4096
                or ":" not in compound_key
                or type(td) is not dict
                or set(td) != {"total", "successors"}
                or type(td["successors"]) is not dict
                or not 1 <= len(td["successors"]) <= PHASE1D_MARKOV_MAX_SUCCESSORS
            ):
                raise ValueError("invalid routing transition")
            lid_str, pk = compound_key.split(":", 1)
            lid = int(lid_str)
            if not 0 <= lid < 65536 or _pattern_key(pk.split(",")) != pk:
                raise ValueError("invalid routing transition key")
            successors = td["successors"]
            for key, count in successors.items():
                if (
                    type(key) is not str
                    or len(key) > 4096
                    or _pattern_key(key.split(",")) != key
                    or type(count) is not int
                    or count <= 0
                ):
                    raise ValueError("invalid routing successor")
            if type(td["total"]) is not int or td["total"] != sum(successors.values()):
                raise ValueError("routing transition total differs from successors")
            state = (lid, pk)
            obj._transitions[state] = PatternTransition(
                total=td["total"],
                successors=dict(successors),
            )
        obj._total_updates = updates
        return obj

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        state = self.to_dict()
        if len(canonical_json_bytes(state)) > 64 * 1024 * 1024:
            raise MemoryError("routing Markov state exceeds admission")
        atomic_write_json(path, state, after_replace=sync_directory)
        logger.debug("phase1d markov chain saved → %s", path)

    @classmethod
    def load(cls, path: Path) -> "RoutingMarkovChain":
        try:
            with open(path, "rb") as f:
                raw = f.read(64 * 1024 * 1024 + 1)
            if len(raw) > 64 * 1024 * 1024:
                raise MemoryError("routing Markov state exceeds admission")
            return cls.from_dict(
                strict_json_loads(raw, unique_pairs_hook("duplicate routing field"))
            )
        except FileNotFoundError:
            return cls()
        except Exception as exc:
            logger.warning("phase1d markov load failed (%s), starting fresh", exc)
            return cls()

    def stats(self) -> dict:
        with self._lock:
            return {
                "markov_states": len(self._transitions),
                "markov_total_updates": self._total_updates,
                "markov_layers_tracked": len(self._last_pattern),
            }


# ---------------------------------------------------------------------------
# TierPlacementScheduler
# ---------------------------------------------------------------------------


class TierPlacementScheduler:
    """Translate placement predictions into store hints.

    The scheduler calls ``store.promote_expert(expert_id, target_tier)`` when
    available.  The target tier is determined by the store's current tier for
    that expert (available via ``store.tier_of(expert_id)``).  If neither
    method is available on the store, hints are silently dropped.

    Tier order (coldest → hottest): disk (0) → ram (1) → vram (2).
    Pre-placement advances by one tier at a time.
    """

    TIER_DISK = 0
    TIER_RAM = 1
    TIER_VRAM = 2

    def __init__(self) -> None:
        self._hints_submitted = 0
        self._hints_dropped = 0
        self._lock = threading.Lock()

    def schedule(
        self,
        store: Any,
        expert_ids: Sequence[str],
        target_tier: int = TIER_RAM,
        *,
        layer_id: int,
    ) -> None:
        """Submit promotion hints for a list of expert IDs.

        Args:
            store: The expert store (duck-typed — ``promote_expert`` optional).
            expert_ids: Experts to pre-place.
            target_tier: Desired tier (default RAM).
        """
        if type(target_tier) is not int or target_tier not in (
            self.TIER_RAM,
            self.TIER_VRAM,
        ):
            raise ValueError("explicit warm placement tier required")
        if type(layer_id) is not int or layer_id < 0:
            raise ValueError("valid prefetch layer required")
        prefetch_fn = getattr(store, "submit_prefetch", None)
        if target_tier == self.TIER_RAM and callable(prefetch_fn):
            try:
                prefetch_fn(layer_id, list(expert_ids))
            except Exception as exc:
                logger.debug("phase1d placement: submit_prefetch error: %s", exc)
                with self._lock:
                    self._hints_dropped += len(expert_ids)
            else:
                with self._lock:
                    self._hints_submitted += len(expert_ids)
            return
        promote_fn = getattr(store, "promote_expert", None)
        if promote_fn is None:
            with self._lock:
                self._hints_dropped += len(expert_ids)
            return

        for eid in expert_ids:
            try:
                promote_fn(eid, "ram" if target_tier == self.TIER_RAM else "vram")
                with self._lock:
                    self._hints_submitted += 1
            except Exception as exc:
                logger.debug("phase1d: promote_expert(%s) error: %s", eid, exc)
                with self._lock:
                    self._hints_dropped += 1

    def stats(self) -> dict:
        with self._lock:
            return {
                "placement_hints_submitted": self._hints_submitted,
                "placement_hints_dropped": self._hints_dropped,
            }


# ---------------------------------------------------------------------------
# SpeculativePlacementEngine
# ---------------------------------------------------------------------------


class SpeculativePlacementEngine:
    """Combine Markov routing prediction with tier placement scheduling.

    Call ``on_token_routed(layer_id, expert_ids)`` after each layer's routing
    decision.  The engine updates the Markov chain and immediately fires
    placement hints for the predicted next routing pattern.

    If no store is bound, hints are accumulated but not submitted.
    """

    def __init__(
        self,
        chain: RoutingMarkovChain,
        store: Any = None,
        top_k: int = PHASE1D_MARKOV_TOP_K,
        target_tier: int = TierPlacementScheduler.TIER_RAM,
    ) -> None:
        if not isinstance(chain, RoutingMarkovChain):
            raise TypeError("routing Markov chain required")
        if type(top_k) is not int or not 1 <= top_k <= PHASE1D_MARKOV_MAX_SUCCESSORS:
            raise ValueError("bounded speculative placement width required")
        if type(target_tier) is not int or target_tier not in (1, 2):
            raise ValueError("RAM or VRAM placement tier required")
        self.chain = chain
        self.store = store
        self.top_k = top_k
        self.target_tier = target_tier
        self._scheduler = TierPlacementScheduler()
        self._lock = threading.Lock()

    def bind_store(self, store: Any) -> None:
        """Attach or replace the expert store."""
        with self._lock:
            self.store = store

    def on_token_routed(self, layer_id: int, expert_ids: Sequence[str]) -> None:
        """Handle one routing event.

        1. Record the current pattern in the Markov chain.
        2. Predict the likely next pattern.
        3. Expand each prediction to its expert IDs and fire placement hints.
        """
        self.chain.record(layer_id, expert_ids)
        predictions = self.chain.predict(layer_id, expert_ids, top_k=self.top_k)
        if not predictions:
            return
        with self._lock:
            store = self.store
        if store is None:
            return
        # Collect all predicted expert IDs (deduplicated)
        predicted_expert_ids: list = []
        seen: set = set()
        for pattern_key, prob in predictions:
            for eid in self.chain.expert_ids_from_key(pattern_key):
                if eid not in seen:
                    predicted_expert_ids.append(eid)
                    seen.add(eid)
        self._scheduler.schedule(
            store, predicted_expert_ids, self.target_tier, layer_id=layer_id
        )

    def metrics(self) -> dict:
        return {
            **self.chain.stats(),
            **self._scheduler.stats(),
        }


# ---------------------------------------------------------------------------
# Path helper
# ---------------------------------------------------------------------------


def markov_chain_path(state_directory: Path, model_id: str) -> Path:
    """Return the path for the Markov chain file in a Phase 1B state directory."""
    import hashlib

    key = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:24]
    return state_directory / f"phase1d-markov-{key}.json"


__all__ = [
    "RoutingMarkovChain",
    "TierPlacementScheduler",
    "SpeculativePlacementEngine",
    "markov_chain_path",
    "PHASE1D_MARKOV_STATE_FORMAT",
]
