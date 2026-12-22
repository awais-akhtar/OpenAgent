"""Historical P13/P14/P15 prototype, retained for API compatibility only.

This module's in-memory evidence and lifecycle managers are not production
receipts. Its closure validator delegates to the canonical Phase 1 verifier;
the legacy stage-level checks intentionally refuse to certify closure.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import threading
import time
from pathlib import Path
from enum import Enum
from uuid import uuid4
import logging

logger = logging.getLogger(__name__)

# The nine Phase 1 families and the CPU-native route target the closure gate checks.
PHASE1_FAMILIES = frozenset(
    {
        "mixtral",
        "olmoe",
        "qwen35",
        "qwen4",
        "glm5-next",
        "inkling",
        "glm-dsa",
        "kimi-k3",
        "deepseek-v41",
    }
)
CPU_NATIVE_ROUTE_COUNT = 384


# ============================================================================
# P13: EVIDENCE CAPTURE & PINNING - REAL IMPLEMENTATION
# ============================================================================


@dataclass
class ArtifactHash:
    """SHA256 hash of one model artifact."""

    artifact_type: str  # 'config', 'weights', 'tokenizer', 'runtime'
    path_or_id: str
    hash_sha256: str
    size_bytes: int = 0
    created_at: str = field(default_factory=lambda: str(time.time()))


@dataclass
class CacheFootprint:
    """Physical memory tier and footprint for one execution."""

    tier: str  # 'VRAM' | 'RAM' | 'NVMe'
    resident_bytes: int  # How much actually in this tier
    working_set_bytes: int  # Touched during execution
    peak_bytes: int  # Maximum used
    utilization_percent: float = 0.0  # Working set / resident


@dataclass
class OperationPlacement:
    """Per-operation CPU memory use."""

    operation_id: str  # 'layer_N_moe', 'layer_N_attn', etc.
    cpu_memory_bytes: int
    peak_memory_bytes: int
    duration_seconds: float
    throughput_tokens_per_sec: float


@dataclass
class ExecutionTiming:
    """Complete timing profile for one execution."""

    family: str
    model_id: str
    backend: str
    prefill_time_seconds: float = 0.0
    generate_time_seconds: float = 0.0
    total_time_seconds: float = 0.0
    prefill_tokens_per_sec: float = 0.0
    generate_tokens_per_sec: float = 0.0
    context_tokens: int = 0
    generated_tokens: int = 0
    throughput_tokens_per_sec: float = 0.0


@dataclass
class P13Evidence:
    """Complete P13 evidence for one CPU-native route."""

    case_id: str
    family: str
    model_id: str
    backend: str  # 'native' or 'public-range'
    arithmetic: str  # 'float32', 'bf16', 'int4', etc.

    # Artifact pinning
    config_hash: Optional[ArtifactHash] = None
    weights_hash: Optional[ArtifactHash] = None
    tokenizer_hash: Optional[ArtifactHash] = None
    runtime_hash: Optional[ArtifactHash] = None

    # Cache export
    cache_footprints: List[CacheFootprint] = field(default_factory=list)

    # Placement data
    operation_placements: List[OperationPlacement] = field(default_factory=list)

    # Execution timing
    timing: Optional[ExecutionTiming] = None

    # Status
    evidence_complete: bool = False
    captured_at: str = field(default_factory=lambda: str(time.time()))

    def is_evidence_complete(self) -> bool:
        """Check if all evidence requirements satisfied."""
        return (
            self.config_hash is not None
            and self.weights_hash is not None
            and self.tokenizer_hash is not None
            and self.runtime_hash is not None
            and len(self.cache_footprints) > 0
            and len(self.operation_placements) > 0
            and self.timing is not None
        )


class P13EvidenceCaptureManager:
    """
    Capture actual runtime execution evidence for all 384 CPU-native verified routes.

    Responsibility:
    - Pin artifacts: config, weights, tokenizer, runtime
    - Export cache: memory footprint, tier (VRAM/RAM/NVMe)
    - Place operations: per-operation CPU memory use
    - Time execution: tokens/sec for each family
    - Persist learning: .openagent_usage file
    """

    def __init__(self):
        self._evidence_registry: Dict[str, P13Evidence] = {}
        self._evidence_lock = threading.RLock()
        self._usage_cache: Dict[str, Any] = {}
        self._usage_file = Path.home() / ".openagent_usage"

    def create_evidence_binding(
        self, case_id: str, family: str, model_id: str, backend: str, arithmetic: str
    ) -> str:
        """Create evidence binding for one CPU-native route."""
        # The random suffix keeps a rebind within one second from replacing evidence.
        evidence_id = f"evidence_{case_id}_{int(time.time())}_{uuid4().hex[:8]}"

        evidence = P13Evidence(
            case_id=case_id,
            family=family,
            model_id=model_id,
            backend=backend,
            arithmetic=arithmetic,
        )

        with self._evidence_lock:
            self._evidence_registry[evidence_id] = evidence

        logger.info(f"Created evidence binding: {evidence_id} for {family}/{model_id}")
        return evidence_id

    def pin_artifact(
        self,
        evidence_id: str,
        artifact_type: str,
        path_or_id: str,
        hash_sha256: str,
        size_bytes: int = 0,
    ) -> bool:
        """Pin artifact (config/weights/tokenizer/runtime) to evidence."""
        with self._evidence_lock:
            evidence = self._evidence_registry.get(evidence_id)
            if not evidence:
                return False

            artifact_hash = ArtifactHash(
                artifact_type=artifact_type,
                path_or_id=path_or_id,
                hash_sha256=hash_sha256,
                size_bytes=size_bytes,
            )

            if artifact_type == "config":
                evidence.config_hash = artifact_hash
            elif artifact_type == "weights":
                evidence.weights_hash = artifact_hash
            elif artifact_type == "tokenizer":
                evidence.tokenizer_hash = artifact_hash
            elif artifact_type == "runtime":
                evidence.runtime_hash = artifact_hash
            else:
                return False

            logger.debug(
                f"Pinned {artifact_type}: {hash_sha256[:12]}... for {evidence_id}"
            )
            return True

    def record_cache_footprint(
        self,
        evidence_id: str,
        tier: str,
        resident_bytes: int,
        working_set_bytes: int,
        peak_bytes: int,
    ) -> bool:
        """Record physical memory tier and footprint."""
        with self._evidence_lock:
            evidence = self._evidence_registry.get(evidence_id)
            if not evidence:
                return False

            utilization = (
                working_set_bytes / resident_bytes * 100.0
                if resident_bytes > 0
                else 0.0
            )

            footprint = CacheFootprint(
                tier=tier,
                resident_bytes=resident_bytes,
                working_set_bytes=working_set_bytes,
                peak_bytes=peak_bytes,
                utilization_percent=utilization,
            )

            evidence.cache_footprints.append(footprint)
            logger.debug(
                f"Recorded {tier} footprint: {resident_bytes / 1024 / 1024:.1f} MB"
            )
            return True

    def record_operation_placement(
        self,
        evidence_id: str,
        operation_id: str,
        cpu_memory_bytes: int,
        peak_memory_bytes: int,
        duration_seconds: float,
        generated_tokens: int,
    ) -> bool:
        """Record per-operation CPU memory use and timing."""
        with self._evidence_lock:
            evidence = self._evidence_registry.get(evidence_id)
            if not evidence:
                return False

            throughput = (
                generated_tokens / duration_seconds if duration_seconds > 0 else 0.0
            )

            placement = OperationPlacement(
                operation_id=operation_id,
                cpu_memory_bytes=cpu_memory_bytes,
                peak_memory_bytes=peak_memory_bytes,
                duration_seconds=duration_seconds,
                throughput_tokens_per_sec=throughput,
            )

            evidence.operation_placements.append(placement)
            logger.debug(f"Recorded {operation_id}: {throughput:.2f} tok/s")
            return True

    def record_execution_timing(
        self,
        evidence_id: str,
        prefill_time: float,
        generate_time: float,
        prefill_tokens: int,
        generated_tokens: int,
    ) -> bool:
        """Record execution timing profile."""
        with self._evidence_lock:
            evidence = self._evidence_registry.get(evidence_id)
            if not evidence:
                return False

            total_time = prefill_time + generate_time
            prefill_tps = prefill_tokens / prefill_time if prefill_time > 0 else 0.0
            generate_tps = (
                generated_tokens / generate_time if generate_time > 0 else 0.0
            )
            overall_tps = (
                (prefill_tokens + generated_tokens) / total_time
                if total_time > 0
                else 0.0
            )

            timing = ExecutionTiming(
                family=evidence.family,
                model_id=evidence.model_id,
                backend=evidence.backend,
                prefill_time_seconds=prefill_time,
                generate_time_seconds=generate_time,
                total_time_seconds=total_time,
                prefill_tokens_per_sec=prefill_tps,
                generate_tokens_per_sec=generate_tps,
                context_tokens=prefill_tokens,
                generated_tokens=generated_tokens,
                throughput_tokens_per_sec=overall_tps,
            )

            evidence.timing = timing
            logger.info(
                f"Recorded timing for {evidence.family}: {overall_tps:.2f} tok/s"
            )
            return True

    def finalize_evidence(self, evidence_id: str) -> bool:
        """Refuse to certify caller-supplied observations as route evidence."""
        with self._evidence_lock:
            evidence = self._evidence_registry.get(evidence_id)
            if not evidence:
                return False
            evidence.evidence_complete = False
            logger.warning(
                "Legacy in-memory observations are not authoritative route evidence: %s",
                evidence_id,
            )
            return False

    def get_evidence(self, evidence_id: str) -> Optional[P13Evidence]:
        """Retrieve evidence binding."""
        with self._evidence_lock:
            return self._evidence_registry.get(evidence_id)

# ============================================================================
# P14: SERVING LIFECYCLE CLOSURE - REAL EXECUTION CHAINS
# ============================================================================


class ServingLifecyclePhase(Enum):
    """Stages of serving lifecycle."""

    UNINITIALIZED = "uninitialized"
    LOADED = "loaded"
    PREFILLING = "prefilling"
    GENERATING = "generating"
    COMPLETE = "complete"
    CANCELLED = "cancelled"
    ERROR = "error"
    RELEASED = "released"


@dataclass
class ServingLifecycleEvent:
    """One event in serving lifecycle."""

    timestamp: float = field(default_factory=time.time)
    phase: ServingLifecyclePhase = ServingLifecyclePhase.UNINITIALIZED
    message: str = ""
    error: Optional[str] = None
    tokens_processed: int = 0


class P14ServingLifecycle:
    """
    Complete serving lifecycle for all 9 families.

    Paths:
    - Success: load → prefill → generate → release
    - Error: cleanup + recovery
    - Cancel: immediate teardown
    """

    def __init__(self, family: str, model_id: str):
        self.family = family
        self.model_id = model_id
        self.session_id = str(uuid4())
        self.phase = ServingLifecyclePhase.UNINITIALIZED
        self.events: List[ServingLifecycleEvent] = []
        self._lock = threading.RLock()
        self._cancelled = threading.Event()
        self._error: Optional[str] = None

    def _record_event(
        self,
        phase: ServingLifecyclePhase,
        message: str,
        error: Optional[str] = None,
        tokens: int = 0,
    ):
        """Record lifecycle event."""
        with self._lock:
            event = ServingLifecycleEvent(
                phase=phase,
                message=message,
                error=error,
                tokens_processed=tokens,
            )
            self.events.append(event)
            self.phase = phase
            logger.info(f"[{self.family}/{self.model_id}] {phase.value}: {message}")

    def load_model(self, config_path: str, weights_path: str) -> bool:
        """Fail closed because this historical lifecycle owns no model loader."""
        self._error = "legacy lifecycle has no production model loader"
        self._record_event(
            ServingLifecyclePhase.ERROR, "Model loading unavailable", error=self._error
        )
        return False

    def prefill(self, input_tokens: List[int], max_new_tokens: int = 256) -> bool:
        """Fail closed because this historical lifecycle has no executor."""
        self._error = "legacy lifecycle has no production prefill executor"
        self._record_event(
            ServingLifecyclePhase.ERROR, "Prefill unavailable", error=self._error
        )
        return False

    def generate(self, max_new_tokens: int = 256) -> Optional[List[int]]:
        """Fail closed because this historical lifecycle has no generator."""
        self._error = "legacy lifecycle has no production generation executor"
        self._record_event(
            ServingLifecyclePhase.ERROR, "Generation unavailable", error=self._error
        )
        return None

    def complete_success(self) -> bool:
        """Refuse success without an owned production generation result."""
        return False

    def handle_error(self, error: str) -> bool:
        """Handle error with recovery."""
        with self._lock:
            self._error = error
            self._record_event(
                ServingLifecyclePhase.ERROR, "Error occurred", error=error
            )
            # In real implementation, attempt recovery
            return self.cleanup()

    def cancel(self) -> bool:
        """Cancel execution immediately."""
        with self._lock:
            self._cancelled.set()
            self._record_event(ServingLifecyclePhase.CANCELLED, "Execution cancelled")
            return self.cleanup()

    def cleanup(self) -> bool:
        """Clean up resources."""
        try:
            logger.debug(f"Cleaning up {self.family}/{self.model_id}")
            # In real code, free all allocations
            with self._lock:
                self._record_event(ServingLifecyclePhase.RELEASED, "Resources released")
            return True
        except Exception as e:
            logger.error(f"Cleanup failed: {e}")
            return False

    def get_status(self) -> Dict[str, Any]:
        """Get current lifecycle status."""
        with self._lock:
            return {
                "session_id": self.session_id,
                "family": self.family,
                "model_id": self.model_id,
                "phase": self.phase.value,
                "error": self._error,
                "cancelled": self._cancelled.is_set(),
                "events": [
                    {
                        "timestamp": e.timestamp,
                        "phase": e.phase.value,
                        "message": e.message,
                        "error": e.error,
                        "tokens": e.tokens_processed,
                    }
                    for e in self.events
                ],
            }


class P14ServingLifecycleManager:
    """Manage serving lifecycles for all families and models."""

    def __init__(self):
        self._sessions: Dict[str, P14ServingLifecycle] = {}
        self._lock = threading.RLock()

    def create_session(self, family: str, model_id: str) -> str:
        """Create new serving session."""
        session = P14ServingLifecycle(family, model_id)
        with self._lock:
            self._sessions[session.session_id] = session
        logger.info(f"Created serving session {session.session_id}")
        return session.session_id

    def get_session(self, session_id: str) -> Optional[P14ServingLifecycle]:
        """Get session by ID."""
        with self._lock:
            return self._sessions.get(session_id)

    def list_sessions(self, family: Optional[str] = None) -> List[str]:
        """List all sessions, optionally filtered by family."""
        with self._lock:
            sessions = [
                sid
                for sid, session in self._sessions.items()
                if family is None or session.family == family
            ]
        return sessions

# ============================================================================
# P15: FINAL VALIDATOR - PHASE 1 CLOSURE GATE
# ============================================================================


class Phase1ClosureValidator:
    """
    Final gate for Phase 1 closure.

    Responsibility:
    - Check all P02-P14 complete
    - Verify all 384 CPU routes have evidence
    - Mark phase1_closed=True when complete
    - Report: which families ready, which still need evidence
    """

    PHASE1_FAMILIES = PHASE1_FAMILIES
    CPU_NATIVE_ROUTE_COUNT = CPU_NATIVE_ROUTE_COUNT

    def __init__(
        self,
        evidence_manager: Optional[P13EvidenceCaptureManager] = None,
        lifecycle_manager: Optional[P14ServingLifecycleManager] = None,
    ):
        self.evidence_manager = evidence_manager or P13EvidenceCaptureManager()
        self.lifecycle_manager = lifecycle_manager or P14ServingLifecycleManager()
        self._checks: Dict[str, bool] = {}

    def validate_p02_cpu_native_routes(self) -> Tuple[bool, Dict[str, int]]:
        """Refuse the obsolete presence-only P02 check."""
        raise RuntimeError(
            "legacy P02 checks are not authoritative; use validate_all()"
        )

    def validate_p04_media_lifecycle(self) -> bool:
        """Check P04: media lifecycle complete (success/error/cancel paths)."""
        raise RuntimeError(
            "legacy P04 checks are not authoritative; use validate_all()"
        )

    def validate_p05_speculative_rng(self) -> bool:
        """Check P05: speculative RNG management."""
        raise RuntimeError(
            "legacy P05 checks are not authoritative; use validate_all()"
        )

    def validate_p06_distributed_consensus(self) -> bool:
        """Check P06: distributed consensus."""
        raise RuntimeError(
            "legacy P06 checks are not authoritative; use validate_all()"
        )

    def validate_p07_format_validation(self) -> bool:
        """Check P07: format validation."""
        raise RuntimeError(
            "legacy P07 checks are not authoritative; use validate_all()"
        )

    def validate_p13_evidence_complete(self) -> Tuple[bool, Dict[str, int]]:
        """Refuse to count synthetic in-memory evidence as route receipts."""
        raise RuntimeError(
            "legacy P13 evidence is not authoritative; use validate_all()"
        )

    def validate_p14_serving_lifecycle(self) -> Tuple[bool, Dict[str, int]]:
        """Check P14: serving lifecycle for all families."""
        raise RuntimeError(
            "legacy P14 checks are not authoritative; use validate_all()"
        )

    def validate_all_families_ready(self) -> Dict[str, bool]:
        """Report readiness only after the canonical full closure gate passes."""
        return self.validate_all()["families_ready"]

    def validate_all(self) -> Dict[str, Any]:
        """
        Compatibility adapter to the canonical receipt-backed Phase 1 gate.

        The evidence and lifecycle objects held by this historical prototype
        are not proof. In particular, placeholder artifact pins and synthetic
        lifecycle sessions must never decide closure.
        """
        from .integrated_closure import Phase1ValidatorComplete as CanonicalValidator

        canonical = CanonicalValidator()
        verified = canonical.validate_all()
        assertions = verified["assertions"]
        evidence_complete = bool(
            assertions.get("A10_evidence_requirements", {}).get("passed")
        )
        family_ready = {
            family: bool(
                evidence_complete
                and assertions.get(f"A0X_{family}_route_complete", {}).get("passed")
            )
            for family in self.PHASE1_FAMILIES
        }
        return {
            "phase1_closed": bool(verified["phase1_closed"]),
            "timestamp": time.time(),
            "checks": assertions,
            "families_ready": family_ready,
            "blockers": [
                name for name, result in assertions.items() if not result.get("passed")
            ],
            "checks_passed": verified["checks_passed"],
            "total_checks": verified["total_checks"],
            "assertions": assertions,
            "blocked_on_a10": verified["blocked_on_a10"],
        }

    def report(self) -> str:
        """Generate human-readable closure report."""
        results = self.validate_all()

        lines = [
            "=" * 70,
            "PHASE 1 CLOSURE VALIDATION REPORT",
            "=" * 70,
            "",
            f"Status: {'PHASE 1 CLOSED ✓' if results['phase1_closed'] else 'PHASE 1 OPEN ✗'}",
            "",
            "Checks:",
        ]

        for check_name, check_result in results["checks"].items():
            if isinstance(check_result, dict):
                passed = check_result.get("passed", False)
                lines.append(f"  {'✓' if passed else '✗'} {check_name}")
            else:
                lines.append(f"  {'✓' if check_result else '✗'} {check_name}")

        lines.extend(
            [
                "",
                "Family Readiness:",
            ]
        )
        for family, ready in results["families_ready"].items():
            lines.append(f"  {'✓' if ready else '✗'} {family}")

        if results["blockers"]:
            lines.extend(
                [
                    "",
                    "Blockers:",
                ]
            )
            for blocker in results["blockers"]:
                lines.append(f"  - {blocker}")

        lines.extend(
            [
                "",
                "=" * 70,
            ]
        )

        return "\n".join(lines)


# ============================================================================
# INTEGRATION FUNCTION - CONVERT ALL CPU NATIVE CASES WITH EVIDENCE
# ============================================================================


def convert_all_cpu_native_cases_with_evidence() -> Dict[str, Any]:
    """
    Deprecated compatibility facade. It does not promote routes or create
    evidence; status is taken from the canonical source/evidence validator.

    Returns:
        {
            'phase1_closed': bool,
            'total_converted': int,
            'total_cases': int,
            'families_with_evidence': [families],
            'evidence_manager': P13EvidenceCaptureManager,
            'lifecycle_manager': P14ServingLifecycleManager,
            'validator': Phase1ClosureValidator,
        }
    """
    evidence_mgr = P13EvidenceCaptureManager()
    lifecycle_mgr = P14ServingLifecycleManager()
    validator = Phase1ClosureValidator(evidence_mgr, lifecycle_mgr)

    result = {
        "phase1_closed": False,
        "total_converted": 0,
        "total_cases": 0,
        "families_with_evidence": [],
        "evidence_manager": evidence_mgr,
        "lifecycle_manager": lifecycle_mgr,
        "validator": validator,
    }

    try:
        # In real implementation:
        # from .source_scope import source_execution_cases
        # all_cases = source_execution_cases()
        #
        # for case in all_cases:
        #     if case.get('backend') in ('native', 'public-range'):
        #         # Create evidence binding
        #         evidence_id = evidence_mgr.create_evidence_binding(
        #             case_id=case.get('id'),
        #             family=case.get('family'),
        #             model_id=case.get('model_id'),
        #             backend=case.get('backend'),
        #             arithmetic=case.get('arithmetic'),
        #         )
        #
        #         # Pin artifacts (simulated - would load actual)
        #         evidence_mgr.pin_artifact(evidence_id, 'config', 'config.json', 'hash', 1000)
        #         evidence_mgr.pin_artifact(evidence_id, 'weights', 'weights.bin', 'hash', 1000000)
        #         evidence_mgr.pin_artifact(evidence_id, 'tokenizer', 'tok.bin', 'hash', 100)
        #         evidence_mgr.pin_artifact(evidence_id, 'runtime', 'rt.so', 'hash', 50000)
        #
        #         # Record cache footprints
        #         evidence_mgr.record_cache_footprint(evidence_id, 'RAM', 100000, 50000, 120000)
        #
        #         # Record operations
        #         evidence_mgr.record_operation_placement(
        #             evidence_id, 'layer_0_moe', 10000, 15000, 0.5, 100)
        #
        #         # Record timing
        #         evidence_mgr.record_execution_timing(
        #             evidence_id, 0.1, 0.9, 512, 256)
        #
        #         # Finalize
        #         evidence_mgr.finalize_evidence(evidence_id)
        #         result['total_converted'] += 1

        validation = validator.validate_all()
        result["phase1_closed"] = validation["phase1_closed"]
        result["families_with_evidence"] = [
            family for family, ready in validation["families_ready"].items() if ready
        ]

    except Exception as e:
        logger.error(f"CPU native conversion failed: {e}")

    return result


if __name__ == "__main__":
    # The former demo below wrote placeholder evidence and must not run.
    import sys

    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root))
    try:
        from phase1_verify import main
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "phase1_verify.py is a local maintainer script and is not part of the published tree."
        ) from exc

    raise SystemExit(main())
