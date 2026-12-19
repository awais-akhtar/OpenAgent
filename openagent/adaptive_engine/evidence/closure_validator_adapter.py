"""Compatibility imports for the canonical Phase 1 evidence implementation.

The P13/P14 data and lifecycle types are implemented in ``audit_closure``.
This module preserves the older import path and its fail-closed validator
adapter without carrying another copy of those implementations.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

from .audit_closure import (
    ArtifactHash,
    CacheFootprint,
    ExecutionTiming,
    OperationPlacement,
    P13Evidence,
    P13EvidenceCaptureManager,
    P14ServingLifecycle,
    P14ServingLifecycleManager,
    ServingLifecycleEvent,
    ServingLifecyclePhase,
    convert_all_cpu_native_cases_with_evidence,
)


class Phase1ClosureValidator:
    """Compatibility adapter that delegates closure decisions to the receipt gate."""

    PHASE1_FAMILIES = {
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
    CPU_NATIVE_ROUTE_COUNT = 384

    def __init__(
        self,
        evidence_manager: Optional[P13EvidenceCaptureManager] = None,
        lifecycle_manager: Optional[P14ServingLifecycleManager] = None,
    ) -> None:
        # Retained for callers that used the historical constructor. These
        # in-memory objects are deliberately not accepted as closure evidence.
        self.evidence_manager = evidence_manager or P13EvidenceCaptureManager()
        self.lifecycle_manager = lifecycle_manager or P14ServingLifecycleManager()

    @staticmethod
    def _reject_legacy_check(name: str) -> None:
        raise RuntimeError(
            f"legacy {name} checks are not authoritative; use validate_all()"
        )

    def validate_p02_cpu_native_routes(self) -> Tuple[bool, Dict[str, int]]:
        self._reject_legacy_check("P02")

    def validate_p04_media_lifecycle(self) -> bool:
        self._reject_legacy_check("P04")

    def validate_p05_speculative_rng(self) -> bool:
        self._reject_legacy_check("P05")

    def validate_p06_distributed_consensus(self) -> bool:
        self._reject_legacy_check("P06")

    def validate_p07_format_validation(self) -> bool:
        self._reject_legacy_check("P07")

    def validate_p13_evidence_complete(self) -> Tuple[bool, Dict[str, int]]:
        self._reject_legacy_check("P13")

    def validate_p14_serving_lifecycle(self) -> Tuple[bool, Dict[str, int]]:
        self._reject_legacy_check("P14")

    def validate_all_families_ready(self) -> Dict[str, bool]:
        return self.validate_all()["families_ready"]

    def validate_all(self) -> Dict[str, Any]:
        """Return readiness only from the canonical, receipt-backed validator."""
        from .integrated_closure import Phase1ValidatorComplete

        canonical = Phase1ValidatorComplete().validate_all()
        assertions = canonical.get("assertions", {})
        families_ready = {
            family: bool(
                canonical.get("phase1_closed")
                and assertions.get(f"A0X_{family}_route_complete", {}).get("passed")
            )
            for family in self.PHASE1_FAMILIES
        }
        canonical["families_ready"] = families_ready
        canonical["timestamp"] = time.time()
        canonical["checks"] = assertions
        canonical["blockers"] = [
            name for name, result in assertions.items() if not result.get("passed")
        ]
        return canonical

    def report(self) -> str:
        """Render the canonical checks and any remaining blockers."""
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
            passed = (
                check_result.get("passed", False)
                if isinstance(check_result, dict)
                else bool(check_result)
            )
            lines.append(f"  {'✓' if passed else '✗'} {check_name}")

        lines.extend(["", "Family Readiness:"])
        for family, ready in results["families_ready"].items():
            lines.append(f"  {'✓' if ready else '✗'} {family}")

        if results["blockers"]:
            lines.extend(["", "Blockers:"])
            lines.extend(f"  - {blocker}" for blocker in results["blockers"])
        lines.append("=" * 70)
        return "\n".join(lines)


__all__ = [
    "ArtifactHash",
    "CacheFootprint",
    "ExecutionTiming",
    "OperationPlacement",
    "P13Evidence",
    "P13EvidenceCaptureManager",
    "P14ServingLifecycle",
    "P14ServingLifecycleManager",
    "Phase1ClosureValidator",
    "ServingLifecycleEvent",
    "ServingLifecyclePhase",
    "convert_all_cpu_native_cases_with_evidence",
]


def main() -> int:
    """Run the safe, canonical Phase 1 verifier from the historical CLI path."""
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from phase1_verify import main as verify_main

    return verify_main()


if __name__ == "__main__":
    raise SystemExit(main())
