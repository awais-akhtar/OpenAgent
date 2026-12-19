"""Composable scientific verification for agent and tool results."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from ..models import ScientificFinding, ScientificVerification
from .constraints import check_constraints
from .equations import check_residuals, check_symbolic_equations
from .numeric import check_finite
from .units import check_units
from .claims import check_claim_evidence


class ScientificVerifier:
    def verify(
        self,
        result: Mapping[str, Any],
        *,
        values: Iterable[float] | None = None,
        residuals: Iterable[float] | None = None,
        units: Mapping[str, Any] | None = None,
        constraints: Iterable[Mapping[str, object]] | None = None,
        equations: Iterable[Mapping[str, Any] | str] | None = None,
        claims: Iterable[Mapping[str, Any]] | None = None,
        evidence: Mapping[str, Any] | Iterable[str] | None = None,
    ) -> ScientificVerification:
        findings: list[ScientificFinding] = []
        if values is None:
            values = _numeric_values(result)
        findings.append(check_finite(values))
        if residuals is not None:
            findings.append(check_residuals(residuals))
        if equations is not None:
            findings.append(check_symbolic_equations(equations))
        if units is not None:
            findings.append(check_units(units))
        if constraints is not None:
            findings.append(check_constraints(constraints))
        result_claims = (
            result.get("claims")
            if isinstance(result.get("claims"), (list, tuple))
            else None
        )
        result_evidence = (
            result.get("evidence")
            if isinstance(result.get("evidence"), Mapping)
            else None
        )
        if claims is not None or result_claims is not None:
            findings.append(
                check_claim_evidence(
                    claims if claims is not None else result_claims or (),
                    evidence if evidence is not None else result_evidence or {},
                )
            )
        passed = all(item.passed for item in findings)
        score = sum(1.0 for item in findings if item.passed) / max(1, len(findings))
        return ScientificVerification(
            passed=passed, findings=tuple(findings), score=score
        )


def _numeric_values(value: Any) -> list[float]:
    values: list[float] = []
    if isinstance(value, Mapping):
        for child in value.values():
            values.extend(_numeric_values(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            values.extend(_numeric_values(child))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            values.append(float(value))
        except OverflowError:
            # Keep an overflowing integer in the finite-value check instead
            # of aborting verification before it can report a failed finding.
            values.append(float("inf"))
    return values
