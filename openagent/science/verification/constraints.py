"""Verification adapters for engineering constraint records."""

from __future__ import annotations

from typing import Iterable, Mapping

from ..models import ScientificFinding


def check_constraints(constraints: Iterable[Mapping[str, object]]) -> ScientificFinding:
    records = [dict(item) for item in constraints]
    # Only the boolean True is a pass: bool("false") is True, so a record whose "passed" is text,
    # a number or missing must be reported as failed rather than read as satisfied.
    failed = [item for item in records if item.get("passed") is not True]
    if not records:
        # An empty list verified nothing; reporting a pass would let a missing check read as a satisfied one.
        return ScientificFinding(
            check="design_constraints",
            passed=False,
            message="Nothing was verified: no design constraints were supplied.",
            severity="warning",
            evidence={"checked": 0, "failed": [], "vacuous": True},
        )
    return ScientificFinding(
        check="design_constraints",
        passed=not failed,
        message="All design constraints pass."
        if not failed
        else "One or more design constraints fail.",
        severity="error" if failed else "info",
        evidence={"checked": len(records), "failed": failed},
    )
