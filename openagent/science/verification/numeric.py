"""Finite-value and numerical-stability checks."""

from __future__ import annotations

import math
from typing import Iterable

from ..models import ScientificFinding


def check_finite(
    values: Iterable[float], *, name: str = "numeric_values"
) -> ScientificFinding:
    count = 0
    invalid_count = 0
    for value in values:
        count += 1
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            invalid_count += 1
            continue
        if not math.isfinite(number):
            invalid_count += 1
    return ScientificFinding(
        check="finite_values",
        passed=invalid_count == 0,
        message="All values are finite."
        if invalid_count == 0
        else "The result contains invalid or non-finite values.",
        severity="error" if invalid_count else "info",
        # A result with no numbers is not an error, but the finding says that nothing was inspected.
        evidence={
            "name": name,
            "count": count,
            "invalid_count": invalid_count,
            "vacuous": count == 0,
        },
    )
