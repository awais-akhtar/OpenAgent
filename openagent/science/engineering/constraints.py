"""Reusable engineering constraint checks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping


@dataclass(frozen=True)
class ConstraintResult:
    name: str
    passed: bool
    value: float
    limit: float
    margin: float
    units: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "passed": self.passed,
            "value": self.value,
            "limit": self.limit,
            "margin": self.margin,
            "units": self.units,
        }


class EngineeringConstraint:
    name = "constraint"

    def evaluate(
        self, design: Mapping[str, float], metrics: Mapping[str, float]
    ) -> ConstraintResult:
        raise NotImplementedError


@dataclass(frozen=True)
class StressLimit(EngineeringConstraint):
    limit: float
    name: str = "stress"
    units: str = "Pa"

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.limit)) or self.limit <= 0:
            raise ValueError("stress limit must be finite and positive")

    def evaluate(
        self, design: Mapping[str, float], metrics: Mapping[str, float]
    ) -> ConstraintResult:
        value = float(metrics.get("stress", float("inf")))
        passed = math.isfinite(value) and value <= self.limit
        margin = self.limit - value if math.isfinite(value) else float("-inf")
        return ConstraintResult(
            self.name, passed, value, self.limit, margin, self.units
        )


@dataclass(frozen=True)
class DeflectionLimit(EngineeringConstraint):
    limit: float
    name: str = "deflection"
    units: str = "m"

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.limit)) or self.limit <= 0:
            raise ValueError("deflection limit must be finite and positive")

    def evaluate(
        self, design: Mapping[str, float], metrics: Mapping[str, float]
    ) -> ConstraintResult:
        value = float(metrics.get("deflection", float("inf")))
        passed = math.isfinite(value) and value <= self.limit
        margin = self.limit - value if math.isfinite(value) else float("-inf")
        return ConstraintResult(
            self.name, passed, value, self.limit, margin, self.units
        )
