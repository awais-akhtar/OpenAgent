"""Dimensional unit checks with an optional Pint backend."""

from __future__ import annotations

from typing import Any, Mapping

from ..models import ScientificFinding


# The dimension of each unit the fallback recognises, so an expected dimension is still enforced without Pint.
_DIMENSIONS = {
    "": "dimensionless",
    "m": "length",
    "mm": "length",
    "cm": "length",
    "m2": "area",
    "m3": "volume",
    "s": "time",
    "min": "time",
    "h": "time",
    "kg": "mass",
    "g": "mass",
    "kg/m3": "density",
    "N": "force",
    "kN": "force",
    "Pa": "pressure",
    "kPa": "pressure",
    "MPa": "pressure",
    "GPa": "pressure",
    "W": "power",
    "kW": "power",
    "W/mK": "thermal conductivity",
    "K": "temperature",
    "C": "temperature",
    "J": "energy",
    "kJ": "energy",
    "mol": "amount",
    "A": "current",
    "V": "voltage",
    "Hz": "frequency",
    "%": "dimensionless",
}
KNOWN_UNITS = set(_DIMENSIONS)


def check_units(values: Mapping[str, Any]) -> ScientificFinding:
    try:
        import pint
    except ImportError:
        pint = None
    unknown: dict[str, str] = {}
    mismatched: dict[str, dict[str, str]] = {}
    checked_dimensions = 0
    registry = pint.UnitRegistry() if pint is not None else None
    for key, value in values.items():
        unit, expected = _unit_pair(str(key), value)
        if registry is None:
            if unit not in KNOWN_UNITS:
                unknown[str(key)] = unit
            elif expected:
                if expected not in KNOWN_UNITS:
                    unknown[str(key)] = expected
                else:
                    checked_dimensions += 1
                    if _DIMENSIONS[unit] != _DIMENSIONS[expected]:
                        mismatched[str(key)] = {"unit": unit, "expected": expected}
            continue
        try:
            actual_quantity = registry.Unit(_pint_unit(unit))
            expected_quantity = (
                registry.Unit(_pint_unit(expected)) if expected else None
            )
            if expected_quantity is not None:
                checked_dimensions += 1
                if actual_quantity.dimensionality != expected_quantity.dimensionality:
                    mismatched[str(key)] = {"unit": unit, "expected": expected}
        except Exception:
            unknown[str(key)] = unit
    passed = not unknown and not mismatched
    return ScientificFinding(
        check="units",
        passed=passed,
        message="Units are dimensionally consistent."
        if passed and registry is not None
        else (
            "Units are recognised." if passed else "Some units need explicit review."
        ),
        severity="error" if not passed else "info",
        evidence={
            "unknown": unknown,
            "mismatched": mismatched,
            "checked": len(values),
            "dimensional_checks": checked_dimensions,
            "engine": "pint" if registry is not None else "known-unit-fallback",
        },
    )


def _unit_pair(name: str, value: Any) -> tuple[str, str]:
    if isinstance(value, Mapping):
        return str(value.get("unit", "")), str(value.get("expected", ""))
    unit = str(value)
    lowered = name.lower()
    expectations = (
        (("stress", "pressure"), "Pa"),
        (("density",), "kg/m3"),
        (("mass",), "kg"),
        (("area",), "m2"),
        (("force", "load"), "N"),
        (("energy",), "J"),
        (("power",), "W"),
        (("temperature",), "K"),
        (("width", "height", "length", "span", "deflection"), "m"),
    )
    expected = next(
        (
            dimension
            for names, dimension in expectations
            if any(item in lowered for item in names)
        ),
        "",
    )
    return unit, expected


def _pint_unit(unit: str) -> str:
    aliases = {
        "": "dimensionless",
        "m2": "meter**2",
        "m3": "meter**3",
        "kg/m3": "kilogram/meter**3",
        "W/mK": "watt/(meter*kelvin)",
        "C": "degC",
        "%": "percent",
    }
    if unit in aliases:
        return aliases[unit]
    return unit.replace("m3", "meter**3").replace("m2", "meter**2")
