"""Validation and matching for production policy conditions."""

from __future__ import annotations

from typing import Any


def validate_policy_conditions(conditions: dict[str, Any]) -> None:
    """Reject unsupported conditions so a misspelled restriction cannot grant access."""
    if not isinstance(conditions, dict) or set(conditions) - {"unless", "equals"}:
        raise ValueError("Policy conditions support only unless and equals.")
    if "unless" in conditions and (
        not isinstance(conditions["unless"], str) or not conditions["unless"].strip()
    ):
        raise ValueError("Policy unless must name a context field.")
    if "equals" in conditions and not isinstance(conditions["equals"], dict):
        raise ValueError("Policy equals must be an object.")


def conditions_match(conditions: dict[str, Any], context: dict[str, Any]) -> bool:
    unless = conditions.get("unless")
    if unless and bool(context.get(str(unless))):
        return False
    equals = conditions.get("equals")
    if isinstance(equals, dict):
        for key, expected in equals.items():
            if key not in context or context[key] != expected:
                return False
    return True
