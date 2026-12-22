"""Shared number parsing helpers."""

from __future__ import annotations

import argparse
import math
import os
from typing import Any, Sequence


def env_int_clamped(name: str, default: int, minimum: int, maximum: int) -> int:
    """Integer from environment variable *name*, clamped to [minimum, maximum].

    A missing or unparsable value falls back to *default* (which is clamped too).
    """
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError, OverflowError):
        value = default
    return max(minimum, min(maximum, value))


def finite_float(value: Any, message: str) -> float:
    """Return ``float(value)``; raise ``ValueError(message)`` if it is NaN or infinite."""
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(message)
    return parsed


def validate_u64_seed(seed: Any) -> None:
    """Accept ``None`` or an unsigned 64-bit ``int`` (not a bool); else ``ValueError``."""
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError("seed must be an unsigned 64-bit integer")


def positive_int_arg(value: Any) -> int:
    """argparse ``type=`` converter: an integer greater than zero."""
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def positive_int(value: Any, name: str) -> int:
    """Return *value* when it is an ``int`` (not a bool) greater than zero; else ``ValueError``."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def bounded_int(value: Any, name: str, minimum: int, maximum: int) -> int:
    """Parse an integral value without truncation, then enforce inclusive bounds."""
    try:
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, str):
            text = value.strip()
            if not text or not text.lstrip("+-").isdigit():
                raise ValueError
            result = int(text)
        elif isinstance(value, int):
            result = int(value)
        elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
            result = int(value)
        else:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a whole number") from exc
    if not minimum <= result <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return result


def solve_linear_system(
    matrix: Sequence[Sequence[float]], vector: Sequence[float]
) -> list[float]:
    size = len(vector)
    augmented = [list(matrix[row]) + [float(vector[row])] for row in range(size)]
    for pivot in range(size):
        best = max(range(pivot, size), key=lambda row: abs(augmented[row][pivot]))
        if abs(augmented[best][pivot]) < 1e-12:
            continue
        augmented[pivot], augmented[best] = augmented[best], augmented[pivot]
        scale = augmented[pivot][pivot]
        augmented[pivot] = [value / scale for value in augmented[pivot]]
        for row in range(size):
            if row == pivot:
                continue
            factor = augmented[row][pivot]
            if factor:
                augmented[row] = [
                    left - factor * right
                    for left, right in zip(augmented[row], augmented[pivot])
                ]
    return [augmented[row][-1] for row in range(size)]
