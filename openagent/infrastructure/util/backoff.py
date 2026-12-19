"""Bounded exponential backoff for loops that retry after a failure."""

from __future__ import annotations

import math


class ExponentialBackoff:
    """Delays that double from ``initial`` up to ``maximum``; ``reset`` after a success."""

    def __init__(self, initial: float = 1.0, maximum: float = 30.0) -> None:
        if not 0 < initial <= maximum or not math.isfinite(maximum):
            raise ValueError("backoff needs 0 < initial <= maximum")
        self.initial = float(initial)
        self.maximum = float(maximum)
        self._next = self.initial

    def next_delay(self) -> float:
        delay = self._next
        self._next = min(self.maximum, self._next * 2)
        return delay

    def reset(self) -> None:
        self._next = self.initial
