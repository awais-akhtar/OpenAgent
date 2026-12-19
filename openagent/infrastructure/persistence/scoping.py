"""Record scope shared by services that keep one account's records apart."""

from __future__ import annotations

from typing import Any


def owner_scope(project: str, owner: str) -> tuple[str, list[Any]]:
    """SQL condition and parameters for one project and, with accounts enforced, one owner.

    An empty owner is the single-user local mode, which keeps project scope only.
    """
    if owner:
        return "project = ? AND owner = ?", [project, owner]
    return "project = ?", [project]
