"""Shared route-contract helpers for domain modules."""

from __future__ import annotations

from typing import Any


Route = tuple[str, str]


def route_contract(
    group: str,
    routes: tuple[Route, ...],
    *,
    handling: str | None = None,
) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "group": group,
        "routes": [{"method": method, "path": path} for method, path in routes],
        "route_count": len(routes),
    }
    if handling is not None:
        contract["handling"] = handling
    return contract
