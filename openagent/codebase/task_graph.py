"""Phase 3: validate a run's task dependency graph before execution.

Reports unknown dependencies and cycles explicitly, so a deadlock is named rather than
reported as a vague "cannot continue". Pure: operates on task dicts, no I/O.
"""

from __future__ import annotations

from typing import Any


def _unknown_dependency_edges(
    graph: dict[str, list[str]],
    known_ids: set[str],
) -> list[dict[str, str]]:
    unknown: list[dict[str, str]] = []
    for task_id, deps in graph.items():
        for dep in deps:
            if dep not in known_ids:
                unknown.append({"task": task_id, "missing": dep})
    return unknown


def _dependency_cycles(graph: dict[str, list[str]]) -> list[list[str]]:
    cycles: list[list[str]] = []
    state: dict[str, int] = {}  # 0 = unvisited, 1 = on stack, 2 = done
    stack: list[str] = []
    # Iterative depth-first search: a long dependency chain must not exhaust the Python
    # call stack while the run is being diagnosed.
    for root in graph:
        if state.get(root, 0) != 0:
            continue
        state[root] = 1
        stack.append(root)
        frames = [iter(graph.get(root, []))]
        while frames:
            for dep in frames[-1]:
                if dep not in graph:
                    continue
                if state.get(dep, 0) == 1:
                    cycles.append(stack[stack.index(dep) :] + [dep])
                elif state.get(dep, 0) == 0:
                    state[dep] = 1
                    stack.append(dep)
                    frames.append(iter(graph.get(dep, [])))
                    break
            else:
                state[stack.pop()] = 2
                frames.pop()
    return cycles


def _dependency_ids(task: dict[str, Any]) -> list[str]:
    """A task's dependency ids; a missing, null or single-string value is not a list of characters."""
    raw = task.get("depends_on")
    if raw is None:
        return []
    if isinstance(raw, (str, int)):
        raw = [raw]
    return [str(dep) for dep in raw] if isinstance(raw, (list, tuple, set)) else []


def validate_task_graph(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Return {"valid", "unknown_dependencies", "cycles"} for tasks with id and depends_on."""
    ids: set[str] = set()
    invalid_ids: list[str] = []
    graph: dict[str, list[str]] = {}
    for task in tasks:
        task_id = str(task.get("id") or "").strip()
        if not task_id or task_id in ids:
            invalid_ids.append(task_id)
            continue
        ids.add(task_id)
        graph[task_id] = _dependency_ids(task)
    unknown = _unknown_dependency_edges(graph, ids)
    cycles = _dependency_cycles(graph)

    return {
        "valid": not invalid_ids and not unknown and not cycles,
        "invalid_ids": invalid_ids,
        "unknown_dependencies": unknown,
        "cycles": cycles,
    }


def independent_batch(
    ready: list[dict[str, Any]], declared_files: dict[str, list[str]]
) -> list[str]:
    """Pick ready tasks that may run together: each declares files, and no two share a file.

    Tasks without a declared write set are never batched, since their edits cannot be
    checked for conflicts. Order follows the ready list, so selection is deterministic.
    """
    claimed: set[str] = set()
    batch: list[str] = []
    for task in ready:
        task_id = str(task.get("id", ""))
        files = {path for path in declared_files.get(task_id, []) if path}
        if not files or files & claimed:
            continue
        claimed |= files
        batch.append(task_id)
    return batch


SLICE_LAYERS = ("ui", "api", "persistence", "tests")


def layer_of(path: str) -> str | None:
    """Classify a repository path into a vertical-slice layer, or None when unknown.

    A path heuristic, not a parser: it matches conventional directory and file names.
    """
    normalized = "/" + str(path).replace("\\", "/").lower().lstrip("/")
    name = normalized.rsplit("/", 1)[-1]
    if (
        "/tests/" in normalized
        or "/__tests__/" in normalized
        or name.startswith("test_")
        or ".test." in name
        or ".spec." in name
    ):
        return "tests"
    if any(
        token in normalized
        for token in (
            "/migrations/",
            "/models/",
            "/models.",
            "/schema",
            "/repositories/",
            "/repository.",
            "/db/",
            "/sql/",
            "/storage.",
            "/persistence",
        )
    ):
        return "persistence"
    if name.endswith(
        (".tsx", ".jsx", ".vue", ".svelte", ".css", ".scss", ".html")
    ) or any(
        token in normalized
        for token in ("/components/", "/screens/", "/pages/", "/ui/")
    ):
        return "ui"
    if any(
        token in normalized
        for token in (
            "/routes/",
            "/routes.",
            "/api/",
            "/controllers/",
            "/handlers/",
            "/endpoints/",
            "/backend/",
        )
    ):
        return "api"
    return None


def missing_slice_layers(
    declared_files: list[str], touched_files: list[str]
) -> list[str]:
    """Layers a multi-layer task declared but has not yet changed.

    A task that declares files in one layer only has no slice requirement. A task that
    declares two or more layers must change every one of them before it can be complete.
    """
    required = {layer for layer in (layer_of(path) for path in declared_files) if layer}
    if len(required) < 2:
        return []
    touched = {layer for layer in (layer_of(path) for path in touched_files) if layer}
    return sorted(required - touched)
