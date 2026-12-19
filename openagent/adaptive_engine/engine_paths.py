"""Logical-name lookup for engine source files.

Engine modules and native sources are grouped into folders (``experts``,
``families/glm``, ``distributed`` and so on). Source catalogs and receipts name
a file by its short engine name (``tensor_parallel``, ``native_glm_dsa.c``), not
by the folder that currently holds it, so the files can move between groups
without rewriting every catalog. A short name that matches more than one file is
ambiguous and is not resolved.
"""

from __future__ import annotations

from pathlib import Path

_INDEX: dict[tuple[Path, str], dict[str, list[Path]]] = {}
_EXCLUDED_PARTS = {"__pycache__", "node_modules"}


def _index(root: Path, suffix: str) -> dict[str, list[Path]]:
    key = (Path(root), suffix)
    index = _INDEX.get(key)
    if index is None:
        index = {}
        resolved_root = Path(root).resolve()
        for path in sorted(Path(root).rglob(f"*{suffix}")):
            if _EXCLUDED_PARTS & set(path.parts):
                continue
            if not path.resolve().is_relative_to(resolved_root):
                continue
            parts = (
                path.relative_to(root).with_suffix("").parts
                if suffix == ".py"
                else path.relative_to(root).parts
            )
            if suffix == ".py" and parts[-1] == "__init__":
                continue  # group packages are folders, not logical modules
            for start in range(len(parts)):
                name = "/".join(parts[start:])
                index.setdefault(name, []).append(path)
        _INDEX[key] = index
    return index


def locate_engine_module(root, module_name) -> Path | None:
    """Return the ``.py`` file for a module name such as ``tensor_parallel`` or ``glm/native_glm_dsa``."""
    matches = _index(Path(root), ".py").get(Path(str(module_name)).as_posix(), [])
    return matches[0] if len(matches) == 1 else None


def locate_engine_file(root, reference) -> Path | None:
    """Return a non-Python engine source (``native_x.c``, headers) by its short or grouped path."""
    reference = Path(str(reference)).as_posix()
    candidate = Path(reference)
    if (
        candidate.is_absolute()
        or candidate.drive
        or any(part in ("", ".", "..") for part in candidate.parts)
    ):
        return None
    direct = Path(root) / reference
    if direct.is_file() and direct.resolve().is_relative_to(Path(root).resolve()):
        return direct
    if reference.endswith(".py"):
        return locate_engine_module(root, reference[:-3])
    suffix = Path(reference).suffix
    if not suffix:
        return None
    matches = _index(Path(root), suffix).get(reference, [])
    return matches[0] if len(matches) == 1 else None


def engine_source(root, reference) -> Path:
    """Path of a named engine source, falling back to ``root / reference`` so a missing file still reports its own name."""
    candidate = Path(str(reference))
    if (
        candidate.is_absolute()
        or candidate.drive
        or any(part in ("", ".", "..") for part in candidate.parts)
    ):
        raise ValueError("engine source reference must stay under its source root")
    return locate_engine_file(root, reference) or Path(root) / reference


ENGINE_PACKAGE = "openagent.adaptive_engine"
ENGINE_ROOT = Path(__file__).resolve().parent


def import_engine_module(name):
    """Import an engine module by short name (``torch_qwen4_decoder``) wherever its group folder keeps it."""
    from importlib import import_module

    try:
        return import_module(f"{ENGINE_PACKAGE}.{name}")
    except ModuleNotFoundError as error:
        if error.name is None or not f"{ENGINE_PACKAGE}.{name}".startswith(error.name):
            raise
    path = locate_engine_module(ENGINE_ROOT, name.replace(".", "/"))
    if path is None:
        raise ModuleNotFoundError(f"engine module {name!r} not found", name=name)
    relative = path.relative_to(ENGINE_ROOT).with_suffix("")
    parts = relative.parts[:-1] if relative.name == "__init__" else relative.parts
    return import_module(".".join((ENGINE_PACKAGE, *parts)))
