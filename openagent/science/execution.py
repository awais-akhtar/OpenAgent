"""Policy-checked, bounded isolated subprocess execution and profiling."""

from __future__ import annotations

import ast
import math
import sys
import time
import tempfile
from dataclasses import dataclass, replace
import threading
from pathlib import Path
from typing import Callable

from ..domain.security.process_policy import ProcessPolicy, ProcessResult, run_process
from openagent.infrastructure.util.hashing import sha256_hex


@dataclass(frozen=True)
class ExecutionRecord:
    status: str
    stdout: str
    stderr: str
    returncode: int
    elapsed_ms: float
    attempts: int
    peak_memory_bytes: int = 0
    attempt_history: tuple[dict[str, object], ...] = ()
    final_code: str = ""
    repairs: int = 0
    lifecycle: tuple[dict[str, object], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "returncode": self.returncode,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "attempts": self.attempts,
            "peak_memory_bytes": self.peak_memory_bytes,
            "attempt_history": [dict(item) for item in self.attempt_history],
            "final_code": self.final_code,
            "repairs": self.repairs,
            "lifecycle": [dict(item) for item in self.lifecycle],
        }


class ScientificCodeRunner:
    """Runs policy-checked scripts in a bounded isolated subprocess.

    This is defense in depth for local scientific jobs, not a secure sandbox.
    """

    def run(
        self,
        code: str,
        *,
        timeout_seconds: float = 10.0,
        memory_limit_mb: int = 512,
        retries: int = 0,
        repair: Callable[[str, str], str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ExecutionRecord:
        if not isinstance(code, str):
            raise ValueError("scientific source must be text")
        if len(code.encode("utf-8")) > MAX_SCIENTIFIC_SOURCE_BYTES:
            raise ValueError(
                f"scientific source must be at most {MAX_SCIENTIFIC_SOURCE_BYTES} UTF-8 bytes"
            )
        if (
            type(memory_limit_mb) is not int
            or memory_limit_mb < 32
            or memory_limit_mb > 16_384
        ):
            raise ValueError("memory_limit_mb must be between 32 and 16384")
        if type(retries) is not int or retries < 0 or retries > MAX_SCIENTIFIC_RETRIES:
            raise ValueError(
                f"retries must be an integer between 0 and {MAX_SCIENTIFIC_RETRIES}"
            )
        if isinstance(timeout_seconds, bool):
            raise ValueError("timeout_seconds must be finite and positive")
        try:
            timeout_seconds = float(timeout_seconds)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("timeout_seconds must be finite and positive") from exc
        if not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 3600:
            raise ValueError("timeout_seconds must be finite and between 0 and 3600")
        current = code
        repairer = repair or repair_scientific_code
        started = time.perf_counter()
        last: ProcessResult | None = None
        attempts = 0
        peak_memory = 0
        history: list[dict[str, object]] = []
        lifecycle: list[dict[str, object]] = [
            {
                "stage": "code_prepared",
                "status": "complete",
                "message": "Python source prepared for bounded isolated subprocess execution.",
            }
        ]
        repairs = 0
        for attempts in range(1, max(1, retries + 1) + 1):
            violations = execution_policy_violations(current)
            if violations:
                message = "Execution policy rejected the source: " + "; ".join(
                    violations
                )
                last = ProcessResult(
                    (sys.executable, "-I", "-c", "<blocked>"),
                    126,
                    "",
                    message,
                    False,
                    False,
                )
                history.append(
                    {
                        "attempt": attempts,
                        "returncode": 126,
                        "elapsed_ms": 0.0,
                        "code_sha256": sha256_hex(current),
                        "stderr_tail": message,
                        "stdout_tail": "",
                        "repair_applied": False,
                        "policy_violations": list(violations),
                    }
                )
                lifecycle.append(
                    {
                        "stage": "policy",
                        "status": "rejected",
                        "attempt": attempts,
                        "message": message,
                    }
                )
                break
            lifecycle.append(
                {
                    "stage": "execute",
                    "status": "running",
                    "attempt": attempts,
                    "message": f"Running attempt {attempts}.",
                }
            )
            attempt_started = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix="openagent-science-") as workspace:
                last = run_process(
                    [sys.executable, "-I", str(_GUARD)],
                    cwd=workspace,
                    input_data=current,
                    policy=ProcessPolicy(
                        timeout_seconds=max(0.1, timeout_seconds),
                        max_output_bytes=20_000,
                        max_input_bytes=MAX_SCIENTIFIC_SOURCE_BYTES,
                        max_memory_bytes=memory_limit_mb * 1024 * 1024,
                        allowed_cwd_roots=(Path(workspace),),
                        allowed_executables=(sys.executable,),
                    ),
                    cancel_event=cancel_event,
                )
            peak_memory = max(peak_memory, last.peak_memory_bytes)
            stderr = last.stderr
            if last.resource_limited:
                stderr = f"{stderr}\nExecution exceeded the {memory_limit_mb} MB memory limit.".strip()
                last = replace(last, stderr=stderr)
                lifecycle[-1] = {
                    "stage": "resource_limit",
                    "status": "terminated",
                    "attempt": attempts,
                    "message": f"Attempt {attempts} exceeded the {memory_limit_mb} MB memory limit.",
                }
            elif last.cancelled:
                stderr = f"{stderr}\nExecution cancelled.".strip()
                last = replace(last, stderr=stderr)
                lifecycle[-1] = {
                    "stage": "execute",
                    "status": "cancelled",
                    "attempt": attempts,
                    "message": f"Attempt {attempts} was cancelled.",
                }
            elif last.timed_out:
                stderr = f"{stderr}\nExecution timed out.".strip()
                last = replace(last, stderr=stderr)
            entry: dict[str, object] = {
                "attempt": attempts,
                "returncode": last.returncode,
                "elapsed_ms": round((time.perf_counter() - attempt_started) * 1000, 3),
                "code_sha256": sha256_hex(current),
                "stderr_tail": last.stderr[-2000:],
                "stdout_tail": last.stdout[-2000:],
                "repair_applied": False,
                "output_truncated": last.output_truncated,
            }
            if last.returncode == 0:
                history.append(entry)
                lifecycle[-1] = {
                    "stage": "execute",
                    "status": "complete",
                    "attempt": attempts,
                    "message": f"Attempt {attempts} completed successfully.",
                }
                break
            if last.cancelled:
                history.append(entry)
                break
            if lifecycle[-1].get("stage") != "resource_limit":
                lifecycle[-1] = {
                    "stage": "execute",
                    "status": "failed",
                    "attempt": attempts,
                    "message": f"Attempt {attempts} returned exit code {last.returncode}.",
                }
            lifecycle.append(
                {
                    "stage": "traceback",
                    "status": "captured",
                    "attempt": attempts,
                    "message": _traceback_summary(last.stderr),
                }
            )
            if attempts > retries:
                history.append(entry)
                break
            repaired = repairer(current, last.stderr)
            if (
                not isinstance(repaired, str)
                or len(repaired.encode("utf-8")) > MAX_SCIENTIFIC_SOURCE_BYTES
            ):
                history.append(entry)
                lifecycle.append(
                    {
                        "stage": "repair",
                        "status": "rejected",
                        "attempt": attempts,
                        "message": "The repair was not valid bounded source text.",
                    }
                )
                break
            if repaired == current:
                history.append(entry)
                lifecycle.append(
                    {
                        "stage": "repair",
                        "status": "not_available",
                        "attempt": attempts,
                        "message": "No safe repair was produced.",
                    }
                )
                break
            repairs += 1
            entry["repair_applied"] = True
            history.append(entry)
            lifecycle.append(
                {
                    "stage": "repair",
                    "status": "complete",
                    "attempt": attempts,
                    "message": "A bounded repair was applied from the captured traceback.",
                }
            )
            current = repaired
        assert last is not None
        return ExecutionRecord(
            "cancelled"
            if last.cancelled
            else "completed"
            if last.returncode == 0
            else "failed",
            last.stdout[-20000:],
            last.stderr[-20000:],
            last.returncode,
            (time.perf_counter() - started) * 1000,
            attempts,
            peak_memory,
            tuple(history),
            current,
            repairs,
            tuple(
                lifecycle
                + [
                    {
                        "stage": "profile",
                        "status": "complete",
                        "message": f"Recorded {round((time.perf_counter() - started) * 1000, 3)} ms elapsed time and {peak_memory} peak bytes.",
                    }
                ]
            ),
        )


def repair_scientific_code(code: str, traceback: str) -> str:
    """Repair common missing scientific imports without inventing new logic."""

    repairs = (
        ("name 'math' is not defined", "import math"),
        ("name 'np' is not defined", "import numpy as np"),
        ("name 'pd' is not defined", "import pandas as pd"),
        ("name 'sp' is not defined", "import sympy as sp"),
    )
    for message, statement in repairs:
        if message in traceback and statement not in code:
            return f"{statement}\n{code}"
    return code


_GUARD = Path(__file__).with_name("execution_guard.py")
MAX_SCIENTIFIC_SOURCE_BYTES = 1_000_000
MAX_SCIENTIFIC_RETRIES = 5
_BLOCKED_IMPORTS = frozenset(
    {
        "aiohttp",
        "asyncio",
        "builtins",
        "code",
        "codeop",
        "concurrent",
        "ctypes",
        "ftplib",
        "gc",
        "http",
        "httpx",
        "importlib",
        "inspect",
        "marshal",
        "msvcrt",
        "multiprocessing",
        "nt",
        "os",
        "pathlib",
        "pickle",
        "pkgutil",
        "posix",
        "pty",
        "requests",
        "runpy",
        "select",
        "selectors",
        "shutil",
        "signal",
        "smtplib",
        "socket",
        "socketserver",
        "ssl",
        "subprocess",
        "sys",
        "tempfile",
        "urllib",
        "webbrowser",
        "winreg",
        "xmlrpc",
        "_winapi",
        # Modules that run or read text they are given, and the raw modules behind the refused ones.
        "bdb",
        "cProfile",
        "doctest",
        "linecache",
        "pdb",
        "profile",
        "timeit",
        "trace",
        "sqlite3",
        "_ctypes",
        "_io",
        "_posixsubprocess",
        "_socket",
        "_sqlite3",
    }
)
_BLOCKED_CALLS = frozenset(
    {
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
        "__import__",
    }
)
# Naming one of these (``f = open``) is refused as well as calling it, so an alias cannot hide the call.
_BLOCKED_NAMES = frozenset(
    {
        "__import__",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "open",
        "setattr",
        "breakpoint",
        "__builtins__",
        "__loader__",
        "__spec__",
    }
)
_BLOCKED_ATTRIBUTES = frozenset(
    {
        "call",
        "check_call",
        "check_output",
        "connect",
        "execv",
        "execve",
        "open",
        "popen",
        "remove",
        "rename",
        "replace",
        "rmdir",
        "rmtree",
        "run",
        "spawn",
        "system",
        "unlink",
        "urlopen",
        "write_bytes",
        "write_text",
        "startfile",
        "kill",
        "killpg",
        "chmod",
        "chown",
        "mkdir",
        "makedirs",
        "symlink",
        "link",
        "truncate",
        "fromfile",
        "tofile",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "load",
        "loadtxt",
        "genfromtxt",
        "savefig",
        "read_csv",
        "read_json",
        "read_excel",
        "read_pickle",
        "to_csv",
        "to_json",
        "to_excel",
        "to_pickle",
        "to_parquet",
        "attrgetter",
        "methodcaller",
        "FileIO",
        "open_code",
    }
)
# os.exec*/os.spawn*/os.popen*/os.posix_spawn* are refused by prefix, not just the two names listed above.
_BLOCKED_ATTRIBUTE_PREFIXES = ("execl", "execv", "spawn", "popen", "posix_spawn")
# Allowed modules re-export these (``random._os``), so they are refused by attribute and by ``from`` import too.
_BLOCKED_REEXPORTS = frozenset({"builtins", "ctypes", "os", "subprocess", "sys"})


def _blocked_reference(name: str) -> bool:
    """Whether taking a reference to *name* would let a later plain call reach something refused."""
    return name in _BLOCKED_ATTRIBUTES or name.lstrip("_") in _BLOCKED_REEXPORTS


def _from_import(node: ast.AST | None, imported: set[str]) -> bool:
    """Whether an expression may evaluate to something that came from an import."""
    if node is None:
        return False
    if isinstance(node, ast.Name):
        return node.id in imported
    if isinstance(node, (ast.Attribute, ast.Subscript, ast.Starred)):
        return _from_import(node.value, imported)
    if isinstance(node, ast.Call):
        return _from_import(node.func, imported)
    return any(_from_import(child, imported) for child in ast.iter_child_nodes(node))


def _imported_names(tree: ast.AST) -> set[str]:
    """Names bound by an import, and names later assigned from one (``m = io``)."""
    names = {
        alias.asname or alias.name.split(".", 1)[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    bindings: list[tuple[ast.AST, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            bindings.extend((target, node.value) for target in node.targets)
        elif (
            isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr))
            and node.value is not None
        ):
            bindings.append((node.target, node.value))
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            bindings.append((node.target, node.iter))
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            bindings.append((node.optional_vars, node.context_expr))
    while True:
        found = {
            item.id
            for target, value in bindings
            if _from_import(value, names)
            for item in ast.walk(target)
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
        }
        if found <= names:
            return names
        names |= found


def execution_policy_violations(code: str) -> tuple[str, ...]:
    """Return conservative AST policy violations without executing source.

    Refused attribute names apply to what was imported, not to the script's own
    objects (``self.load``). Reading names cannot see everything a script does;
    ``execution_guard`` refuses the actions while it runs. Neither is a sandbox.
    """

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return (f"invalid Python syntax at line {exc.lineno or 0}",)
    violations: set[str] = set()
    imported = _imported_names(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _BLOCKED_IMPORTS:
                    violations.add(f"blocked import '{root}'")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in _BLOCKED_IMPORTS or node.level:
                violations.add(f"blocked import '{node.module or 'relative'}'")
            for alias in node.names:
                if alias.name in _BLOCKED_NAMES or _blocked_reference(alias.name):
                    violations.add(f"blocked name '{alias.name}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_CALLS:
                violations.add(f"blocked call '{node.func.id}'")
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in _BLOCKED_ATTRIBUTES
                and _from_import(node.func.value, imported)
            ):
                violations.add(f"blocked call '*.{node.func.attr}'")
        elif (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in _BLOCKED_NAMES
        ):
            violations.add(f"blocked name '{node.id}'")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                violations.add(f"blocked attribute '{node.attr}'")
            elif not _from_import(node.value, imported):
                continue
            elif node.attr.startswith(_BLOCKED_ATTRIBUTE_PREFIXES) and not isinstance(
                node.ctx, ast.Store
            ):
                violations.add(f"blocked attribute '*.{node.attr}'")
            elif _blocked_reference(node.attr) and isinstance(node.ctx, ast.Load):
                violations.add(f"blocked attribute '*.{node.attr}'")
    return tuple(sorted(violations))


def _traceback_summary(traceback: str) -> str:
    lines = [line.strip() for line in traceback.splitlines() if line.strip()]
    return (lines[-1] if lines else "Execution failed without a traceback.")[:500]
