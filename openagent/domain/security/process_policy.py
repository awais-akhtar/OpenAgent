"""Shared policy for bounded, non-shell child process execution."""

from __future__ import annotations

from dataclasses import dataclass
import os
import math
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from typing import Callable, Iterable, Mapping, Protocol

from openagent.infrastructure import process_control


DEFAULT_ENV_KEYS = frozenset(
    {
        "COMSPEC",
        "HOME",
        "HOMEDRIVE",
        "HOMEPATH",
        "LANG",
        "LOCALAPPDATA",
        "PATH",
        "PATHEXT",
        "PROGRAMDATA",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "WINDIR",
    }
)


class CancellationSignal(Protocol):
    def is_set(self) -> bool: ...


@dataclass(frozen=True)
class ProcessPolicy:
    timeout_seconds: float = 30.0
    max_output_bytes: int = 100_000
    max_input_bytes: int = 1_000_000
    max_memory_bytes: int | None = None
    poll_interval_seconds: float = 0.02
    allowed_cwd_roots: tuple[Path, ...] = ()
    allowed_executables: tuple[str, ...] = ()
    env_keys: frozenset[str] = DEFAULT_ENV_KEYS


@dataclass(frozen=True)
class ProcessResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    output_truncated: bool
    cancelled: bool = False
    resource_limited: bool = False
    peak_memory_bytes: int = 0


def _contained_cwd(cwd: str | Path | None, roots: Iterable[Path]) -> Path:
    resolved = Path(cwd or Path.cwd()).expanduser().resolve()
    allowed = tuple(Path(root).expanduser().resolve() for root in roots)
    if allowed and not any(
        resolved == root or root in resolved.parents for root in allowed
    ):
        raise ValueError("process cwd is outside the configured workspace boundary")
    return resolved


def _validate_executable(
    argv: list[str],
    allowed: tuple[str, ...],
    *,
    cwd: Path | None = None,
) -> str:
    executable = argv[0].strip()
    execution_cwd = cwd or Path.cwd()
    executable_path = Path(executable).expanduser()
    has_path = executable_path.is_absolute() or "/" in executable or "\\" in executable
    if has_path:
        candidate = (
            executable_path
            if executable_path.is_absolute()
            else execution_cwd / executable_path
        )
        resolved = str(candidate.resolve()) if candidate.exists() else ""
    else:
        # Resolve against the parent process PATH and launch the resulting
        # absolute path. A caller-supplied child PATH must not swap the binary
        # after the allowlist check has passed.
        resolved = shutil.which(executable) or ""
        if not resolved and executable_path.exists():
            resolved = str(executable_path.resolve())
    if not resolved or not Path(resolved).is_file():
        raise FileNotFoundError(f"executable not found: {executable}")
    if not allowed:
        return str(Path(resolved).resolve())
    # Bind the allowlist to resolved paths, never to bare file names: a bare
    # name such as "git" must not also admit some other "git" elsewhere.
    accepted: set[str] = set()
    for item in allowed:
        configured = str(item).strip()
        if not configured:
            continue
        configured_path = Path(configured).expanduser()
        configured_has_path = (
            configured_path.is_absolute() or "/" in configured or "\\" in configured
        )
        configured_resolved = (
            str(
                (
                    configured_path
                    if configured_path.is_absolute()
                    else execution_cwd / configured_path
                ).resolve()
            )
            if configured_has_path
            and (
                configured_path
                if configured_path.is_absolute()
                else execution_cwd / configured_path
            ).exists()
            else shutil.which(configured)
        )
        if configured_resolved:
            accepted.add(str(Path(configured_resolved).resolve()).casefold())
    if str(Path(resolved).resolve()).casefold() not in accepted:
        raise PermissionError(f"executable is not allowlisted: {Path(resolved).name}")
    return str(Path(resolved).resolve())


def _start_job(process: subprocess.Popen[bytes]) -> int:
    """Put ``process`` in a kill-on-close job so a kill reaches grandchildren; 0 if unavailable."""
    if os.name != "nt":
        return 0
    job = 0
    try:
        job = process_control.new_kill_on_close_job()
        if job and process_control.assign_to_job(job, int(process._handle)):  # type: ignore[attr-defined]
            return job
    except Exception:
        pass
    if job:
        process_control.close_job(job)
    return 0


def _terminate_job(job: int) -> bool:
    try:
        return process_control.terminate_job(job)
    except Exception:
        return False


def _windows_taskkill_tree(pid: int) -> bool:
    try:
        completed = subprocess.run(
            ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        return completed.returncode == 0
    except Exception:
        return False


def _terminate_process_tree(process: subprocess.Popen[bytes], job: int = 0) -> None:
    """Stop the child and every descendant (job object / taskkill /T on Windows, process group elsewhere)."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        if job and _terminate_job(job):
            try:
                process.wait(timeout=2)
                return
            except Exception:
                pass
        if _windows_taskkill_tree(process.pid):
            try:
                process.wait(timeout=2)
                return
            except Exception:
                pass
        try:
            process.kill()
        except Exception:
            pass
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=1)
    except Exception:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass


def _process_memory_bytes(pid: int) -> int:
    """Return the process peak working set when the host exposes it."""

    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            handle = ctypes.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
            if not handle:
                return 0
            try:
                counters = ProcessMemoryCounters()
                counters.cb = ctypes.sizeof(counters)
                ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                    handle, ctypes.byref(counters), counters.cb
                )
                return int(counters.PeakWorkingSetSize) if ok else 0
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        for line in status.splitlines():
            if line.startswith(("VmHWM:", "VmRSS:")):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, AttributeError):
        return 0
    return 0


def run_process(
    argv: list[str],
    *,
    cwd: str | Path | None = None,
    policy: ProcessPolicy | None = None,
    env: Mapping[str, str] | None = None,
    input_data: str | bytes | None = None,
    cancel_event: CancellationSignal | None = None,
    on_output: Callable[[str, str], None] | None = None,
) -> ProcessResult:
    """Run argv with cwd, environment, timeout, and output limits enforced."""

    effective = policy or ProcessPolicy()
    try:
        timeout_seconds = float(effective.timeout_seconds)
        poll_interval_seconds = float(effective.poll_interval_seconds)
        output_limit = max(1_000, int(effective.max_output_bytes))
        input_limit = max(0, int(effective.max_input_bytes))
        memory_limit = (
            max(1, int(effective.max_memory_bytes))
            if effective.max_memory_bytes is not None
            else None
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("process limits must be valid finite numbers") from exc
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("process timeout must be finite and positive")
    if not math.isfinite(poll_interval_seconds):
        raise ValueError("process polling interval must be finite")
    clean_argv = [str(part) for part in argv if str(part)]
    if not clean_argv:
        raise ValueError("command is required")
    resolved_cwd = _contained_cwd(cwd, effective.allowed_cwd_roots)
    # Pin the exact executable before spawning. Otherwise a child-provided
    # PATH can resolve a different program after the allowlist check.
    clean_argv[0] = _validate_executable(
        clean_argv, effective.allowed_executables, cwd=resolved_cwd
    )
    source_env = dict(os.environ if env is None else env)
    child_env = {
        key: value
        for key, value in source_env.items()
        if key.upper() in effective.env_keys
    }
    encoded_input = (
        input_data.encode("utf-8") if isinstance(input_data, str) else input_data
    )
    if encoded_input is not None and len(encoded_input) > input_limit:
        raise ValueError("process input exceeds the configured policy limit")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    process = subprocess.Popen(
        clean_argv,
        cwd=str(resolved_cwd),
        env=child_env,
        stdin=subprocess.PIPE if encoded_input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        creationflags=flags,
        start_new_session=os.name != "nt",
    )
    job = _start_job(process)
    limit = output_limit
    output: dict[str, bytearray] = {"stdout": bytearray(), "stderr": bytearray()}
    truncated = threading.Event()

    def drain(name: str, stream: object) -> None:
        pending = bytearray()

        def publish_lines(*, final: bool = False) -> None:
            if on_output is None:
                return
            while True:
                newline = pending.find(b"\n")
                if newline < 0:
                    if final and pending:
                        raw = bytes(pending)
                        pending.clear()
                    else:
                        return
                else:
                    raw = bytes(pending[: newline + 1])
                    del pending[: newline + 1]
                try:
                    on_output(name, raw.decode("utf-8", errors="replace"))
                except Exception:
                    # Output persistence is best-effort; it must never deadlock
                    # or interrupt the supervised child process.
                    pass

        while True:
            # readline returns as soon as a process flushes a normal line,
            # unlike buffered read(8192), which can withhold small output
            # until EOF and defeats incremental terminal display.
            chunk = stream.readline(8192)  # type: ignore[attr-defined]
            if not chunk:
                break
            remaining = limit - len(output[name])
            if remaining > 0:
                accepted = chunk[:remaining]
                output[name].extend(accepted)
                if on_output is not None:
                    pending.extend(accepted)
                    publish_lines()
            if len(chunk) > remaining:
                truncated.set()
        publish_lines(final=True)

    readers = [
        threading.Thread(target=drain, args=("stdout", process.stdout), daemon=True),
        threading.Thread(target=drain, args=("stderr", process.stderr), daemon=True),
    ]
    for reader in readers:
        reader.start()
    writer: threading.Thread | None = None
    if encoded_input is not None and process.stdin is not None:

        def write_input() -> None:
            try:
                process.stdin.write(encoded_input)
                process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    process.stdin.close()
                except OSError:
                    pass

        writer = threading.Thread(target=write_input, daemon=True)
        writer.start()
    timed_out = False
    cancelled = False
    resource_limited = False
    peak_memory = 0
    deadline = time.monotonic() + max(0.1, timeout_seconds)
    poll_interval = max(0.005, min(poll_interval_seconds, 0.25))
    while process.poll() is None:
        peak_memory = max(peak_memory, _process_memory_bytes(process.pid))
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            _terminate_process_tree(process, job)
            break
        if memory_limit is not None and peak_memory > memory_limit:
            resource_limited = True
            _terminate_process_tree(process, job)
            break
        if time.monotonic() >= deadline:
            timed_out = True
            _terminate_process_tree(process, job)
            break
        try:
            process.wait(timeout=poll_interval)
        except subprocess.TimeoutExpired:
            continue
    if process.poll() is None:
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            _terminate_process_tree(process, job)
            if process.poll() is None:
                process.kill()
            process.wait()
    peak_memory = max(peak_memory, _process_memory_bytes(process.pid))
    if writer is not None:
        writer.join(timeout=1)
    # A normal exit can still leave descendants holding the pipes open; the
    # job (KILL_ON_JOB_CLOSE) reaps them on Windows.
    process_control.close_job(job)
    for reader in readers:
        reader.join(timeout=2)
    if os.name != "nt" and any(reader.is_alive() for reader in readers):
        # A normally exited leader can leave descendants running with inherited
        # stdout/stderr handles. Its process group still identifies that tree.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except OSError:
            pass
        for reader in readers:
            reader.join(timeout=0.5)
        if any(reader.is_alive() for reader in readers):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
        for reader in readers:
            reader.join(timeout=1)
    # Closing a pipe whose reader is still blocked (a grandchild holds the
    # other end) waits on that reader and would defeat the timeout.
    for reader, stream in zip(readers, (process.stdout, process.stderr)):
        if stream is not None and not reader.is_alive():
            stream.close()
    return ProcessResult(
        argv=tuple(clean_argv),
        returncode=130
        if cancelled
        else 125
        if resource_limited
        else 124
        if timed_out
        else int(process.returncode or 0),
        stdout=bytes(output["stdout"]).decode("utf-8", errors="replace"),
        stderr=bytes(output["stderr"]).decode("utf-8", errors="replace"),
        timed_out=timed_out,
        output_truncated=truncated.is_set(),
        cancelled=cancelled,
        resource_limited=resource_limited,
        peak_memory_bytes=peak_memory,
    )
