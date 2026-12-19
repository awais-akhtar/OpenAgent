"""Identify and stop local processes with operating-system facilities only.

A stored PID alone is unsafe because the OS reuses PIDs, so a launched process
is remembered by its PID together with its start time, and is only stopped
when both still match. Stopping always includes the children a runner spawned
(Ollama starts one worker per loaded model).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_STILL_ACTIVE = 259
_QUERY_LIMITED = 0x1000
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100
_FILETIME_UNIX_OFFSET = 11_644_473_600
_KILL_ON_JOB_CLOSE = 0x2000
_JOB_MEMORY = 0x200
_job = 0
_job_lock = threading.Lock()


def launch_options() -> dict:
    """Popen options that make the whole launched tree stoppable as one unit."""
    if os.name == "nt":
        return {"creationflags": NO_WINDOW}
    return {"start_new_session": True}


def bind_to_this_process(process: subprocess.Popen) -> bool:
    """Have Windows end ``process`` and its children if this application dies.

    The child joins a job that is closed with the application, so even a forced
    kill cannot leave it running. False where that is unavailable (other systems,
    or a refused assignment); the next start then cleans up what is left.
    """
    handle = getattr(process, "_handle", None)
    if os.name != "nt" or handle is None:
        return False
    job = _lifetime_job()
    if not job or not assign_to_job(job, int(handle)):
        return False
    # Windows virtual-environment launchers can start the real interpreter
    # before Popen returns. Children born before the launcher joined the job do
    # not join retroactively; attach those already present, parent first.
    return _assign_existing_descendants(job, process.pid)


def _assign_existing_descendants(job: int, parent_pid: int) -> bool:
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.IsProcessInJob.argtypes = (
        wintypes.HANDLE,
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.BOOL),
    )
    kernel32.IsProcessInJob.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    for pid in reversed(_windows_descendants(parent_pid)):
        handle = kernel32.OpenProcess(
            _PROCESS_TERMINATE | _PROCESS_SET_QUOTA | _QUERY_LIMITED, False, pid
        )
        if not handle:
            if process_start_time(pid) is None:
                continue
            return False
        try:
            already = wintypes.BOOL()
            if (
                kernel32.IsProcessInJob(handle, job, ctypes.byref(already))
                and already.value
            ):
                continue
            if not assign_to_job(job, handle) and process_start_time(pid) is not None:
                return False
        finally:
            kernel32.CloseHandle(handle)
    return True


def _lifetime_job() -> int:
    """The one kill-on-close job of this application process, created on first use."""
    global _job
    with _job_lock:
        _job = _job or new_kill_on_close_job()
        return _job


def new_preview_job(process: subprocess.Popen) -> int:
    """Put ``process`` in its own kill-on-close job; 0 if that is unavailable."""
    handle = getattr(process, "_handle", None)
    if os.name != "nt" or handle is None:
        return 0
    job = new_kill_on_close_job()
    if job and (
        not assign_to_job(job, int(handle))
        or not _assign_existing_descendants(job, process.pid)
    ):
        end_job(job)
        return 0
    return job


def terminate_job(job: int) -> bool:
    """End every process in a job without releasing it; False when Windows refuses."""
    if os.name != "nt" or not job:
        return False
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    return bool(kernel32.TerminateJobObject(job, 1))


def end_job(job: int) -> None:
    """End every process in a job and release it, including children whose parent already exited."""
    if os.name != "nt" or not job:
        return
    terminate_job(job)
    close_job(job)


def close_job(job: int) -> None:
    """Release a job handle; a kill-on-close job ends its processes now."""
    if os.name != "nt" or not job:
        return
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle(job)


def assign_to_job(job: int, handle: int) -> bool:
    """Put the process behind ``handle`` in ``job``; False when Windows refuses."""
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    return bool(kernel32.AssignProcessToJobObject(job, handle))


def _job_structures():
    """The Win32 limit-information structures, defined once for every job in this application."""
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", Basic),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    return Extended


_JOB_STRUCTURES = None


def _extended_limits():
    global _JOB_STRUCTURES
    _JOB_STRUCTURES = _JOB_STRUCTURES or _job_structures()
    return _JOB_STRUCTURES()


def new_kill_on_close_job(job_memory_limit: int = 0) -> int:
    """A Windows job whose processes end when its last handle closes; 0 if unavailable.

    ``job_memory_limit`` (bytes, 0 for none) also caps the combined committed memory of the job.
    """
    if os.name != "nt":
        return 0
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    )
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return 0
    limits = _extended_limits()
    limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
    if job_memory_limit:
        limits.BasicLimitInformation.LimitFlags |= _JOB_MEMORY
        limits.JobMemoryLimit = job_memory_limit
    # 9 = JobObjectExtendedLimitInformation. Windows closes the handle, and so
    # ends the job, when this process ends, however it ends.
    if not kernel32.SetInformationJobObject(
        job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
    ):
        close_job(job)
        return 0
    return int(job)


def _query_job_limits(job: int):
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.QueryInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
    )
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    info = _extended_limits()
    if not kernel32.QueryInformationJobObject(
        job, 9, ctypes.byref(info), ctypes.sizeof(info), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return info


def job_peak_memory(job: int) -> int:
    """Highest combined committed memory of the job's processes so far, in bytes; raises OSError."""
    return int(_query_job_limits(job).PeakJobMemoryUsed)


def job_memory_limit(job: int) -> int:
    """The combined-memory cap set on the job in bytes, 0 when none; raises OSError."""
    info = _query_job_limits(job)
    if not info.BasicLimitInformation.LimitFlags & _JOB_MEMORY:
        return 0
    return int(info.JobMemoryLimit)


def resume_primary_thread(pid: int) -> None:
    """Resume the one thread of a process started with CREATE_SUSPENDED; raises OSError/RuntimeError."""
    from ctypes import wintypes

    class ThreadEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", wintypes.LONG),
            ("tpDeltaPri", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "CreateToolhelp32Snapshot": ((wintypes.DWORD, wintypes.DWORD), wintypes.HANDLE),
        "Thread32First": (
            (wintypes.HANDLE, ctypes.POINTER(ThreadEntry)),
            wintypes.BOOL,
        ),
        "Thread32Next": ((wintypes.HANDLE, ctypes.POINTER(ThreadEntry)), wintypes.BOOL),
        "OpenThread": (
            (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD),
            wintypes.HANDLE,
        ),
        "ResumeThread": ((wintypes.HANDLE,), wintypes.DWORD),
        "CloseHandle": ((wintypes.HANDLE,), wintypes.BOOL),
    }
    for name, (args, result) in signatures.items():
        function = getattr(kernel32, name)
        function.argtypes, function.restype = args, result
    snapshot = kernel32.CreateToolhelp32Snapshot(0x4, 0)  # TH32CS_SNAPTHREAD
    if snapshot == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        item = ThreadEntry()
        item.dwSize = ctypes.sizeof(item)
        present = kernel32.Thread32First(snapshot, ctypes.byref(item))
        while present:
            if item.th32OwnerProcessID == pid:
                thread = kernel32.OpenThread(
                    0x2, False, item.th32ThreadID
                )  # THREAD_SUSPEND_RESUME
                if not thread:
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    if kernel32.ResumeThread(thread) == 0xFFFFFFFF:
                        raise ctypes.WinError(ctypes.get_last_error())
                finally:
                    kernel32.CloseHandle(thread)
                return
            item.dwSize = ctypes.sizeof(item)
            present = kernel32.Thread32Next(snapshot, ctypes.byref(item))
        raise RuntimeError("suspended child primary thread unavailable")
    finally:
        kernel32.CloseHandle(snapshot)


def process_start_time(pid: int) -> float | None:
    """Unix start time of a live process, or None if no such process is running."""
    if pid <= 0:
        return None
    if os.name == "nt":
        return _windows_start_time(pid)
    return _linux_start_time(pid)


def same_process(pid: int, started_at: float) -> bool | None:
    """True if ``pid`` is still the process that started at ``started_at``; None if it has exited."""
    current = process_start_time(pid)
    if current is None:
        return None
    return bool(started_at) and abs(current - started_at) <= 0.001


def terminate_tree(pid: int, *, timeout: float = 10.0) -> bool:
    """Stop a process and its descendants; True once the process is gone."""
    started_at = process_start_time(pid)
    if started_at is None:
        return True
    if os.name == "nt":
        # taskkill /T can be denied by a restricted Windows job even when this
        # process may terminate children it launched. Capture descendants first
        # and stop leaves before their parent, checking creation times to avoid
        # acting on a PID that the OS has since reused.
        targets = [
            (child, process_start_time(child)) for child in _windows_descendants(pid)
        ]
        targets.append((pid, started_at))
        for target, started in targets:
            if started is None or not same_process(target, started):
                continue
            try:
                os.kill(target, signal.SIGTERM)
            except OSError:
                pass  # it ended meanwhile, or may not be ended; the wait below tells which
        return all(
            _wait_gone(target, timeout, started)
            for target, started in targets
            if started is not None
        )

    # The group leader may exit promptly while a child ignores SIGTERM. Wait a
    # bounded grace period, then still kill the original process group. A dead
    # leader is expected here: its PID remains the group's ID while any member
    # survives. If that PID was reused for a different process in the meantime,
    # leave the new process and its group untouched.
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return _wait_gone(pid, timeout, started_at)
    _wait_gone(pid, timeout / 2, started_at)
    if same_process(pid, started_at) is not False:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return _wait_gone(pid, timeout, started_at)


def terminate_group(pid: int) -> None:
    """POSIX: signal whatever is left of a session whose leader may already have exited."""
    if os.name == "nt":
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def listening_ports(pid: int) -> set[int]:
    """TCP ports that ``pid`` or a process it started listens on; empty where that cannot be read."""
    try:
        if os.name == "nt":
            return _windows_listening_ports({pid, *_windows_descendants(pid)})
        return _proc_listening_ports(pid)
    except OSError:
        return set()


def _windows_listening_ports(pids: set[int]) -> set[int]:
    from ctypes import wintypes

    table_of = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable
    table_of.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.BOOL,
        wintypes.ULONG,
        ctypes.c_int,
        wintypes.ULONG,
    )
    table_of.restype = wintypes.DWORD
    ports: set[int] = set()
    # Per address family: the row's size in DWORDs and where its port and owner are.
    for family, width, port_at, pid_at in ((2, 6, 2, 5), (23, 14, 5, 13)):
        size = wintypes.DWORD(0)
        buffer = None
        for _ in range(4):  # the table can grow between the sizing call and the read
            # 3 = TCP_TABLE_OWNER_PID_LISTENER
            status = table_of(buffer, ctypes.byref(size), False, family, 3, 0)
            if status != 122:  # ERROR_INSUFFICIENT_BUFFER
                break
            buffer = ctypes.create_string_buffer(size.value)
        if status or buffer is None:
            continue
        words = (wintypes.DWORD * (size.value // 4)).from_buffer(buffer)
        for row in range(words[0]):
            start = 1 + row * width
            if words[start + pid_at] in pids:
                ports.add(socket.ntohs(words[start + port_at] & 0xFFFF))
    return ports


def _proc_listening_ports(pid: int) -> set[int]:
    """Linux: the listening sockets held by ``pid``'s process group (see ``launch_options``)."""
    inodes: set[str] = set()
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            if os.getpgid(int(entry.name)) != pid:
                continue
            for link in (entry / "fd").iterdir():
                target = os.readlink(link)
                if target.startswith("socket:["):
                    inodes.add(target[8:-1])
        except OSError:
            continue  # it ended, or it is not ours to read
    ports: set[int] = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        if inodes and os.path.exists(table):
            for line in Path(table).read_text().splitlines()[1:]:
                fields = line.split()
                if fields[3] == "0A" and fields[9] in inodes:  # 0A = LISTEN
                    ports.add(int(fields[1].rsplit(":", 1)[1], 16))
    return ports


def _windows_descendants(pid: int) -> list[int]:
    """Snapshot a process tree in leaf-first order with the Windows Toolhelp API."""
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessEntry))
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessEntry))
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        return []
    children: dict[int, list[int]] = {}
    try:
        entry = ProcessEntry()
        entry.dwSize = ctypes.sizeof(ProcessEntry)
        if kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
            while True:
                children.setdefault(int(entry.th32ParentProcessID), []).append(
                    int(entry.th32ProcessID)
                )
                if not kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                    break
    finally:
        kernel32.CloseHandle(snapshot)
    ordered: list[int] = []
    seen = {pid}

    def visit(parent: int) -> None:
        for child in children.get(parent, []):
            if child in seen:
                continue
            seen.add(child)
            # Windows keeps a dead parent's PID on its orphans. A "child" older
            # than the process now holding that PID belongs to someone else.
            born, parent_born = process_start_time(child), process_start_time(parent)
            if born is not None and parent_born is not None and born < parent_born:
                continue
            visit(child)
            ordered.append(child)

    visit(pid)
    return ordered


def _wait_gone(pid: int, timeout: float, started: float | None = None) -> bool:
    """Wait for ``pid`` to exit. With ``started``, a new process on a reused PID also counts as exited."""

    def gone() -> bool:
        current = process_start_time(pid)
        return current is None or (
            started is not None and abs(current - started) > 0.001
        )

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if gone():
            return True
        time.sleep(0.1)
    return gone()


def _windows_start_time(pid: int) -> float | None:
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(_QUERY_LIMITED, False, pid)
    if not handle:
        return None
    try:
        exit_code = wintypes.DWORD()
        if (
            not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            or exit_code.value != _STILL_ACTIVE
        ):
            return None
        created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
        if not kernel32.GetProcessTimes(
            handle, *(ctypes.byref(item) for item in (created, exited, kernel, user))
        ):
            return None
        ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
        return ticks / 10_000_000 - _FILETIME_UNIX_OFFSET
    finally:
        kernel32.CloseHandle(handle)


def _linux_start_time(pid: int) -> float | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        boot = next(
            line
            for line in Path("/proc/stat").read_text().splitlines()
            if line.startswith("btime ")
        )
    except (OSError, StopIteration):
        return None
    fields = stat.rsplit(")", 1)[1].split()
    if fields[0] == "Z":
        return None
    return int(boot.split()[1]) + int(fields[19]) / os.sysconf("SC_CLK_TCK")
