"""Best-effort release of model pages after a local request becomes idle."""

from __future__ import annotations

import ctypes
import math
import os
import sys
import threading
from typing import Any


def idle_trim_delay_seconds() -> float:
    """Return the warm-page grace period before an idle trim (default 60 s)."""
    try:
        value = float(os.environ.get("OPENAGENT_MODEL_IDLE_TRIM_SECONDS", "60"))
        if not math.isfinite(value):
            raise ValueError("idle trim delay must be finite")
        return max(0.0, min(3600.0, value))
    except (TypeError, ValueError):
        return 60.0


class IdleWorkingSetTrimmer:
    """Keep recent model pages warm, then trim only after all work is idle."""

    def __init__(self, delay_seconds: float | None = None, *, on_idle=None) -> None:
        if delay_seconds is None:
            self.delay_seconds = idle_trim_delay_seconds()
        else:
            delay = float(delay_seconds)
            if not math.isfinite(delay):
                raise ValueError("idle trim delay must be finite")
            self.delay_seconds = max(0.0, min(3600.0, delay))
        if on_idle is not None and not callable(on_idle):
            raise TypeError("on_idle must be callable")
        self._on_idle = on_idle
        self._lock = threading.RLock()
        self._active = 0
        self._timer: threading.Timer | None = None
        self._generation = 0
        self._last_result: dict[str, Any] = {
            "method": "not-run",
            "trimmed": False,
            "idle_delay_seconds": self.delay_seconds,
        }

    def begin(self) -> None:
        with self._lock:
            self._generation += 1
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._active += 1

    def end(self) -> dict[str, Any]:
        with self._lock:
            if self._active == 0:
                return {
                    "scheduled": False,
                    "idle_delay_seconds": self.delay_seconds,
                    "trimmed": False,
                }
            self._active -= 1
            if self._active == 0:
                self._generation += 1
                generation = self._generation
                if self._timer is not None:
                    self._timer.cancel()
                self._timer = threading.Timer(
                    self.delay_seconds, self._trim_if_idle, (generation,)
                )
                self._timer.daemon = True
                try:
                    self._timer.start()
                except RuntimeError as exc:
                    self._timer = None
                    self._last_result = {
                        "method": "timer-start-failed",
                        "trimmed": False,
                        "reason": str(exc)[:256],
                        "idle_delay_seconds": self.delay_seconds,
                    }
            return {
                "scheduled": self._timer is not None,
                "idle_delay_seconds": self.delay_seconds,
                "trimmed": False,
            }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._last_result,
                "idle_delay_seconds": self.delay_seconds,
                "active_requests": self._active,
                "trim_pending": self._timer is not None,
            }

    def _trim_if_idle(self, generation: int) -> None:
        with self._lock:
            if generation != self._generation or self._active:
                return
            self._timer = None
            cleanup = None
            if self._on_idle is not None:
                try:
                    cleanup = self._on_idle()
                except Exception as exc:
                    cleanup = {"status": "failed", "reason": str(exc)[:256]}
            try:
                self._last_result = trim_idle_model_pages()
            except Exception as exc:
                self._last_result = {
                    "method": "trim-failed",
                    "trimmed": False,
                    "reason": str(exc)[:256],
                }
            if cleanup is not None:
                self._last_result["idle_owner_cleanup"] = cleanup
            self._last_result["idle_delay_seconds"] = self.delay_seconds


def _windows_working_set_bytes() -> tuple[Any, int] | None:
    from ctypes import wintypes

    class ProcessMemoryCountersEx(ctypes.Structure):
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
            ("PrivateUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    get_current_process = kernel32.GetCurrentProcess
    get_current_process.argtypes = []
    get_current_process.restype = wintypes.HANDLE
    get_counters = psapi.GetProcessMemoryInfo
    get_counters.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCountersEx),
        wintypes.DWORD,
    ]
    get_counters.restype = wintypes.BOOL
    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    if not get_counters(get_current_process(), ctypes.byref(counters), counters.cb):
        return None
    return get_current_process(), int(counters.WorkingSetSize)


def trim_idle_model_pages() -> dict[str, Any]:
    """Trim pageable process memory without unloading a compiled model owner.

    Windows removes pages from this process's working set while leaving model
    mappings and compiled objects intact. The OS may retain clean file pages on
    its reclaimable standby list. This is best effort; active requests must not
    call it. Linux releases free allocator arenas where ``malloc_trim`` exists.
    """
    if sys.platform == "win32":
        try:
            before = _windows_working_set_bytes()
            if before is None:
                return {"method": "windows-empty-working-set", "trimmed": False}
            handle, bytes_before = before
            from ctypes import wintypes

            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            empty = psapi.EmptyWorkingSet
            empty.argtypes = [wintypes.HANDLE]
            empty.restype = wintypes.BOOL
            if not empty(handle):
                return {
                    "method": "windows-empty-working-set",
                    "trimmed": False,
                    "working_set_before_bytes": bytes_before,
                }
            after = _windows_working_set_bytes()
            bytes_after = after[1] if after is not None else None
            return {
                "method": "windows-empty-working-set",
                "trimmed": True,
                "working_set_before_bytes": bytes_before,
                "working_set_after_bytes": bytes_after,
                "working_set_released_bytes": (
                    max(0, bytes_before - bytes_after)
                    if bytes_after is not None
                    else None
                ),
            }
        except (AttributeError, OSError, TypeError, ValueError):
            return {"method": "windows-empty-working-set", "trimmed": False}
    if sys.platform.startswith("linux"):
        try:
            trim = ctypes.CDLL(None).malloc_trim
            trim.argtypes = [ctypes.c_size_t]
            trim.restype = ctypes.c_int
            released = bool(trim(0))
            return {"method": "linux-malloc-trim", "trimmed": released}
        except (AttributeError, OSError, TypeError, ValueError):
            pass
    return {"method": "unsupported", "trimmed": False}
