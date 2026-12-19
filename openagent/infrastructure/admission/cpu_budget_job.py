"""Windows Job Object owner for a bounded local CPU acceptance run.

The job limits the combined committed memory of the smoke process and its
OpenVINO worker. A child waits on stdin until assignment succeeds, so no model
is loaded outside the job. The job handle remains owned until the child exits.
The Win32 job structures and calls live once, in ``process_control``.
"""

from __future__ import annotations

import ctypes
import os
import subprocess

from openagent.infrastructure import process_control


class CPUJobBudget:
    """Fail-closed owner for one Windows child and its descendant workers."""

    def __init__(self, limit_bytes: int) -> None:
        if os.name != "nt":
            raise RuntimeError(
                "bounded CPU acceptance currently requires Windows Job Objects"
            )
        if type(limit_bytes) is not int or limit_bytes <= 0:
            raise ValueError("job memory limit must be a positive integer")
        self.limit_bytes = limit_bytes
        # Both limits are set in one call: a job without its memory cap never exists.
        self._handle = process_control.new_kill_on_close_job(limit_bytes) or None
        if self._handle is None:
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, process: subprocess.Popen[str]) -> None:
        if self._handle is None:
            raise RuntimeError("CPU job budget is closed")
        if not process_control.assign_to_job(self._handle, process._handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def peak_bytes(self) -> int:
        if self._handle is None:
            raise RuntimeError("CPU job budget is closed")
        return process_control.job_peak_memory(self._handle)

    def close(self) -> None:
        if self._handle is not None:
            process_control.close_job(self._handle)
            self._handle = None

    def __enter__(self) -> "CPUJobBudget":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
