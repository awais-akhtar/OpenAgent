"""Let a low-integrity preview write in its project workspace.

``preview_launcher --confine-services`` runs a preview at low integrity, which
Windows refuses to let write anything not marked for it. The owner marks the
workspace, and only the workspace: the mark is inherited by what is inside it,
including files that were there before. It adds no access by itself; the folder's
permissions still decide who may write. No administrator rights are needed.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

# A mandatory label: low integrity and above may write; inherited by files and folders.
_LOW_LABEL = "S:(ML;OICI;NW;;;LW)"
_FILE_OBJECT, _LABEL_INFORMATION = 1, 0x10


def allow_low_writes(workspace: Path | str) -> None:
    """Mark ``workspace`` and its contents as writable at low integrity."""
    _set_label(workspace, _LOW_LABEL)


def remove_low_label(workspace: Path | str) -> None:
    """Take that mark off again."""
    _set_label(workspace, "S:")


def _set_label(workspace: Path | str, text: str) -> None:
    if os.name != "nt":
        raise RuntimeError("integrity labels are a Windows facility")
    from ctypes import wintypes

    folder = Path(workspace).resolve(strict=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.c_void_p
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(pointer),
        pointer,
    )
    advapi32.GetSecurityDescriptorSacl.argtypes = (
        pointer,
        ctypes.POINTER(wintypes.BOOL),
        ctypes.POINTER(pointer),
        ctypes.POINTER(wintypes.BOOL),
    )
    advapi32.SetNamedSecurityInfoW.argtypes = (
        wintypes.LPWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        pointer,
        pointer,
        pointer,
        pointer,
    )
    advapi32.SetNamedSecurityInfoW.restype = wintypes.DWORD
    kernel32.LocalFree.argtypes = (pointer,)
    descriptor, label = pointer(), pointer()
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        text, 1, ctypes.byref(descriptor), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        present, defaulted = wintypes.BOOL(), wintypes.BOOL()
        if not advapi32.GetSecurityDescriptorSacl(
            descriptor,
            ctypes.byref(present),
            ctypes.byref(label),
            ctypes.byref(defaulted),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        status = advapi32.SetNamedSecurityInfoW(
            str(folder), _FILE_OBJECT, _LABEL_INFORMATION, None, None, None, label
        )
        if status:
            raise ctypes.WinError(status)
    finally:
        kernel32.LocalFree(descriptor)
