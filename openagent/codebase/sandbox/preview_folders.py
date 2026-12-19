"""Let the preview account list the folders above a project, and nothing more.

Build tools such as the one inside Vite read every folder above the project.
Each of those folders gets one entry for the preview account that allows listing
names and passing through. The entry is not inherited, so it grants nothing on
the files and subfolders inside; their contents stay as private as before.

The entry is written with ``SetFileSecurityW``, which changes only that folder.
The usual tools re-apply inheritance to everything below, which on a user profile
touches a very large number of files.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re

# FILE_LIST_DIRECTORY | FILE_READ_EA | FILE_TRAVERSE | FILE_READ_ATTRIBUTES | READ_CONTROL | SYNCHRONIZE
LIST_ONLY = 0x1200A9
_DACL = 0x4
_ACE = re.compile(r"\([^()]*\)")


def with_entry(sddl: str, sid: str) -> str:
    """``sddl`` (a DACL string) plus the list-only entry, ahead of any inherited entries."""
    entry = f"(A;;0x{LIST_ONLY:x};;;{sid})"
    if any(ace.casefold() == entry.casefold() for ace in _ACE.findall(sddl)):
        return sddl
    for match in _ACE.finditer(sddl):
        if "ID" in match.group(0).split(";")[1]:
            return sddl[: match.start()] + entry + sddl[match.start() :]
    return sddl + entry


def without_entry(sddl: str, sid: str) -> str:
    """``sddl`` without the explicit entries this module added for ``sid``."""
    entry = re.compile(
        rf"\(A;;(0x{LIST_ONLY:x}|0x{LIST_ONLY:X});;;{re.escape(sid)}\)", re.IGNORECASE
    )
    return entry.sub("", sddl)


def read_dacl(folder: Path) -> str:
    advapi32, kernel32 = _libraries()
    from ctypes import wintypes

    needed = wintypes.DWORD()
    advapi32.GetFileSecurityW(str(folder), _DACL, None, 0, ctypes.byref(needed))
    descriptor = ctypes.create_string_buffer(needed.value or 1)
    if not advapi32.GetFileSecurityW(
        str(folder), _DACL, descriptor, needed.value, ctypes.byref(needed)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    text = wintypes.LPWSTR()
    if not advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(
        descriptor, 1, _DACL, ctypes.byref(text), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return str(text.value)
    finally:
        kernel32.LocalFree(text)


def write_dacl(folder: Path, sddl: str) -> None:
    advapi32, kernel32 = _libraries()
    descriptor = ctypes.c_void_p()
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        sddl, 1, ctypes.byref(descriptor), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not advapi32.SetFileSecurityW(str(folder), _DACL, descriptor):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel32.LocalFree(descriptor)


def allow_listing(workspace: Path, sid: str) -> list[str]:
    """Add the entry to every folder above ``workspace`` the owner may change; returns those changed.

    Folders the owner cannot change (the drive root, ``C:\\Users``) are already
    readable by every account.
    """
    changed: list[str] = []
    try:
        for folder in Path(workspace).resolve().parents:
            if folder == folder.parent:
                break
            try:
                current = read_dacl(folder)
                updated = with_entry(current, sid)
                if updated != current:
                    write_dacl(folder, updated)
                    changed.append(str(folder))
            except PermissionError:
                continue
    except BaseException as error:
        # The caller only receives the changed list on success. Roll back
        # entries already granted if a later ACL operation fails.
        failed = revoke_listing(changed, sid)
        if failed:
            error.add_note(
                "preview folder listing rollback failed for: " + ", ".join(failed)
            )
        raise
    return changed


def revoke_listing(folders: list[str], sid: str) -> list[str]:
    """Remove the entry again; returns folders that could not be restored."""
    failed: list[str] = []
    for name in folders:
        folder = Path(name)
        if not folder.is_dir():
            continue
        try:
            current = read_dacl(folder)
            updated = without_entry(current, sid)
            if updated != current:
                write_dacl(folder, updated)
        except OSError:
            failed.append(name)
    return failed


def _libraries():
    if os.name != "nt":
        raise RuntimeError(
            "folder permissions of the preview account are a Windows facility"
        )
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32.GetFileSecurityW.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    )
    advapi32.GetFileSecurityW.restype = wintypes.BOOL
    advapi32.SetFileSecurityW.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.c_void_p,
    )
    advapi32.SetFileSecurityW.restype = wintypes.BOOL
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = (
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.LPWSTR),
        ctypes.c_void_p,
    )
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = (
        wintypes.BOOL
    )
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    )
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = (
        wintypes.BOOL
    )
    kernel32.LocalFree.argtypes = (ctypes.c_void_p,)
    return advapi32, kernel32
