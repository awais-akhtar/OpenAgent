"""Fail-closed admission for model artifacts stored on local NVMe devices.

This checks the backing block device of an already-local model path. It does
not mean that inference uses no RAM: mapped pages and the active layer still
use OS-managed or process memory while they are consumed.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import sys
from typing import Any


class NVMeStorageError(ValueError):
    """The model path cannot be proven to reside on local NVMe storage."""


_NVME_NAMESPACE = re.compile(r"^nvme\d+n\d+$", re.IGNORECASE)
_NVME_CONTROLLER = re.compile(r"^nvme\d+$", re.IGNORECASE)
_WINDOWS_NVME_BUS_TYPE = 17
_WINDOWS_INVALID_HANDLE = ctypes.c_void_p(-1).value
_WINDOWS_IOCTL_VOLUME_GET_DISK_EXTENTS = 0x00560000
_WINDOWS_IOCTL_STORAGE_QUERY_PROPERTY = 0x002D1400
_FILE_BACKED_INFERENCE_FAMILIES = frozenset({"olmoe"})


def require_file_backed_inference(family: str) -> None:
    """Fail closed unless the family has a reviewed NVMe-backed owner.

    NVMe placement of source files is not sufficient: a loader that expands
    complete checkpoint tensors into ordinary arrays remains RAM-resident.
    Keep this allowlist synchronized with production owner registrations.
    """
    if type(family) is not str or not family:
        raise NVMeStorageError("exact model family is required for storage admission")
    if family not in _FILE_BACKED_INFERENCE_FAMILIES:
        raise NVMeStorageError(
            f"{family} inference is disabled: no reviewed file-backed weight owner is registered"
        )


def require_nvme_path(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Resolve and classify the filesystem device backing ``path``.

    Every physical extent must be NVMe. Network shares, unknown/virtual bus
    types, unsupported platforms and unresolved device stacks are rejected.
    """
    try:
        resolved = Path(path).expanduser().resolve(strict=True)
        info = resolved.stat()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise NVMeStorageError(
            "model storage path could not be resolved locally"
        ) from exc
    if not (resolved.is_file() or resolved.is_dir()):
        raise NVMeStorageError("model storage path is not a regular file or directory")

    if sys.platform == "win32":
        devices = _windows_nvme_devices(resolved)
        return {"platform": "windows", "path": str(resolved), "devices": devices}
    if sys.platform.startswith("linux"):
        devices = _linux_nvme_devices(info.st_dev)
        return {"platform": "linux", "path": str(resolved), "devices": devices}
    raise NVMeStorageError(
        "NVMe backing-device admission is unsupported on this platform"
    )


def _require_local_nvme_controller(node: Path) -> None:
    """Accept physical PCIe NVMe controllers; namespace names alone include fabrics."""
    controller = next(
        (parent for parent in node.parents if _NVME_CONTROLLER.fullmatch(parent.name)),
        None,
    )
    if controller is None:
        raise NVMeStorageError("model storage NVMe controller identity is unavailable")
    try:
        transport = (
            (controller / "transport").read_text(encoding="ascii").strip().lower()
        )
    except (OSError, UnicodeError) as exc:
        raise NVMeStorageError(
            "model storage NVMe transport could not be verified"
        ) from exc
    if transport != "pcie":
        raise NVMeStorageError(
            "model storage is not backed by a local PCIe NVMe controller"
        )


def _linux_nvme_devices(device_id: int) -> list[str]:
    sys_root = Path("/sys/dev/block")
    pending = [(os.major(device_id), os.minor(device_id))]
    visited: set[tuple[int, int]] = set()
    admitted: set[str] = set()
    while pending:
        major, minor = pending.pop()
        key = (major, minor)
        if key in visited:
            continue
        if len(visited) >= 64:
            raise NVMeStorageError("model storage device stack exceeds admission")
        visited.add(key)
        entry = sys_root / f"{major}:{minor}"
        try:
            node = entry.resolve(strict=True)
            node.relative_to(Path("/sys/devices").resolve(strict=True))
        except (OSError, RuntimeError, ValueError) as exc:
            raise NVMeStorageError(
                "model storage block-device identity is unavailable"
            ) from exc

        block_name = node.name
        if _NVME_NAMESPACE.fullmatch(block_name):
            _require_local_nvme_controller(node)
            admitted.add(block_name)
            continue

        slaves = node / "slaves"
        try:
            slave_nodes = tuple(slaves.iterdir()) if slaves.is_dir() else ()
        except OSError as exc:
            raise NVMeStorageError(
                "model storage device stack could not be inspected"
            ) from exc
        if slave_nodes:
            for slave in slave_nodes:
                try:
                    dev = (slave / "dev").read_text(encoding="ascii").strip()
                    slave_major, slave_minor = (
                        int(value) for value in dev.split(":", 1)
                    )
                except (OSError, UnicodeError, ValueError) as exc:
                    raise NVMeStorageError(
                        "model storage backing device could not be resolved"
                    ) from exc
                pending.append((slave_major, slave_minor))
            continue

        # A partition resolves below the namespace directory. Accept it only
        # when its ancestry names a concrete NVMe namespace.
        namespace = next(
            (part for part in reversed(node.parts) if _NVME_NAMESPACE.fullmatch(part)),
            None,
        )
        if namespace is None:
            raise NVMeStorageError(
                "model files are not backed by a proven NVMe namespace"
            )
        _require_local_nvme_controller(node)
        admitted.add(namespace)

    if not admitted:
        raise NVMeStorageError("model files are not backed by a proven NVMe namespace")
    return sorted(admitted)


def _windows_nvme_devices(path: Path) -> list[str]:
    if os.name != "nt":
        raise NVMeStorageError("Windows storage inspection is unavailable")

    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create_file.restype = wintypes.HANDLE
    device_io = kernel32.DeviceIoControl
    device_io.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    device_io.restype = wintypes.BOOL
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL
    get_volume_path = kernel32.GetVolumePathNameW
    get_volume_path.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    get_volume_path.restype = wintypes.BOOL
    get_volume_name = kernel32.GetVolumeNameForVolumeMountPointW
    get_volume_name.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    get_volume_name.restype = wintypes.BOOL

    def open_device(name: str):
        handle = create_file(name, 0, 0x1 | 0x2 | 0x4, None, 3, 0, None)
        if handle == _WINDOWS_INVALID_HANDLE:
            raise NVMeStorageError("Windows could not open the model storage device")
        return handle

    volume_path = ctypes.create_unicode_buffer(32768)
    if not get_volume_path(str(path), volume_path, len(volume_path)):
        raise NVMeStorageError("Windows could not resolve the model volume")
    volume_name = ctypes.create_unicode_buffer(32768)
    if not get_volume_name(volume_path.value, volume_name, len(volume_name)):
        raise NVMeStorageError("Windows could not identify the model volume")

    volume = open_device(volume_name.value.rstrip("\\"))
    disk_numbers: list[int] = []
    try:

        class DiskExtent(ctypes.Structure):
            _fields_ = [
                ("DiskNumber", wintypes.DWORD),
                ("StartingOffset", ctypes.c_longlong),
                ("ExtentLength", ctypes.c_longlong),
            ]

        class VolumeDiskExtents(ctypes.Structure):
            _fields_ = [
                ("NumberOfDiskExtents", wintypes.DWORD),
                ("Extents", DiskExtent * 1),
            ]

        output = ctypes.create_string_buffer(8192)
        returned = wintypes.DWORD()
        if not device_io(
            volume,
            _WINDOWS_IOCTL_VOLUME_GET_DISK_EXTENTS,
            None,
            0,
            output,
            len(output),
            ctypes.byref(returned),
            None,
        ):
            raise NVMeStorageError(
                "Windows could not resolve physical model-volume extents"
            )
        extent_offset = VolumeDiskExtents.Extents.offset
        extent_size = ctypes.sizeof(DiskExtent)
        if returned.value < extent_offset:
            raise NVMeStorageError("Windows returned incomplete model-volume extents")
        extents = ctypes.cast(
            ctypes.byref(output), ctypes.POINTER(VolumeDiskExtents)
        ).contents
        count = int(extents.NumberOfDiskExtents)
        if not 0 < count <= 256 or returned.value < extent_offset + count * extent_size:
            raise NVMeStorageError("Windows model-volume extent inventory is invalid")
        for index in range(count):
            offset = extent_offset + index * extent_size
            extent = ctypes.cast(
                ctypes.byref(output, offset), ctypes.POINTER(DiskExtent)
            ).contents
            disk_number = int(extent.DiskNumber)
            if disk_number not in disk_numbers:
                disk_numbers.append(disk_number)
    finally:
        close_handle(volume)

    devices: list[str] = []
    for disk_number in disk_numbers:
        physical = open_device(rf"\\.\PhysicalDrive{disk_number}")
        try:

            class StoragePropertyQuery(ctypes.Structure):
                _fields_ = [
                    ("PropertyId", wintypes.DWORD),
                    ("QueryType", wintypes.DWORD),
                    ("AdditionalParameters", ctypes.c_ubyte * 1),
                ]

            query = StoragePropertyQuery(0, 0, (ctypes.c_ubyte * 1)(0))
            output = ctypes.create_string_buffer(4096)
            returned = wintypes.DWORD()
            if not device_io(
                physical,
                _WINDOWS_IOCTL_STORAGE_QUERY_PROPERTY,
                ctypes.byref(query),
                ctypes.sizeof(query),
                output,
                len(output),
                ctypes.byref(returned),
                None,
            ):
                raise NVMeStorageError(
                    "Windows could not identify the physical model-storage bus"
                )
            # STORAGE_DEVICE_DESCRIPTOR.BusType is the DWORD at byte offset 28.
            if returned.value < 36:
                raise NVMeStorageError(
                    "Windows returned incomplete storage-device identity"
                )
            bus_type = int.from_bytes(output.raw[28:32], "little")
            if bus_type != _WINDOWS_NVME_BUS_TYPE:
                raise NVMeStorageError(
                    "model files are not backed exclusively by NVMe devices"
                )
            devices.append(f"PhysicalDrive{disk_number}:NVMe")
        finally:
            close_handle(physical)

    if not devices:
        raise NVMeStorageError(
            "Windows found no physical NVMe device for model storage"
        )
    return devices
