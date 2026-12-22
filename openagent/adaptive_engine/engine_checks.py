"""Small, dependency-free validation and file helpers shared by the engine.

This module must stay a leaf: it imports only the standard library (numpy is
imported lazily by the array helpers only). Nothing
here may import from ``openagent.adaptive_engine`` so every engine module,
including the isolated worker process, can import it without a cycle.
"""

from __future__ import annotations

import json
import operator
import os
import uuid
from typing import Any, Callable


def require_explicit_device(device: Any, message: str) -> None:
    """Reject anything but an explicit ``cuda``/``cuda:N``/``mps`` device name."""
    if type(device) is not str or (
        device not in ("cuda", "mps")
        and not (device.startswith("cuda:") and device[5:].isdigit())
    ):
        raise ValueError(message)


def admit_torch_device(torch, device: str, label: str = "") -> str:
    """Return the explicit canonical ``cuda:N``/``mps`` device or reject it.

    ``label`` names the caller in diagnostics (for example ``"GLM "``). The
    requested accelerator is never replaced by another device.
    """
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"requested {label}CUDA/HIP device unavailable")
        index = (
            int(device.split(":")[1]) if ":" in device else torch.cuda.current_device()
        )
        if index >= torch.cuda.device_count():
            raise ValueError(f"requested {label}device index unavailable")
        return "cuda:" + str(index)
    if not torch.backends.mps.is_available():
        raise RuntimeError(f"requested {label}Metal device unavailable")
    return device


def write_all(stream: Any, data: Any, *, chunk_bytes: int = 1024 * 1024) -> None:
    """Write a binary buffer completely, rejecting invalid or stalled progress."""
    if type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError("positive binary write chunk size required")
    view = memoryview(data).cast("B")
    while view:
        count = stream.write(view[:chunk_bytes])
        if type(count) is not int or not 0 < count <= min(len(view), chunk_bytes):
            raise OSError("binary stream made invalid write progress")
        view = view[count:]


def bounded_int(
    value: Any, name: str, *, minimum: int = 1, maximum: int | None = (1 << 32) - 1
) -> int:
    """Return ``value`` if it is exactly an ``int`` in ``[minimum, maximum]``.

    ``bool`` and ``int`` subclasses are rejected. ``maximum=None`` leaves the
    upper end open. Raises ``ValueError("invalid <name>")`` otherwise.
    """
    if (
        type(value) is not int
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f"invalid {name}")
    return value


def index_int(value: Any, low: int, high: int) -> int:
    """Return ``operator.index(value)`` (accepts numpy integers) within ``[low, high]``.

    Booleans are rejected explicitly.
    """
    if isinstance(value, bool):
        raise ValueError("boolean dimensions are not accepted")
    value = operator.index(value)
    if not low <= value <= high:
        raise ValueError("integer outside bounded contract")
    return value


def int_at_least(value: Any, name: str, *, minimum: int) -> int:
    """Return ``value`` if it is an ``int`` (not ``bool``) and at least ``minimum``."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


def all_finite(array: Any, chunk: int, *, bf16_bits: bool = False) -> bool:
    """Return True when every element is finite, scanning in buffered chunks.

    With ``bf16_bits`` the array holds raw bfloat16 words (``uint16``); a word
    is non-finite when all exponent bits are set.
    """
    import numpy as np

    if type(chunk) is not int or chunk <= 0:
        raise ValueError("positive finite-scan chunk size required")
    chunks = np.nditer(
        array,
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=["readonly"],
        order="C",
        buffersize=chunk,
    )
    if bf16_bits:
        return all(
            not np.any((part & np.uint16(0x7F80)) == np.uint16(0x7F80))
            for part in chunks
        )
    return all(np.isfinite(part).all() for part in chunks)


def require_finite(array: Any, message: str, chunk: int) -> None:
    """Raise ``ValueError(message)`` unless every element of ``array`` is finite."""
    if not all_finite(array, chunk):
        raise ValueError(message)


def env_positive_int(name: str, default: int) -> int:
    """Read a positive integer from the environment.

    An unset or blank variable yields ``default``; anything else that is not a
    positive integer raises ``ValueError``.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a positive integer") from None
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def release_library(handle) -> None:
    """Unload a ctypes library handle (``FreeLibrary`` on Windows, ``dlclose`` elsewhere)."""
    import _ctypes

    if os.name == "nt":
        _ctypes.FreeLibrary(handle)
    else:
        _ctypes.dlclose(handle)


def env_clamped_int(name: str, default: int, minimum: int, maximum: int) -> int:
    """Read an integer from the environment, falling back to ``default`` when
    unparsable, and clamp the result into ``[minimum, maximum]``."""
    try:
        parsed = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError, OverflowError):
        parsed = default
    return min(maximum, max(minimum, parsed))


def safe_path_component(value: Any) -> str:
    """Return a single safe path component (alphanumerics, ``.``, ``_``, ``-``)."""
    component = "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in str(value)
    )
    if component in {"", ".", ".."}:
        return "_" + component.replace(".", "_")
    return component


def open_nofollow_readonly(path: Any) -> int:
    """Open a file read-only without following a final symlink or blocking on a FIFO."""
    return os.open(
        path,
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0),
    )


def sync_directory(path: Any) -> None:
    """fsync a directory so a completed rename is durable (no-op on Windows)."""
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def atomic_write_json(
    path: Any,
    value: Any,
    *,
    pretty: bool = False,
    after_replace: Callable[[Any], None] | None = None,
    on_cleanup_failure: Callable[
        [BaseException, Callable[[], None], BaseException], None
    ]
    | None = None,
) -> None:
    """Write JSON to a unique sibling temporary file, fsync, then replace ``path``.

    ``pretty`` writes sorted, indented, NaN-rejecting JSON with a trailing
    newline; otherwise the compact ``json.dump`` form. ``after_replace`` is
    called with the parent directory after the replace (e.g. ``sync_directory``).
    On any failure the temporary file is removed; if removal itself fails,
    ``on_cleanup_failure(error, retry_cleanup, cleanup_error)`` is called when
    given, otherwise the cleanup error propagates.
    """
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            if pretty:
                stream.write(
                    json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
                )
            else:
                json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if after_replace is not None:
            after_replace(path.parent)
    except BaseException as error:
        try:
            temporary.unlink(missing_ok=True)
        except BaseException as cleanup:
            if on_cleanup_failure is None:
                error.add_note(f"atomic JSON staging cleanup failed: {cleanup}")
            else:
                try:
                    on_cleanup_failure(
                        error, lambda: temporary.unlink(missing_ok=True), cleanup
                    )
                except BaseException as reporting:
                    error.add_note(f"atomic JSON cleanup reporting failed: {reporting}")
        raise


def finite_float32(array: Any, message: str, chunk: int = 1 << 16) -> Any:
    """Return ``array`` as a contiguous float32 array; raise ``ValueError(message)`` if any element is non-finite."""
    import numpy as np

    result = np.ascontiguousarray(array, dtype=np.float32)
    require_finite(result, message, chunk)
    return result


def file_stat_stamp(info: Any) -> tuple:
    """Stable identity fields for descriptor/path race checks.

    Windows exposes ``st_ctime`` differently for path and descriptor stats;
    the explicit birth time is used where available so both forms compare equal.
    """
    changed = getattr(info, "st_birthtime_ns", info.st_ctime_ns)
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, changed)


def descriptor_stamp(file: Any) -> tuple:
    """``file_stat_stamp`` of an open file object's descriptor."""
    return file_stat_stamp(os.fstat(file.fileno()))


def canonical_json_text(
    value: Any,
    *,
    allow_nan: bool = False,
    sort_keys: bool = True,
    compact: bool = True,
    ensure_ascii: bool = True,
) -> str:
    """Deterministic JSON text; the one place hash/identity JSON is spelled.

    Defaults are the strict form (sorted keys, ``(",", ":")`` separators, NaN and
    Infinity rejected, ASCII only). ``compact=False`` keeps the ``json`` default
    ``(", ", ": ")`` separators. Every option is forwarded to ``json.dumps`` as
    is, so a call site reproduces its old bytes by naming its old arguments.
    """
    return json.dumps(
        value,
        sort_keys=sort_keys,
        separators=(",", ":") if compact else (", ", ": "),
        allow_nan=allow_nan,
        ensure_ascii=ensure_ascii,
    )


def canonical_json_bytes(
    value: Any,
    *,
    allow_nan: bool = False,
    sort_keys: bool = True,
    compact: bool = True,
    ensure_ascii: bool = True,
) -> bytes:
    """UTF-8 bytes of :func:`canonical_json_text` (pure ASCII unless ``ensure_ascii=False``)."""
    return canonical_json_text(
        value,
        allow_nan=allow_nan,
        sort_keys=sort_keys,
        compact=compact,
        ensure_ascii=ensure_ascii,
    ).encode("utf-8")


def unique_pairs_hook(message: str, *, with_key: bool = False) -> Callable:
    """``object_pairs_hook`` that rejects duplicate keys with ``ValueError(message)``.

    With ``with_key`` the offending key is appended to ``message``.
    """

    def pairs(items: Any) -> dict:
        result: dict = {}
        for key, value in items:
            if key in result:
                raise ValueError(message + key if with_key else message)
            result[key] = value
        return result

    return pairs


def _reject_json_constant(value: str) -> Any:
    raise ValueError(value)


def strict_json_loads(raw: Any, object_pairs_hook: Callable | None = None) -> Any:
    """``json.loads`` that raises ``ValueError(<constant>)`` on NaN/Infinity/-Infinity.

    ``object_pairs_hook`` is typically a :func:`unique_pairs_hook`.
    """
    return json.loads(
        raw, object_pairs_hook=object_pairs_hook, parse_constant=_reject_json_constant
    )


def float_ptr(array: Any, *, strict: bool = False) -> Any:
    """ctypes ``float*`` view of a NumPy array (None passes through only when ``strict``).

    ``strict`` additionally requires a C-contiguous float32 buffer.
    """
    import ctypes

    if strict:
        import numpy as np

        if array is None:
            return None
        if array.dtype != np.float32 or not array.flags.c_contiguous:
            raise ValueError("native arithmetic requires contiguous FP32 buffers")
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def lock_serialized(method: Callable) -> Callable:
    """Decorator: run an instance method while holding ``self._lock``."""
    from functools import wraps

    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return guarded
