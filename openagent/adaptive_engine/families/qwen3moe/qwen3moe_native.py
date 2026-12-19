"""ctypes binding for prebuilt Q4_K/Q6_K matvec kernels.

The C kernels release the GIL while they run, so rows are split across a
thread pool and computed in parallel. When the prebuilt library is unavailable,
`matvec` falls back to the NumPy dequantizers.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

from .qwen3moe_gguf import _ggml_type, dequantize

logger = logging.getLogger(__name__)

LIBRARY = Path(__file__).resolve().parents[2] / "native" / "qwen3moe_kernels.dll"

MOE_MAX_TASKS = 8
GGML_Q4_K = 12
GGML_Q6_K = 14
_TYPE_LIBRARY = {GGML_Q4_K: "q4k_matvec_rows", GGML_Q6_K: "q6k_matvec_rows"}
_SPLIT_MIN_ROWS = 128
_lock = threading.Lock()
_library: ctypes.CDLL | None = None
_load_attempted = False
_moe_lock = threading.Lock()
_moe_owners = 0
_pool = ThreadPoolExecutor(
    max_workers=max(1, min(16, os.cpu_count() or 1)), thread_name_prefix="qwen-matvec"
)


PF_AVX2_INSTRUCTIONS_AVAILABLE = 40


def cpu_has_avx2() -> bool:
    """Runtime check: the kernels are built with /arch:AVX2, so they must not load without it."""
    if os.name != "nt":
        return False
    try:
        return bool(
            ctypes.WinDLL("kernel32").IsProcessorFeaturePresent(
                PF_AVX2_INSTRUCTIONS_AVAILABLE
            )
        )
    except OSError:
        return False


def _load() -> ctypes.CDLL | None:
    global _library, _load_attempted
    with _lock:
        if _load_attempted:
            return _library
        _load_attempted = True
        if not cpu_has_avx2():
            logger.warning(
                "Qwen3-MoE native kernels need AVX2; using the NumPy fallback"
            )
            return None
        path = Path(
            os.environ.get("OPENAGENT_QWEN3MOE_KERNEL_LIBRARY", str(LIBRARY))
        ).expanduser()
        if not path.is_file():
            logger.warning("Qwen3-MoE prebuilt kernel library unavailable")
            return None
        try:
            library = ctypes.CDLL(str(path.resolve(strict=True)))
            for name in (
                *_TYPE_LIBRARY.values(),
                "moe_pool_init",
                "moe_pool_shutdown",
                "moe_layer",
            ):
                getattr(library, name)
        except (OSError, AttributeError) as error:
            logger.warning("Qwen3-MoE prebuilt kernel library unavailable: %s", error)
            return None
        for name in _TYPE_LIBRARY.values():
            function = getattr(library, name)
            function.restype = None
            function.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
        library.moe_pool_init.restype = ctypes.c_int
        library.moe_pool_init.argtypes = [ctypes.c_int]
        library.moe_pool_shutdown.restype = None
        library.moe_pool_shutdown.argtypes = []
        library.moe_layer.restype = ctypes.c_int
        library.moe_layer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        _library = library
        return _library


def native_available() -> bool:
    return _load() is not None


def _run_split(function, jobs) -> None:
    """Run *function* over each argument tuple on the pool and wait for every job.

    The jobs read and write buffers owned by the caller's frame, so none may
    still be running when this returns or raises; the first error is raised
    only after all submitted jobs have finished.
    """
    futures = []
    try:
        for arguments in jobs:
            futures.append(_pool.submit(function, *arguments))
    finally:
        wait(futures)
    for future in futures:
        future.result()


def q8_matvec(ggml_type: int, raw, rows: int, cols: int, x: np.ndarray) -> np.ndarray:
    """y = W x with int8-quantized activations (Q4_K or Q6_K weights), rows split across the pool."""
    library = _load()
    if library is None or ggml_type not in _TYPE_LIBRARY or cols > 8192:
        return matvec(ggml_type, raw, rows, cols, x)
    # The C kernel trusts these extents; reject a mismatch before it reads out of bounds.
    if cols % 256:
        raise ValueError("quantized rows must be a whole number of 256-value blocks")
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.shape != (cols,):
        raise ValueError("input vector length does not match the matrix")
    buffer = np.frombuffer(raw, dtype=np.uint8)
    if buffer.size != rows * (cols // 256) * _ggml_type(ggml_type)[2]:
        raise ValueError("quantized matrix has the wrong byte length")
    y = np.empty(rows, dtype=np.float32)
    function = library.q8_matvec_rows
    function.restype = None
    function.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    base, x_ptr, y_ptr = buffer.ctypes.data, x.ctypes.data, y.ctypes.data
    if rows < _SPLIT_MIN_ROWS:
        function(ggml_type, base, cols, 0, rows, x_ptr, y_ptr)
        return y
    workers = max(1, min(_pool._max_workers, rows // _SPLIT_MIN_ROWS))
    step = -(-rows // workers)
    _run_split(
        function,
        [
            (ggml_type, base, cols, start, min(rows, start + step), x_ptr, y_ptr)
            for start in range(0, rows, step)
        ],
    )
    return y


def file_backed_matvec(
    ggml_type: int,
    raw,
    rows: int,
    cols: int,
    x: np.ndarray,
    *,
    max_chunk_bytes: int = 4 << 20,
) -> np.ndarray:
    """Multiply a file-backed matrix without materializing its full FP32 form.

    Native Q4_K/Q6_K kernels can consume mapped bytes directly. The portable
    fallback decodes at most ``max_chunk_bytes`` of FP32 weights per chunk.
    """
    if type(rows) is not int or type(cols) is not int or rows <= 0 or cols <= 0:
        raise ValueError("matrix dimensions must be positive integers")
    if type(max_chunk_bytes) is not int or not 4 <= max_chunk_bytes <= (64 << 20):
        raise ValueError("file-backed matrix chunk budget is outside its bound")
    if cols > 8192:
        library = None
    else:
        library = _load()
    if library is not None and ggml_type in _TYPE_LIBRARY and cols % 256 == 0:
        return q8_matvec(ggml_type, raw, rows, cols, x)
    type_name, per_block, block_bytes = _ggml_type(ggml_type)
    del type_name
    if cols % per_block:
        raise ValueError(
            "file-backed matrix columns do not align to their quantization blocks"
        )
    if cols * np.dtype(np.float32).itemsize > max_chunk_bytes:
        raise MemoryError(
            "file-backed matrix chunk budget cannot hold one decoded FP32 row"
        )
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.shape != (cols,):
        raise ValueError("input vector length does not match the matrix")
    row_bytes = cols // per_block * block_bytes
    expected_bytes = rows * row_bytes
    if len(raw) != expected_bytes:
        raise ValueError("file-backed matrix has the wrong byte length")
    chunk_rows = max(1, max_chunk_bytes // max(row_bytes, cols * 4))
    output = np.empty(rows, dtype=np.float32)
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        raw_chunk = raw[start * row_bytes : stop * row_bytes]
        weights = dequantize(raw_chunk, ggml_type, (stop - start) * cols)
        output[start:stop] = weights.reshape(stop - start, cols) @ x
    return output


def matvec(
    ggml_type: int, raw, rows: int, cols: int, x: np.ndarray, *, split: bool = True
) -> np.ndarray:
    """y = W x, where W is `rows` x `cols` quantized row-major and x has `cols` values.

    Large matrices are split across the thread pool; pass split=False when the
    caller already runs several matvecs in parallel.
    """
    if cols % 256:
        raise ValueError("quantized rows must be a whole number of 256-value blocks")
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.shape != (cols,):
        raise ValueError("input vector length does not match the matrix")
    library = _load() if ggml_type in _TYPE_LIBRARY else None
    if library is None:
        weights = dequantize(raw, ggml_type, rows * cols).reshape(rows, cols)
        return weights @ x
    buffer = np.frombuffer(raw, dtype=np.uint8)
    if buffer.size != rows * (cols // 256) * (144 if ggml_type == GGML_Q4_K else 210):
        raise ValueError("quantized matrix has the wrong byte length")
    y = np.empty(rows, dtype=np.float32)
    function = getattr(library, _TYPE_LIBRARY[ggml_type])
    base = buffer.ctypes.data
    x_ptr = x.ctypes.data
    y_ptr = y.ctypes.data
    if not split or rows < _SPLIT_MIN_ROWS:
        function(base, cols, 0, rows, x_ptr, y_ptr)
        return y
    workers = max(1, min(_pool._max_workers, rows // _SPLIT_MIN_ROWS))
    step = -(-rows // workers)
    _run_split(
        function,
        [
            (base, cols, start, min(rows, start + step), x_ptr, y_ptr)
            for start in range(0, rows, step)
        ],
    )
    return y


def moe_pool_init(threads: int) -> bool:
    """Acquire one owner of the process-wide expert worker pool."""
    global _moe_owners
    if type(threads) is not int or threads <= 0:
        raise ValueError("positive native expert worker count required")
    library = _load()
    if library is None:
        return False
    with _moe_lock:
        if not _moe_owners and library.moe_pool_init(threads) <= 0:
            return False
        _moe_owners += 1
        return True


def moe_pool_shutdown() -> None:
    """Release one owner after all its expert calls have finished."""
    global _moe_owners
    library = _load()
    with _moe_lock:
        if library is None or not _moe_owners:
            return
        _moe_owners -= 1
        if not _moe_owners:
            library.moe_pool_shutdown()


def moe_layer_available() -> bool:
    library = _load()
    return library is not None and hasattr(library, "moe_layer")


def moe_layer(
    gate_ptrs,
    up_ptrs,
    down_ptrs,
    gate_type: int,
    up_type: int,
    down_type: int,
    n_embd: int,
    n_ff: int,
    weights: np.ndarray,
    h: np.ndarray,
    scratch: np.ndarray,
    ffn: np.ndarray,
    out: np.ndarray,
) -> None:
    """Fused routed-expert pass for one layer. Pointers are integer addresses of leased expert bytes."""
    library = _load()
    if library is None:
        raise RuntimeError("native MoE pass is unavailable")
    tasks = len(gate_ptrs)
    if (
        not 1 <= tasks <= MOE_MAX_TASKS
        or len(up_ptrs) != tasks
        or len(down_ptrs) != tasks
        or any(
            type(pointer) is not int or pointer <= 0
            for pointers in (gate_ptrs, up_ptrs, down_ptrs)
            for pointer in pointers
        )
    ):
        raise ValueError("matching nonempty leased expert pointer arrays required")
    if (
        type(n_embd) is not int
        or type(n_ff) is not int
        or not 0 < n_embd <= 4096
        or not 0 < n_ff <= 4096
        or n_embd % 256
        or n_ff % 256
    ):
        raise ValueError("invalid native expert dimensions")
    for array, size, writable in (
        (weights, tasks, False),
        (h, n_embd, False),
        (scratch, tasks * n_embd, True),
        (ffn, tasks * 2 * n_ff, True),
        (out, n_embd, True),
    ):
        if (
            not isinstance(array, np.ndarray)
            or array.dtype != np.float32
            or not array.flags.c_contiguous
            or not array.flags.aligned
            or array.size < size
            or (writable and not array.flags.writeable)
        ):
            raise ValueError(
                "native expert buffers require sufficient contiguous FP32 storage"
            )
    gate_array = (ctypes.c_void_p * tasks)(*gate_ptrs)
    up_array = (ctypes.c_void_p * tasks)(*up_ptrs)
    down_array = (ctypes.c_void_p * tasks)(*down_ptrs)
    with _moe_lock:
        if not _moe_owners:
            raise RuntimeError("native expert worker pool has no owner")
        status = library.moe_layer(
            ctypes.cast(gate_array, ctypes.c_void_p),
            ctypes.cast(up_array, ctypes.c_void_p),
            ctypes.cast(down_array, ctypes.c_void_p),
            gate_type,
            up_type,
            down_type,
            n_embd,
            n_ff,
            tasks,
            weights.ctypes.data,
            h.ctypes.data,
            scratch.ctypes.data,
            ffn.ctypes.data,
            out.ctypes.data,
        )
    if status != 0:
        raise RuntimeError("native MoE pass rejected its inputs")
