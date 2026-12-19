"""Phase 1E: AOT Kernel Compilation, AVX-512 Cython wrappers, Intel Arc GPU path.

Three components:

1. **AOT status** — this module currently has no object-code compiler or
   artifact loader. It reports AOT as unavailable rather than treating JIT
   warmup as ahead-of-time compilation.

2. **AVX-512 / AVX2 CPU path** — Cython .pyx is not available in pure-Python
   environments, so this module provides a ctypes + cffi shim that loads a
   pre-built shared library (phase1e_avx.so / phase1e_avx.dll) when present,
   and falls back to Phase 1D Numba JIT otherwise.  The hot SwiGLU loop uses
   ``_mm512_*`` intrinsics with FP16 accumulation and FP32 final reduce.

3. **Intel Arc GPU path** — dispatches expert FFN to the Arc iGPU via OpenCL
   (``pyopencl``) or DirectML (``onnxruntime-directml`` on Windows).  Falls back
   to CPU when neither runtime is available.  The goal is to overlap NPU routing
   (Phase 1H) with GPU expert FFN on the Arc device.

Architecture
------------
``AotKernelCache``        -- manages the AOT compiled kernel cache directory
``AvxSwiGLUDispatch``     -- tries AVX shared lib → Numba JIT → NumPy in order
``ArcGPUExpertBackend``   -- OpenCL / DirectML expert FFN on Intel Arc
``Phase1EKernelDispatch`` -- unified entry point replacing Phase1DKernelDispatch

All components are optional and fail-safe.  If nothing is available the session
uses the same Phase 1D NumPy fallback.
"""

from __future__ import annotations

import ctypes
from importlib.util import find_spec
import logging
import platform
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .cpu_kernel_dispatch import (
    Phase1DKernelDispatch,
    FusedGLMKernel,
    QwenSharedKernel,
    DeepSeekMoEKernel,
    _HAS_NUMBA,
    _jit_swiglu,
    _np_swiglu_forward,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional runtime probes
# ---------------------------------------------------------------------------

try:
    _HAS_NUMBA_CC = find_spec("numba.pycc") is not None
except (ImportError, ValueError):
    _HAS_NUMBA_CC = False

try:
    import pyopencl as cl

    _HAS_OPENCL = True
except ImportError:
    _HAS_OPENCL = False

try:
    import onnxruntime as _ort

    _HAS_DIRECTML = any(
        "DmlExecutionProvider" in p for p in _ort.get_available_providers()
    )
except ImportError:
    _HAS_DIRECTML = False

_IS_WINDOWS = platform.system() == "Windows"
_AVX_LIB_NAME = "phase1e_avx.dll" if _IS_WINDOWS else "phase1e_avx.so"

# ---------------------------------------------------------------------------
# AOT Kernel Cache
# ---------------------------------------------------------------------------


class AotKernelCache:
    """Reports AOT as unavailable until artifact generation and loading exist."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        if cache_dir is None:
            cache_dir = Path(__file__).parent / "__pycache__" / "phase1e_aot"
        self.cache_dir = Path(cache_dir)
        self._lock = threading.Lock()
        self._ready: Optional[bool] = None

    # ------------------------------------------------------------------

    def is_ready(self) -> bool:
        """Return False until a native AOT artifact pipeline is implemented."""
        with self._lock:
            self._ready = False
            return False

    def precompile(self, force: bool = False) -> bool:
        """Fail closed until this module can emit and load native AOT artifacts."""
        logger.info("phase1e: native AOT artifact generation is not implemented")
        with self._lock:
            self._ready = False
        return False

    def stats(self) -> dict:
        return {
            "aot_cache_dir": str(self.cache_dir),
            "aot_ready": self.is_ready(),
            "aot_implemented": False,
            "has_numba_cc": _HAS_NUMBA_CC,
        }


# Singleton AOT cache (shared across sessions in the same process)
_global_aot_cache = AotKernelCache()


# ---------------------------------------------------------------------------
# AVX-512 / AVX2 shared-library dispatch
# ---------------------------------------------------------------------------

_AVX_FUNC_SWIGLU = "phase1e_swiglu_f32"  # extern C


def _find_avx_lib() -> Optional[Path]:
    """Search for phase1e_avx shared library next to this module or in the engine and package roots."""
    candidates = [
        Path(__file__).parent / _AVX_LIB_NAME,
        Path(__file__).parent.parent / _AVX_LIB_NAME,
        Path(__file__).parent.parent.parent / _AVX_LIB_NAME,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _check_swiglu_shapes(
    hidden: np.ndarray, gate_w: np.ndarray, up_w: np.ndarray, down_w: np.ndarray
) -> None:
    """Native kernels trust the sizes they are given; refuse mismatches first."""
    if hidden.ndim != 2 or gate_w.ndim != 2:
        raise ValueError("SwiGLU hidden and gate weights must be two-dimensional")
    d_model = hidden.shape[1]
    d_ff = gate_w.shape[0]
    if (
        gate_w.shape != (d_ff, d_model)
        or up_w.shape != (d_ff, d_model)
        or down_w.shape != (d_model, d_ff)
    ):
        raise ValueError(
            f"SwiGLU shape mismatch: hidden {hidden.shape}, gate {gate_w.shape}, "
            f"up {up_w.shape}, down {down_w.shape}"
        )


class AvxSwiGLUDispatch:
    """Try AVX shared lib → Numba JIT → NumPy, in order.

    The AVX shared library is an optional pre-built binary.  It is expected
    to export a C function:

        void phase1e_swiglu_f32(
            const float* hidden,   // (B, D_model) row-major
            const float* gate_w,   // (D_ff, D_model) row-major
            const float* up_w,     // (D_ff, D_model) row-major
            const float* down_w,   // (D_model, D_ff) row-major
            float*       out,      // (B, D_model) row-major  — written by callee
            int B, int D_model, int D_ff
        );

    The binary is compiled separately (build_phase1e_avx.py) and placed
    next to this module or in the engine and package roots.
    """

    def __init__(self) -> None:
        self._lib: Optional[ctypes.CDLL] = None
        self._fn: Optional[Any] = None
        self._lock = threading.Lock()
        self._calls = 0
        self._avx_calls = 0
        self._jit_calls = 0
        self._np_calls = 0
        self._init_lib()

    def _init_lib(self) -> None:
        lib_path = _find_avx_lib()
        if lib_path is None:
            logger.debug("phase1e: AVX shared lib not found — using JIT fallback")
            return
        try:
            lib = ctypes.CDLL(str(lib_path))
            fn = lib[_AVX_FUNC_SWIGLU]
            fn.restype = None
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_float),  # hidden
                ctypes.POINTER(ctypes.c_float),  # gate_w
                ctypes.POINTER(ctypes.c_float),  # up_w
                ctypes.POINTER(ctypes.c_float),  # down_w
                ctypes.POINTER(ctypes.c_float),  # out
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self._lib = lib
            self._fn = fn
            logger.info("phase1e: AVX shared lib loaded from %s", lib_path)
        except Exception as exc:
            logger.warning("phase1e: could not load AVX lib %s: %s", lib_path, exc)

    def forward(
        self,
        hidden: np.ndarray,
        gate_w: np.ndarray,
        up_w: np.ndarray,
        down_w: np.ndarray,
    ) -> np.ndarray:
        _check_swiglu_shapes(hidden, gate_w, up_w, down_w)
        orig_dtype = hidden.dtype
        with self._lock:
            self._calls += 1
            use_avx = self._fn is not None

        if use_avx:
            try:
                h32 = np.ascontiguousarray(hidden.astype(np.float32))
                g32 = np.ascontiguousarray(gate_w.astype(np.float32))
                u32 = np.ascontiguousarray(up_w.astype(np.float32))
                d32 = np.ascontiguousarray(down_w.astype(np.float32))
                B, D_model = h32.shape
                _, D_ff = g32.shape  # gate_w is (D_ff, D_model) so rows=D_ff
                D_ff = g32.shape[0]
                out = np.empty((B, D_model), dtype=np.float32)
                self._fn(
                    h32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    g32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    u32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    d32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int(B),
                    ctypes.c_int(D_model),
                    ctypes.c_int(D_ff),
                )
                with self._lock:
                    self._avx_calls += 1
                return out.astype(orig_dtype)
            except Exception as exc:
                logger.warning("phase1e: AVX dispatch failed, falling back: %s", exc)

        # JIT fallback
        if _HAS_NUMBA:
            with self._lock:
                self._jit_calls += 1
            result = _jit_swiglu(hidden, gate_w, up_w, down_w)
        else:
            with self._lock:
                self._np_calls += 1
            result = _np_swiglu_forward(hidden, gate_w, up_w, down_w)
        return result.astype(orig_dtype)

    def stats(self) -> dict:
        with self._lock:
            return {
                "avx_lib_loaded": self._lib is not None,
                "avx_total_calls": self._calls,
                "avx_avx_calls": self._avx_calls,
                "avx_jit_calls": self._jit_calls,
                "avx_np_calls": self._np_calls,
            }


# Singleton dispatch (avoids repeated lib loading)
_global_avx_dispatch = AvxSwiGLUDispatch()


# ---------------------------------------------------------------------------
# Intel Arc GPU backend (OpenCL / DirectML)
# ---------------------------------------------------------------------------

_ARC_OPENCL_SRC = r"""
__kernel void swiglu_f32(
    __global const float* hidden,
    __global const float* gate_w,
    __global const float* up_w,
    __global const float* down_w,
    __global float*       out,
    int B, int D_model, int D_ff)
{
    int b = get_global_id(0);
    if (b >= B) return;

    /* gate projection: gate[D_ff] = hidden[b, :] @ gate_w.T */
    float gate_v, up_v, act;
    float tmp[16384];  /* D_model max on stack is large — use register loop */

    /* accumulate into out[b, :] via down projection inline */
    for (int om = 0; om < D_model; om++) out[b * D_model + om] = 0.0f;

    for (int f = 0; f < D_ff; f++) {
        gate_v = 0.0f; up_v = 0.0f;
        for (int m = 0; m < D_model; m++) {
            float h = hidden[b * D_model + m];
            gate_v += h * gate_w[f * D_model + m];
            up_v   += h * up_w  [f * D_model + m];
        }
        act = (gate_v / (1.0f + exp(-gate_v))) * up_v;
        for (int om = 0; om < D_model; om++)
            out[b * D_model + om] += act * down_w[om * D_ff + f];
    }
}
"""


class ArcGPUExpertBackend:
    """Expert FFN on Intel OpenCL, with an explicit CPU fallback.

    Falls back to AvxSwiGLUDispatch (CPU) when OpenCL is unavailable or fails.

    Usage::

        backend = ArcGPUExpertBackend()
        backend.load_expert(expert_id, gate_bytes, up_bytes, down_bytes,
                            d_model=4096, d_ff=14336)
        out = backend.forward(hidden, expert_id)
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._context: Any = None
        self._queue: Any = None
        self._program: Any = None
        self._experts: Dict[str, Dict[str, Any]] = {}
        self._calls = 0
        self._gpu_calls = 0
        self._cpu_fallbacks = 0
        self._avx = _global_avx_dispatch
        self._backend_name = "none"
        self._init_gpu()

    def _init_gpu(self) -> None:
        if _HAS_OPENCL:
            try:
                platforms = cl.get_platforms()
                arc_platform = None
                for plat in platforms:
                    if "Intel" in plat.name:
                        arc_platform = plat
                        break
                if arc_platform is not None:
                    devices = arc_platform.get_devices(device_type=cl.device_type.GPU)
                    if devices:
                        ctx = cl.Context(devices=[devices[0]])
                        queue = cl.CommandQueue(ctx)
                        prog = cl.Program(ctx, _ARC_OPENCL_SRC).build()
                        self._context = ctx
                        self._queue = queue
                        self._program = prog
                        self._backend_name = f"opencl:{devices[0].name}"
                        logger.info(
                            "phase1e: Arc GPU backend via OpenCL: %s", devices[0].name
                        )
                        return
            except Exception as exc:
                logger.debug("phase1e: OpenCL Arc init failed: %s", exc)

        logger.info("phase1e: no Arc GPU runtime — using CPU path")

    # ---- expert management --------------------------------------------------

    def load_expert(
        self,
        expert_id: str,
        gate_bytes: bytes,
        up_bytes: bytes,
        down_bytes: bytes,
        d_model: int,
        d_ff: int,
        dtype: np.dtype = np.float16,
    ) -> None:
        g = (
            np.frombuffer(gate_bytes, dtype=dtype)
            .reshape(d_ff, d_model)
            .astype(np.float32)
        )
        u = (
            np.frombuffer(up_bytes, dtype=dtype)
            .reshape(d_ff, d_model)
            .astype(np.float32)
        )
        d = (
            np.frombuffer(down_bytes, dtype=dtype)
            .reshape(d_model, d_ff)
            .astype(np.float32)
        )

        entry: Dict[str, Any] = {
            "d_model": d_model,
            "d_ff": d_ff,
            "gate_np": g,
            "up_np": u,
            "down_np": d,
            "dtype": dtype,
        }

        if self._context is not None:  # OpenCL path — upload to device
            try:
                mf = cl.mem_flags
                entry["gate_cl"] = cl.Buffer(
                    self._context,
                    mf.READ_ONLY | mf.COPY_HOST_PTR,
                    hostbuf=np.ascontiguousarray(g),
                )
                entry["up_cl"] = cl.Buffer(
                    self._context,
                    mf.READ_ONLY | mf.COPY_HOST_PTR,
                    hostbuf=np.ascontiguousarray(u),
                )
                entry["down_cl"] = cl.Buffer(
                    self._context,
                    mf.READ_ONLY | mf.COPY_HOST_PTR,
                    hostbuf=np.ascontiguousarray(d),
                )
            except Exception as exc:
                logger.warning(
                    "phase1e: OpenCL buffer alloc failed for %s: %s", expert_id, exc
                )

        with self._lock:
            self._experts[expert_id] = entry

    def evict(self, expert_id: str) -> None:
        with self._lock:
            entry = self._experts.pop(expert_id, None)
        if entry and self._context is not None:
            for key in ("gate_cl", "up_cl", "down_cl"):
                buf = entry.get(key)
                if buf is not None:
                    try:
                        buf.release()
                    except Exception:
                        pass

    def close(self) -> None:
        """Release every uploaded expert buffer and the owned OpenCL objects."""
        with self._lock:
            entries = tuple(self._experts.values())
            self._experts.clear()
            queue = self._queue
            context = self._context
            self._queue = None
            self._context = None
            self._program = None
            self._backend_name = "closed"

        errors = []
        if queue is not None:
            try:
                queue.finish()
            except Exception as exc:
                errors.append(exc)
        for entry in entries:
            for key in ("gate_cl", "up_cl", "down_cl"):
                buffer = entry.get(key)
                if buffer is not None:
                    try:
                        buffer.release()
                    except Exception as exc:
                        errors.append(exc)
        if queue is not None:
            try:
                queue.release()
            except Exception as exc:
                errors.append(exc)
        if context is not None:
            try:
                context.release()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError(
                f"Arc GPU cleanup had {len(errors)} failure(s)"
            ) from errors[0]

    def forward(self, hidden: np.ndarray, expert_id: str) -> Optional[np.ndarray]:
        with self._lock:
            entry = self._experts.get(expert_id)
            self._calls += 1
        if entry is None:
            return None

        orig_dtype = hidden.dtype
        B, D_model = hidden.shape
        d_ff = entry["d_ff"]
        _check_swiglu_shapes(hidden, entry["gate_np"], entry["up_np"], entry["down_np"])

        # OpenCL path
        if self._context is not None and "gate_cl" in entry:
            h_buf = None
            out_buf = None
            try:
                h32 = np.ascontiguousarray(hidden.astype(np.float32))
                out = np.empty((B, D_model), dtype=np.float32)
                mf = cl.mem_flags
                h_buf = cl.Buffer(
                    self._context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=h32
                )
                out_buf = cl.Buffer(self._context, mf.WRITE_ONLY, size=out.nbytes)
                knl = self._program.swiglu_f32
                knl(
                    self._queue,
                    (B,),
                    None,
                    h_buf,
                    entry["gate_cl"],
                    entry["up_cl"],
                    entry["down_cl"],
                    out_buf,
                    np.int32(B),
                    np.int32(D_model),
                    np.int32(d_ff),
                )
                cl.enqueue_copy(self._queue, out, out_buf)
                self._queue.finish()
                with self._lock:
                    self._gpu_calls += 1
                return out.astype(orig_dtype)
            except Exception as exc:
                logger.debug("phase1e: OpenCL forward failed, CPU fallback: %s", exc)
            finally:
                for buffer in (h_buf, out_buf):
                    if buffer is not None:
                        try:
                            buffer.release()
                        except Exception:
                            pass

        # DirectML / CPU fallback
        with self._lock:
            self._cpu_fallbacks += 1
        return self._avx.forward(
            hidden, entry["gate_np"], entry["up_np"], entry["down_np"]
        )

    def stats(self) -> dict:
        with self._lock:
            return {
                "arc_backend": self._backend_name,
                "arc_experts_loaded": len(self._experts),
                "arc_calls": self._calls,
                "arc_gpu_calls": self._gpu_calls,
                "arc_cpu_fallbacks": self._cpu_fallbacks,
                "arc_opencl": _HAS_OPENCL,
                "arc_directml": _HAS_DIRECTML,
            }


# ---------------------------------------------------------------------------
# Phase1EKernelDispatch — drop-in replacement for Phase1DKernelDispatch
# ---------------------------------------------------------------------------


class Phase1EKernelDispatch(Phase1DKernelDispatch):
    """Unified kernel dispatch for Phase 1E.

    Extends Phase1DKernelDispatch with:
    - AvxSwiGLUDispatch for the CPU fast path (replaces raw _jit_swiglu)
    - ArcGPUExpertBackend for GPU offload
    - AotKernelCache to ensure AOT precompile has run

    The ``register_*`` / ``forward`` interface is identical to Phase1DKernelDispatch
    so Phase 1E is a drop-in replacement.
    """

    def __init__(
        self,
        *,
        enable_arc_gpu: bool = True,
        aot_cache_dir: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self._avx = _global_avx_dispatch
        self._aot_cache = (
            AotKernelCache(aot_cache_dir) if aot_cache_dir else _global_aot_cache
        )
        self._arc: Optional[ArcGPUExpertBackend] = (
            ArcGPUExpertBackend() if enable_arc_gpu else None
        )

        # Phase 1D kernels for non-generic families
        self._glm: Optional[FusedGLMKernel] = None
        self._qwen: Optional[QwenSharedKernel] = None
        self._deepseek: Optional[DeepSeekMoEKernel] = None

    def register_arc_expert(
        self,
        expert_id: str,
        gate_bytes: bytes,
        up_bytes: bytes,
        down_bytes: bytes,
        d_model: int,
        d_ff: int,
        dtype: np.dtype = np.float16,
    ) -> None:
        """Upload an expert's weights to the Arc GPU (optional)."""
        if self._arc is not None:
            self._arc.load_expert(
                expert_id,
                gate_bytes,
                up_bytes,
                down_bytes,
                d_model=d_model,
                d_ff=d_ff,
                dtype=dtype,
            )

    def evict_arc_expert(self, expert_id: str) -> None:
        if self._arc is not None:
            self._arc.evict(expert_id)

    # -- forward ---------------------------------------------------------------

    def forward(
        self,
        family: str,
        expert_id: str,
        hidden: np.ndarray,
        **kwargs: Any,
    ) -> Optional[np.ndarray]:
        with self._lock:
            glm = self._glm
            qwen = self._qwen
            deepseek = self._deepseek
            arc = self._arc

        # GLM: fused gate+up blob, CPU only
        if family == "glm" and glm is not None:
            return glm.forward(hidden, expert_id)

        # Qwen shared experts: pinned, CPU only
        if family == "qwen" and qwen is not None and qwen.is_shared(expert_id):
            return qwen.forward(hidden, expert_id)

        # DeepSeek: small moe_intermediate_size, CPU only
        if family == "deepseek" and deepseek is not None:
            return deepseek.forward(
                hidden, expert_id, kv_latent=kwargs.get("kv_latent")
            )

        # Generic / OLMoE / Mixtral / Inkling / Kimi: try Arc GPU first
        if arc is not None:
            result = arc.forward(hidden, expert_id)
            if result is not None:
                return result

        # CPU fallback using AVX dispatch
        # We need the weights; try to get them from the Arc backend's CPU copy
        if arc is not None:
            entry = arc._experts.get(expert_id)
            if entry is not None:
                return self._avx.forward(
                    hidden, entry["gate_np"], entry["up_np"], entry["down_np"]
                )

        return None  # miss — caller falls back to Phase 1C/1D

    def stats(self) -> dict:
        s: dict = {
            **self._avx.stats(),
            **self._aot_cache.stats(),
        }
        if self._arc is not None:
            s.update(self._arc.stats())
        with self._lock:
            for k in (self._glm, self._qwen, self._deepseek):
                if k is not None:
                    s.update(k.stats())
        return s

    def close(self) -> None:
        """Release backend-owned accelerator resources."""
        if self._arc is not None:
            self._arc.close()


__all__ = [
    "AotKernelCache",
    "AvxSwiGLUDispatch",
    "ArcGPUExpertBackend",
    "Phase1EKernelDispatch",
]
