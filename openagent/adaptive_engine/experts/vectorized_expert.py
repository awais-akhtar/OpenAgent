"""Optional reassociated CPU expert kernels; register explicitly.

FP32 reductions may differ numerically from serial and NumPy reductions.
Only reassociation and contraction are enabled, never nnan/ninf or full
fastmath. Finite operands do not guarantee finite intermediates: the shared
output check remains mandatory. Payloads are borrowed within their leases.
"""

from __future__ import annotations

from ..experts import native_expert as _native
from .expert_kernels import (
    KernelBackendInfo,
    KernelCapabilities,
    KernelEvidence,
    SUPPORTED_PAYLOAD_DTYPES,
)


# Keep machine code inspectable: disk-loaded Numba specializations cannot
# reliably supply LLVM/assembly for an evidence audit.
_compiled_loop = (
    _native._numba.njit(nogil=True, fastmath={"reassoc", "contract"})(
        _native._expert_loop
    )
    if _native._numba is not None and not _native._unavailable
    else None
)
_unavailable = _native._unavailable


class VectorizedExpertBackend(_native.NativeExpertBackend):
    """Compiler-vectorizable FP32 reductions, with no resident weight cache.

    Numerical class: reassociated/contracted FP32, non-bit-exact relative to
    native serial or NumPy. Actual SIMD depends on target and specialization;
    no blanket SIMD capability is advertised. Float16 is promoted to FP32.
    """

    NAME = "vectorized-cpu-numba"
    NUMERICAL_CLASS = "reassociated-contracted-fp32-non-bit-exact"

    def info(self) -> KernelBackendInfo:
        available = _compiled_loop is not None
        return KernelBackendInfo(
            name=self.NAME,
            provider="numba",
            available=available,
            priority=100,
            capabilities=KernelCapabilities(
                SUPPORTED_PAYLOAD_DTYPES,
                batch_execution=True,
                deterministic=True,
                compiled=available,
                native_simd=False,
            ),
            evidence=(
                KernelEvidence(
                    "implementation",
                    "Lazy nopython CPU loop; only reassoc and contract; no disk cache",
                ),
                KernelEvidence("numerical-class", self.NUMERICAL_CLASS),
            )
            if available
            else (),
            unavailable_reason="" if available else _unavailable,
        )

    def execute_batch(
        self, source, inputs, route_batch, *, hidden_size, intermediate_size, dtype
    ):
        return _native._execute_batch(
            _compiled_loop,
            _unavailable,
            source,
            inputs,
            route_batch,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
        )


__all__ = ["VectorizedExpertBackend"]
