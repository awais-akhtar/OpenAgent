"""Direct-byte Q4_1 CPU reduction with optional Numba compilation.

No decoded weights, scale arrays, disk JIT cache or automatic registration.
The native backend is unavailable without active Numba; no silent fallback.
"""

import math

import numpy as np

from .expert_kernels import (
    KernelBackendInfo,
    KernelCapabilities,
    KernelEvidence,
    execute_single_token,
    _execute_direct_batch,
    _decode_binary16_le,
)
from .q4_1_expert import DTYPE, _positive, _shapes, payload_size


def _delta(raw, address):
    return _decode_binary16_le(raw, address)


def _projection(raw, address, vector, width):
    accumulator = np.float32(0)
    for block in range(width // 32):
        base = address + 20 * block
        delta = float(_delta(raw, base))
        offset = float(_delta(raw, base + 2))
        for lane in range(32):
            packed = int(raw[base + 4 + lane % 16])
            code = (packed & 15) if lane < 16 else (packed >> 4)
            weight = np.float32(code * delta + offset)
            column = block * 32 + lane
            accumulator = np.float32(accumulator + np.float32(weight * vector[column]))
    return accumulator


def _evaluate(raw, x, h, i, mix, activation, output):
    for address in range(0, len(raw), 20):
        if not math.isfinite(_delta(raw, address)) or not math.isfinite(
            _delta(raw, address + 2)
        ):
            return 1
    stride = h // 32 * 20
    extent = stride * i
    for neuron in range(i):
        gate = _projection(raw, neuron * stride, x, h)
        up = _projection(raw, extent + neuron * stride, x, h)
        if not math.isfinite(gate) or not math.isfinite(up):
            return 2
        decay = math.exp(-abs(float(gate)))
        sigmoid = np.float32((1 if gate >= 0 else decay) / (1 + decay))
        activation[neuron] = np.float32(np.float32(gate * sigmoid) * up)
        if not math.isfinite(activation[neuron]):
            return 2
    for neuron in range(h):
        value = _projection(raw, 2 * extent + neuron * (i // 32 * 20), activation, i)
        if not math.isfinite(value):
            return 2
        output[neuron] = np.float32(output[neuron] + np.float32(mix * value))
        if not math.isfinite(output[neuron]):
            return 2
    return 0


_compiled = False
_reason = ""
_compiled_evaluate = None
try:
    import numba

    if not numba.config.DISABLE_JIT:
        numba.extending.register_jitable(_decode_binary16_le)
        numba.extending.register_jitable(_delta)
        numba.extending.register_jitable(_projection)
        _compiled_evaluate = numba.njit(nogil=True, cache=False, fastmath=False)(
            _evaluate
        )
        _compiled = True
    else:
        _reason = "Numba JIT disabled"
except Exception as error:
    _reason = f"Numba unavailable ({type(error).__name__})"


def scratch_bytes(hidden_size, intermediate_size):
    _shapes(hidden_size, intermediate_size)
    return 4 * intermediate_size


class _DirectBackend:
    NAME = "q4_1-reference"
    compiled = False

    def __init__(self, *, max_scratch_bytes=64 * 1024 * 1024):
        self.max_scratch_bytes = _positive(max_scratch_bytes, "max_scratch_bytes")

    def info(self):
        return KernelBackendInfo(
            name=self.NAME,
            provider="numba" if self.compiled else "openagent",
            available=not self.compiled or _compiled,
            priority=100 if self.compiled else -12000,
            capabilities=KernelCapabilities(
                frozenset({DTYPE}), True, True, compiled=self.compiled and _compiled
            ),
            evidence=(KernelEvidence("implementation", "Direct-byte Q4_1 reductions"),),
            unavailable_reason=_reason if self.compiled and not _compiled else "",
        )

    def execute(
        self, source, inputs, routes, *, hidden_size, intermediate_size, dtype=DTYPE
    ):
        return execute_single_token(
            self,
            source,
            inputs,
            routes,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
        )

    def execute_batch(
        self,
        source,
        inputs,
        route_batch,
        *,
        hidden_size,
        intermediate_size,
        dtype=DTYPE,
    ):
        if self.compiled and not _compiled:
            raise RuntimeError(_reason or "Q4_1 JIT unavailable")
        required = scratch_bytes(hidden_size, intermediate_size)
        if required > self.max_scratch_bytes:
            raise MemoryError("Q4_1 activation scratch exceeds limit")
        if dtype != DTYPE:
            raise ValueError("unsupported Q4_1 dtype")
        evaluator = _compiled_evaluate if self.compiled else _evaluate
        return _execute_direct_batch(
            source,
            inputs,
            route_batch,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            payload_bytes=payload_size(hidden_size, intermediate_size),
            kernel=lambda raw, x, weight, activation, out: evaluator(
                raw, x, hidden_size, intermediate_size, weight, activation, out
            ),
            size_error="Q4_1 payload size mismatch",
            invalid={1: "Q4_1 metadata must be finite"},
            nonfinite="Q4_1 computation produced non-finite output",
            raw=True,
            errstate={"over": "ignore", "invalid": "ignore"},
        )


class NativeQ4_1ExpertBackend(_DirectBackend):
    """Explicitly selected compiled backend, unavailable without active Numba."""

    NAME = "q4_1-numba"
    compiled = True
