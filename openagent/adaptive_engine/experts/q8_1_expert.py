"""Q8_1 leased experts using the public 36-byte block field layout.

Layout source: ggml-org/ggml src/ggml-common.h (block_q8_1).
Packing and execution are independent; no upstream quantizer is used.
"""

import math
import struct

import numpy as np

from .expert_kernels import (
    KernelBackendInfo,
    KernelCapabilities,
    KernelEvidence,
    execute_single_token,
    pack_expert_matrices,
    _execute_direct_batch,
)
from .q8_0_expert import _positive, _shapes, quantized_blocks

DTYPE = "q8_1"
BLOCK_BYTES = 36
BLOCK_WIDTH = 32
_RECORD = struct.Struct("<ee32b")
_PACK_RECORD = np.dtype(
    [("scale", "<f2"), ("total", "<f2"), ("codes", "i1", (32,))], align=False
)


def payload_size(hidden_size, intermediate_size):
    _shapes(hidden_size, intermediate_size)
    return 3 * hidden_size * intermediate_size // BLOCK_WIDTH * BLOCK_BYTES


def pack_matrix(matrix, *, block_count=64):
    """Return bounded Q8_1 records using Q8_0 codes and half-rounded sums."""
    parts = []
    for scales, codes in quantized_blocks(matrix, "Q8_1", block_count=block_count):
        with np.errstate(over="ignore", invalid="ignore"):
            totals = (
                scales.astype(np.float32) * codes.astype(np.int32).sum(axis=1)
            ).astype("<f2")
        if not np.isfinite(totals).all():
            raise ValueError("Q8_1 sum exceeds binary16 range")
        records = np.empty(len(codes), dtype=_PACK_RECORD)
        records["scale"] = scales
        records["total"] = totals
        records["codes"] = codes
        parts.append(records.tobytes())
    return b"".join(parts)


def pack_expert(gate, up, down, *, block_count=64):
    return pack_expert_matrices(
        gate,
        up,
        down,
        shape_factory=_shapes,
        matrix_packer=pack_matrix,
        block_count=block_count,
    )


def decode_expert(payload, hidden_size, intermediate_size):
    """Explicit owned FP32 decode; execution does not allocate these matrices."""
    shapes = _shapes(hidden_size, intermediate_size)
    with memoryview(payload) as view:
        if not view.c_contiguous or view.nbytes != payload_size(
            hidden_size, intermediate_size
        ):
            raise ValueError("Q8_1 payload size or contiguity mismatch")
        offset = 0
        result = []
        for shape in shapes:
            matrix = np.empty(shape, np.float32)
            flat = matrix.reshape(-1)
            for first in range(0, flat.size, BLOCK_WIDTH):
                delta, total, *codes = _RECORD.unpack_from(view, offset)
                if not math.isfinite(delta) or not math.isfinite(total):
                    raise ValueError("Q8_1 metadata must be finite")
                flat[first : first + BLOCK_WIDTH] = (
                    np.asarray(codes, np.float32) * delta
                )
                offset += BLOCK_BYTES
            result.append(matrix)
    return tuple(result)


def _dot(payload, offset, vector, width):
    result = np.float32(0)
    for first in range(0, width, BLOCK_WIDTH):
        delta, _, *codes = _RECORD.unpack_from(payload, offset)
        for lane, code in enumerate(codes):
            weight = np.float32(delta * code)
            result = np.float32(result + np.float32(weight * vector[first + lane]))
        offset += BLOCK_BYTES
    return result


def _kernel(payload, vector, hidden, intermediate, coefficient, activation, output):
    for offset in range(0, payload.nbytes, BLOCK_BYTES):
        delta, total = struct.unpack_from("<ee", payload, offset)
        if not math.isfinite(delta) or not math.isfinite(total):
            return 1
    area = hidden * intermediate // BLOCK_WIDTH * BLOCK_BYTES
    stride = hidden // BLOCK_WIDTH * BLOCK_BYTES
    for row in range(intermediate):
        gate = _dot(payload, row * stride, vector, hidden)
        up = _dot(payload, area + row * stride, vector, hidden)
        if not math.isfinite(gate) or not math.isfinite(up):
            return 2
        exponential = math.exp(-abs(float(gate)))
        sigmoid = np.float32((1.0 if gate >= 0 else exponential) / (1.0 + exponential))
        activation[row] = np.float32(np.float32(gate * sigmoid) * up)
        if not math.isfinite(activation[row]):
            return 2
    stride = intermediate // BLOCK_WIDTH * BLOCK_BYTES
    for row in range(hidden):
        value = _dot(payload, 2 * area + row * stride, activation, intermediate)
        output[row] = np.float32(output[row] + np.float32(coefficient * value))
        if not math.isfinite(value) or not math.isfinite(output[row]):
            return 2
    return 0


class Q8_1ExpertBackend:
    """Direct-byte SwiGLU with one leased expert and one activation vector."""

    NAME = "q8_1-reference"

    def __init__(self, *, max_scratch_bytes=64 * 1024 * 1024):
        self.max_scratch_bytes = _positive(max_scratch_bytes, "max_scratch_bytes")

    def info(self):
        return KernelBackendInfo(
            name=self.NAME,
            provider="openagent",
            available=True,
            priority=-12000,
            capabilities=KernelCapabilities(frozenset({DTYPE}), True, True),
            evidence=(
                KernelEvidence("implementation", "Direct Q8_1 scalar reductions"),
            ),
        )

    def _check_available(self):
        if (
            type(self.max_scratch_bytes) is not int
            or self.max_scratch_bytes <= 0
            or BLOCK_WIDTH != 32
            or BLOCK_BYTES != 36
        ):
            raise RuntimeError("Q8_1 backend admission state is invalid")

    def _run_expert(self, payload, *arguments):
        return _kernel(payload, *arguments)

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
        self._check_available()
        length = payload_size(hidden_size, intermediate_size)
        if dtype != DTYPE:
            raise ValueError("unsupported Q8_1 dtype")
        if intermediate_size * 4 > self.max_scratch_bytes:
            raise MemoryError("Q8_1 activation exceeds scratch budget")
        return _execute_direct_batch(
            source,
            inputs,
            route_batch,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            payload_bytes=length,
            kernel=lambda payload, x, weight, activation, out: self._run_expert(
                payload, x, hidden_size, intermediate_size, weight, activation, out
            ),
            size_error="Q8_1 payload size mismatch",
            invalid={1: "Q8_1 metadata must be finite"},
            nonfinite="Q8_1 computation produced non-finite output",
            errstate={"over": "ignore", "invalid": "ignore"},
        )
