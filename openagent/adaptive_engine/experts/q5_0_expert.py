"""Independent Q5_0 byte contract, quantization and scalar expert execution.

Public field metadata: ggml-org/ggml src/ggml-common.h, block_q5_0.
No upstream quantizer or execution implementation is used.
"""

import math
from itertools import islice
import struct
import traceback

import numpy as np

from .expert_kernels import (
    ExpertPayloadSource,
    KernelBackendInfo,
    KernelCapabilities,
    KernelEvidence,
    execute_single_token,
    _finite_matrix,
    _lease,
    _validate_routes,
)

DTYPE = "q5_0"
BLOCK_WIDTH = 32
BLOCK_BYTES = 22
_BLOCK = struct.Struct("<eI16B")


def _positive(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _shapes(hidden_size, intermediate_size):
    h = _positive(hidden_size, "hidden_size")
    i = _positive(intermediate_size, "intermediate_size")
    if h % BLOCK_WIDTH or i % BLOCK_WIDTH:
        raise ValueError("Q5_0 row widths must be multiples of 32")
    return ((i, h), (i, h), (h, i))


def payload_size(hidden_size, intermediate_size):
    _shapes(hidden_size, intermediate_size)
    return hidden_size * intermediate_size * 3 // BLOCK_WIDTH * BLOCK_BYTES


def pack_matrix(matrix, *, block_count=64):
    """Positive max-abs/15 half delta; ties-even centered codes in [-16,15].

    Nonzero half underflow is floored to 2^-24. Zero blocks store zero delta
    and centered-zero codes. This policy is not upstream quantizer parity.
    """
    _positive(block_count, "block_count")
    weights = np.asarray(matrix)
    if weights.ndim != 2 or weights.dtype.kind not in "iuf":
        raise ValueError("weights must be real matrices")
    rows, width = weights.shape
    _positive(rows, "rows")
    _positive(width, "columns")
    if width % BLOCK_WIDTH:
        raise ValueError("Q5_0 row widths must be multiples of 32")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(weights, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("weights must be finite and representable as float32")

    # Each 32-value block is independent. Keep temporary arrays bounded by
    # block_count while vectorizing the scale, 5th-bit plane and packed nibbles.
    blocks = values.reshape(-1, BLOCK_WIDTH)
    blocks_per_chunk = max(1, block_count * max(1, width // BLOCK_WIDTH))
    result = bytearray(blocks.shape[0] * BLOCK_BYTES)
    output = np.frombuffer(result, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
    lane_weights = (1 << np.arange(8, dtype=np.uint16))[None, None, :]
    for start in range(0, blocks.shape[0], blocks_per_chunk):
        chunk = blocks[start : start + blocks_per_chunk]
        peak = np.max(np.abs(chunk), axis=1).astype(np.float64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            delta = (peak / 15.0).astype("<f2")
        if not np.isfinite(delta).all():
            raise ValueError("Q5_0 delta exceeds binary16 range")
        delta = delta.copy()
        delta[(peak > 0) & (delta == 0)] = np.float16(2**-24)
        denominator = delta.astype(np.float64)
        denominator[denominator == 0] = 1.0
        codes = (
            np.clip(
                np.rint(chunk.astype(np.float64) / denominator[:, None]), -16, 15
            ).astype(np.int16)
            + 16
        ).astype(np.uint8)

        high = codes >> 4
        high_bytes = np.sum(
            high.reshape(-1, 4, 8).astype(np.uint16) * lane_weights,
            axis=2,
            dtype=np.uint16,
        ).astype(np.uint8)
        nibbles = (codes[:, :16] & 15) | ((codes[:, 16:] & 15) << 4)
        target = output[start : start + len(chunk)]
        target[:, :2] = delta.view(np.uint8).reshape(-1, 2)
        target[:, 2:6] = high_bytes
        target[:, 6:] = nibbles
    return bytes(result)


def pack_expert(gate, up, down, *, block_count=64):
    matrices = tuple(np.asarray(matrix) for matrix in (gate, up, down))
    if matrices[0].ndim != 2:
        raise ValueError("gate must be a matrix")
    i, h = matrices[0].shape
    if tuple(matrix.shape for matrix in matrices) != _shapes(h, i):
        raise ValueError("expert projection shape mismatch")
    return b"".join(pack_matrix(matrix, block_count=block_count) for matrix in matrices)


def decode_expert(payload, hidden_size, intermediate_size):
    """Explicit full-weight decode. Owned matrices are not execution scratch."""
    shapes = _shapes(hidden_size, intermediate_size)
    with memoryview(payload) as view:
        if not view.c_contiguous or view.nbytes != payload_size(
            hidden_size, intermediate_size
        ):
            raise ValueError("Q5_0 payload must be contiguous with exact size")
        # Validate every block scale before allocating any decoded projection.
        # The format's signed FP16 scale is applied algebraically; packers emit
        # non-negative scales, but readers must preserve valid signed records.
        for address in range(0, view.nbytes, BLOCK_BYTES):
            delta = _BLOCK.unpack_from(view, address)[0]
            if not math.isfinite(delta):
                raise ValueError("Q5_0 deltas must be finite")
        output = []
        address = 0
        for shape in shapes:
            matrix = np.empty(shape, np.float32)
            flat = matrix.reshape(-1)
            for begin in range(0, flat.size, BLOCK_WIDTH):
                delta, high, *packed = _BLOCK.unpack_from(view, address)
                for lane in range(BLOCK_WIDTH):
                    low = (packed[lane] & 15) if lane < 16 else (packed[lane - 16] >> 4)
                    code = low + 16 * ((high >> lane) & 1) - 16
                    flat[begin + lane] = code * delta
                address += BLOCK_BYTES
            output.append(matrix)
    return tuple(output)


def _dot(payload, address, vector, columns):
    """Scalar direct-byte projection with one fixed-size unpacked block tuple."""
    total = np.float32(0)
    for start in range(0, columns, BLOCK_WIDTH):
        delta, high, *packed = _BLOCK.unpack_from(payload, address)
        for lane in range(BLOCK_WIDTH):
            nibble = (packed[lane] % 16) if lane < 16 else (packed[lane - 16] // 16)
            code = nibble + 16 * ((high >> lane) & 1) - 16
            weight = np.float32(code * delta)
            total = np.float32(total + np.float32(weight * vector[start + lane]))
        address += BLOCK_BYTES
    return total


def _scalar_expert(payload, vector, h, i, route_weight, activation, output):
    for address in range(0, payload.nbytes, BLOCK_BYTES):
        delta = struct.unpack_from("<e", payload, address)[0]
        if not math.isfinite(delta):
            return 1
    row_bytes = h // BLOCK_WIDTH * BLOCK_BYTES
    extent = row_bytes * i
    for row in range(i):
        gate = _dot(payload, row * row_bytes, vector, h)
        up = _dot(payload, extent + row * row_bytes, vector, h)
        if not math.isfinite(gate) or not math.isfinite(up):
            return 2
        if gate < 0:
            exponential = math.exp(float(gate))
            sigmoid = exponential / (1.0 + exponential)
        else:
            sigmoid = 1.0 / (1.0 + math.exp(-float(gate)))
        activation[row] = np.float32(np.float32(gate * np.float32(sigmoid)) * up)
        if not math.isfinite(activation[row]):
            return 2
    down_bytes = i // BLOCK_WIDTH * BLOCK_BYTES
    for row in range(h):
        down = _dot(payload, 2 * extent + row * down_bytes, activation, i)
        if not math.isfinite(down):
            return 2
        output[row] = np.float32(output[row] + np.float32(route_weight * down))
        if not math.isfinite(output[row]):
            return 2
    return 0


def scratch_bytes(hidden_size, intermediate_size):
    _shapes(hidden_size, intermediate_size)
    return intermediate_size * np.dtype(np.float32).itemsize


def _detach_borrowed_frames(error):
    queue = [error]
    visited = set()
    while queue:
        current = queue.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        queue.extend(
            item
            for item in (current.__cause__, current.__context__)
            if item is not None
        )
        traceback.clear_frames(current.__traceback__)
        current.__traceback__ = None
        current.__cause__ = None
        current.__context__ = None


class Q5_0ExpertBackend:
    """Explicit scalar baseline over leased bytes; no decoded weight arrays."""

    NAME = "q5_0-reference"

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
                KernelEvidence(
                    "implementation", "Independent Q5_0 scalar byte reductions"
                ),
            ),
        )

    def _check_available(self):
        if (
            type(self.max_scratch_bytes) is not int
            or self.max_scratch_bytes <= 0
            or BLOCK_WIDTH != 32
            or BLOCK_BYTES != 22
        ):
            raise RuntimeError("Q5_0 backend admission state is invalid")

    def _run_expert(self, payload, vector, h, i, weight, activation, output):
        return _scalar_expert(payload, vector, h, i, weight, activation, output)

    def execute(
        self, source, inputs, routes, *, hidden_size, intermediate_size, dtype=DTYPE
    ):
        self._check_available()
        _shapes(hidden_size, intermediate_size)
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
        size = payload_size(hidden_size, intermediate_size)
        needed = scratch_bytes(hidden_size, intermediate_size)
        if needed > self.max_scratch_bytes:
            raise MemoryError("Q5_0 activation scratch exceeds max_scratch_bytes")
        if dtype != DTYPE:
            raise ValueError("unsupported Q5_0 dtype")
        if not isinstance(source, ExpertPayloadSource):
            raise TypeError("source must implement acquire(key)")
        batch = np.ascontiguousarray(_finite_matrix(inputs, hidden_size))
        route_rows = list(islice(iter(route_batch), len(batch) + 1))
        if len(route_rows) != len(batch):
            raise ValueError("one route list required per input row")
        route_rows = [_validate_routes(row, "routes") for row in route_rows]
        for routes in route_rows:
            if any(weight > float(np.finfo(np.float32).max) for _, weight in routes):
                raise ValueError("route weights must be representable as float32")
        result = np.zeros_like(batch)
        if not len(batch):
            return result
        activation = np.empty(intermediate_size, np.float32)
        for row, routes in enumerate(route_rows):
            for key, weight in routes:
                failure = None
                with _lease(source, key) as payload:
                    if payload.nbytes != size:
                        raise ValueError("Q5_0 payload size mismatch")
                    try:
                        with np.errstate(over="ignore", invalid="ignore"):
                            status = self._run_expert(
                                payload,
                                batch[row],
                                hidden_size,
                                intermediate_size,
                                np.float32(weight),
                                activation,
                                result[row],
                            )
                    except BaseException as error:
                        _detach_borrowed_frames(error)
                        failure = error
                if failure is not None:
                    raise failure from None
                if status == 1:
                    raise ValueError("Q5_0 deltas must be finite")
                if status != 0:
                    raise ArithmeticError("Q5_0 computation produced non-finite output")
        return result
