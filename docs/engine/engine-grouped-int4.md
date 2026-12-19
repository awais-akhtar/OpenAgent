# Grouped INT4 Experts

An OpenAgent expert format with two 4-bit weights per byte and one FP32 scale per group of `gs` weights along a row. The geometry follows the format metadata in [Colibri docs/FORMATS.md, ordinal 4](https://github.com/JustVugg/colibri/blob/ce370e87d7b623d7759b52ec2007d75fc5b0e87e/docs/FORMATS.md). Only that document was consulted; no reference code was inspected or copied. Matching geometry does not imply byte, quantiser, container or execution parity with Colibri.

## Layout

A `[rows, columns]` projection takes `rows*ceil(columns/2)` code bytes (even columns in the low nibble, odd columns in the high nibble) and `rows*ceil(columns/gs)` little-endian FP32 scales. `gs` is any positive group size, not necessarily 64 or a divisor of the row width. The last group in a row may be partial, groups may split a byte between nibbles, and an odd row width leaves a zero high padding nibble.

Codes are signed two's-complement nibbles in `[-8, 7]`, including -8. A weight is `FP32(code * FP32(scale))`, with the scale applied before the input multiplication. Any finite signed scale is accepted, including signed zero and subnormals. Non-finite scales and nonzero padding nibbles are rejected before any arithmetic, including on zero-weight routes. A finite scale whose codes overflow FP32 raises `ArithmeticError`; a maximal scale with zero codes is legal.

An expert stores the gate `[i, h]`, up `[i, h]` and down `[h, i]` code arrays, then the gate, up and down scale arrays, each in row/group order. There are no headers or alignment, so scales can be unaligned. All dimensions are positive, including 1 and odd values. Total size is

```text
2*i*ceil(h/2) + h*ceil(i/2) + 4*(2*i*ceil(h/gs) + h*ceil(i/gs))
```

The group size is external metadata. A wrong group size can give the same byte count and cannot be detected from the payload. Format identity, group size, model fingerprint and snapshot identity must be stored and checked by the runtime.

## Interface

- `grouped_int4_expert`: `DTYPE = "int4-grouped"`, `DEFAULT_GROUP_SIZE = 64`.
- `payload_size(h, i, *, group_size=64)` and `scratch_bytes(h, i, *, group_size=64)`.
- `pack_matrix(matrix, *, group_size=64, row_count=64)` returns `(packed_bytes, scales)`, where `scales` is a little-endian FP32 array of shape `[rows, ceil(columns/gs)]`.
- `pack_expert(gate, up, down, *, group_size=64)` returns the full expert bytes.
- `decode_expert(payload, h, i, *, group_size=64)` returns owned FP32 matrices (not kernel scratch).
- `GroupedInt4ExpertBackend(*, group_size=64, max_scratch_bytes=...)`, name `grouped-int4-reference`.
- `native_grouped_int4_expert.NativeGroupedInt4ExpertBackend`, same arguments, name `grouped-int4-numba`.
- `grouped_int4_conversion.convert_experts(experts, output, *, hidden_size, intermediate_size, group_size=64)` returns a `GroupedInt4ConversionResult` with the path, dimensions, group size, an immutable `ExpertRegion` mapping, dtype and `activation="swiglu"`. Regions have consecutive offsets, exact sizes and SHA-256 digests.

Conversion writes to a temporary file in the output directory, fsyncs it, and publishes it by exclusive hard link. Existing outputs are never overwritten, failures remove the temporary, and a filesystem without hard links raises `OSError`. Directory durability across a crash is not promised.

## Quantisation and memory

Each group scale is the group's max-abs divided by 7, as FP32. Codes are rounded to nearest, ties to even, into `[-7, 7]`. All-zero groups get scale 1; nonzero scales that underflow are raised to the smallest FP32 subnormal. Weights that would overflow on reconstruction are rejected. The quantiser never emits -8, but the decoder accepts it. Inputs must be finite and FP32-representable.

`pack_matrix` stages one row tile of values and codes at a time, in addition to normalising the source, the output bytes and the scale array. A source that is not already an array may be copied in full. `pack_expert` holds the three projections while joining; file conversion holds one packed expert at a time.

Both executors hold one expert lease and one `i`-value FP32 activation array (`4*i` bytes), independent of `gs` and expert count. They allocate no decoded weights or scales. The scalar backend uses bounded struct reads; the native backend reads scale bits directly, including unaligned fields. SwiGLU is evaluated stably, weights are scaled before reduction, and any overflow in intermediate or output values is an error. Borrowed traceback frames are detached before the mmap is released.

The native backend needs active Numba and does not fall back to the scalar one; if Numba is missing or disabled it reports unavailable and execution raises `RuntimeError`. It compiles with `nogil=True`, `fastmath=False`, `cache=False`. No SIMD, speed or quality claim is made.

## Runtime integration

Persisted model execution uses the group-64 contract: manifest identity, both CPU kernels, OLMoE conversion and the gateway (see [engine-parity.md](engine-parity.md)). The standalone API accepts other group sizes. Supporting them in persisted models would need schema identity, round-trip checks, backend dispatch and the group size in cache and snapshot identity. The group size must never be inferred from payload length or defaulted silently.

INT2, INT3 g64, E8 lattice and MXFP4 are separate components; FP8 block-128 is described in [engine-fp8-block.md](engine-fp8-block.md).

## Tests

```powershell
.venv/Scripts/python.exe -W error -m unittest tests.engine.test_grouped_int4_expert tests.engine.test_native_grouped_int4_expert -v
```

The tests use hand-built bytes and a vectorised oracle; all nibble values, signed, zero, subnormal and extreme scales; odd rows, partial groups, 65 and 129 dimensions and groups that split bytes; quantiser ties and subnormal error bounds; malformed sizes, padding and scales; validation before leases; overflow; random FP32 bit patterns; real buffered and mmap stores; atomic publication cleanup; subprocess runs with Numba missing or disabled; and inspection of the compiled signatures and LLVM allocations. Tolerances are `rtol=5e-5, atol=2e-7` against FP32 matrix reductions and `rtol=5e-6, atol=1e-9` between scalar and native. They do not promise bitwise equality.
