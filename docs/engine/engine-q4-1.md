# Q4_1 Expert Format

Q4_1 is the affine variant of the 4-bit block format: each 32-weight block has a binary16 scale and a binary16 offset. The layout follows `block_q4_1` in [ggml-common.h](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h). The quantiser and kernels are independent, and no upstream byte parity is claimed.

## Block layout

A block is 20 bytes, little-endian: binary16 delta `d`, binary16 offset `m`, then 16 bytes of unsigned 4-bit codes. Low nibbles are lanes 0 to 15, high nibbles lanes 16 to 31. The weight is `d * q + m`. Negative and zero deltas and signed offsets are valid. NaN or infinity in either field is rejected, also for zero-weight routes. Q4_0 payloads cannot be read as Q4_1.

The expert layout, dimension rule (multiples of 32) and absence of headers are the same as in [Q4_0](engine-q4-0.md); payload size is `3 * h * i / 32 * 20`.

## Interface

| Module | Contents |
| --- | --- |
| `q4_1_expert` | `DTYPE = "q4_1"`, `BLOCK_WIDTH = 32`, `BLOCK_BYTES = 20`, `payload_size`, `pack_matrix`, `pack_expert`, `decode_expert`, `Q4_1ExpertBackend` (`q4_1-reference`) |
| `q4_1_conversion` | `convert_experts(...)`, `Q4_1ConversionResult` |
| `native_q4_1_expert` | `scratch_bytes`, `NativeQ4_1ExpertBackend` (`q4_1-numba`) |

The scalar backend is registered by default. The compiled backend requires active Numba, never falls back to Python, and is selected explicitly. Pack with `openagent-olmoe pack --dtype q4_1`, which writes `openagent-experts.q41` and `openagent-experts.q41.manifest.json`; run with `--kernel q4_1-reference` or `--kernel q4_1-numba`.

## Quantisation policy

The block minimum and `range / 15` are rounded to binary16. A nonzero delta that underflows is raised to the smallest binary16 subnormal. Codes are assigned against the stored (rounded) metadata, ties to even, clipped to [0, 15]. Constant blocks use `d = 0`. Metadata outside the binary16 range is rejected. `block_count` bounds conversion staging, not the returned payload.

## Execution

Kernels reduce packed bytes directly and allocate neither decoded weights nor scale arrays. Each block reads `d` and `m` once, then visits lanes 0 to 31 in column order with FP32 products and sums. Scratch is `4 * intermediate_size` bytes, checked before the lease is taken. One expert lease is held at a time. JIT uses `nogil`, no fastmath and no disk cache. Conversion publishes through a temporary file and an exclusive hard link, as for Q4_0.

## Tests

```text
.venv\Scripts\python.exe -W error -m unittest tests.engine.test_q4_1_expert tests.engine.test_q4_1_native tests.engine.test_q4_1_olmoe
```

The documented tests cover hand-built nibbles, signed binary16 boundaries, an exhaustive binary16 reader, the quantiser policy, bounded scratch, malformed metadata, buffered and mmap leases, atomic conversion and a disabled-JIT subprocess. Integration tests pack a synthetic SafeTensors checkpoint, compare model logits with independently decoded weights, load a gateway with compiled execution, and check CLI defaults. Compiled tests need active Numba. All fixtures are synthetic: no public-checkpoint quality, speed or upstream parity result is claimed.
