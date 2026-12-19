# Q4_0 Expert Format

Q4_0 stores each MoE expert as 4-bit blocks with one binary16 scale per 32 weights. The layout follows the `block_q4_0` declaration in [ggml-common.h](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h). The quantizer and kernels are independent; no upstream code was used, and byte parity with an upstream quantizer is not claimed.

## Block layout

A block is 18 bytes, little-endian: one IEEE binary16 delta, then 16 bytes of unsigned nibbles. Low nibbles hold positions 0 to 15, high nibbles positions 16 to 31. The weight is `FP32(delta) * FP32(nibble - 8)`. All 16 nibble values are valid, including code -8. Negative, zero, negative-zero and subnormal deltas are accepted. NaN and infinite deltas are rejected before arithmetic, also for experts routed with zero weight.

An expert is the row-major concatenation of gate `[i, h]`, up `[i, h]` and down `[h, i]`, with no header, padding or alignment. Both dimensions must be positive multiples of 32. Payload size is `3 * h * i / 32 * 18` bytes. Shape, model identity and integrity are carried by the manifest, not the payload; this is not a GGUF parser.

## Interface

| Item | Value |
| --- | --- |
| `q4_0_expert` | `DTYPE = "q4_0"`, `BLOCK_WIDTH = 32`, `BLOCK_BYTES = 18`, `payload_size`, `pack_matrix`, `pack_expert`, `decode_expert`, `Q4_0ExpertBackend` |
| Scalar backend | `q4_0-reference`, reads packed bytes directly |
| Compiled backend | `native_q4_0_expert.NativeQ4_0ExpertBackend`, name `q4_0-numba`, requires active Numba |
| `q4_0_conversion` | `convert_experts(experts, output, hidden_size=, intermediate_size=, block_count=64)` returning `Q4_0ConversionResult` |

`decode_expert` allocates full FP32 matrices and is a convenience function, not the execution path. The converter result holds `path`, `hidden_size`, `intermediate_size`, `regions`, `dtype` and `activation`. Each region records a relative filename, byte offset, size and SHA-256. The output is written to a same-directory temporary file, fsynced, and published with an exclusive hard link, so an existing destination is never overwritten. On a filesystem without hard links the call raises `OSError`. Directory-entry durability after a crash is not guaranteed.

## Quantisation policy

The delta is `max|block| / 7`, rounded to binary16 (a nonzero delta that rounds to zero is raised to 2^-24). Codes are rounded half to even and clipped to [-8, 7]; zero blocks store a zero delta. Non-finite input, FP32 overflow and binary16 delta overflow raise errors. Packing runs in groups of `block_count` blocks with vectorised NumPy. A scalar reference of the same policy is tested for exact byte equality across group sizes.

## Execution

Both backends handle one token and one expert lease at a time and never decode weights into matrices. Explicit scratch is one FP32 activation vector of `4 * i` bytes (`scratch_bytes(h, i)`), checked against `max_scratch_bytes` before a lease is taken. Input normalisation may still allocate a contiguous FP32 batch.

The compiled backend has no Python fallback. If Numba is missing or `NUMBA_DISABLE_JIT=1`, it reports unavailable and `execute` raises `RuntimeError`. JIT is compiled with `fastmath=False` and no disk cache. After an exception, borrowed buffer frames are dropped before the lease is released so an mmap can close. No speed claim is made.

## Use in the OLMoE runtime

Q4_0 is accepted by the manifest validator, the SafeTensors packer, the OLMoE decoder, `openagent-olmoe pack --dtype q4_0` and the model gateway. `q4_0-reference` is registered by default; `q4_0-numba` is selected with `--kernel q4_0-numba` or automatically by the gateway from the manifest dtype. The packer writes `openagent-experts.q4` and `openagent-experts.q4.manifest.json`. Q4_0 artifacts are not interchangeable with Q8_0 or row-INT4 artifacts.

The gateway reads these environment variables:

```text
OPENAGENT_OLMOE_MODEL_DIR=<checkpoint directory>
OPENAGENT_OLMOE_MANIFEST=<Q4_0 manifest path>
OPENAGENT_OLMOE_IO_MODE=mmap
OPENAGENT_OLMOE_CONTEXT=16
OPENAGENT_OLMOE_EXPERT_CACHE_GB=0.001
```

## Tests and tolerances

```text
.venv\Scripts\python.exe -W error -m unittest tests.engine.test_q4_0_expert tests.engine.test_native_q4_0_expert tests.engine.test_q4_0_olmoe -v
```

The documented tests cover hand-built nibble bytes, all binary16 delta patterns, malformed sizes and shapes, non-finite values, overflow, scratch and route limits, converter hashes and cleanup, buffered and mmap leases, and disabled JIT. Model tests build a synthetic SafeTensors checkpoint, pack it, load it through the provider and compare logits with a directly constructed model.

| Comparison | rtol | atol |
| --- | --- | --- |
| Scalar vs compiled expert | 5e-6 | 1e-10 |
| Packed vs decoded NumPy expert | 5e-5 | 2e-7 |
| Model logits vs independently decoded weights | 8e-5 | 8e-6 |

The tolerances allow for different FP32 reduction orders and sigmoid rounding. Two identical compiled configurations are compared exactly; scalar and compiled results are not bitwise equal.

## Limits

These tests use synthetic fixtures. There is no GPU Q4_0 kernel, no GGUF import, no comparison with an upstream quantiser and no quality or speed measurement on a public checkpoint. K-quants, IQ formats, ternary formats and FP4 variants are not implemented by this module. Q4_1, Q5_0, Q5_1, Q8_0 and Q8_1 are separate formats with their own pages.
