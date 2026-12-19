# Q5_0 Expert Format

Q5_0 stores 32 weights per block as 5-bit codes with one binary16 scale. The layout follows `block_q5_0` in [ggml-common.h](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h). Only the field declarations were consulted. The quantiser and kernels are independent, and no upstream byte parity is claimed.

## Block layout

A block is 22 bytes, little-endian.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 2 | binary16 delta `d` |
| 2 | 4 | `qh`: bit k is the fifth bit of lane k |
| 6 | 16 | `qs`: low nibbles are lanes 0 to 15, high nibbles lanes 16 to 31 |

For lane k, `q` is the low nibble plus 16 times the `qh` bit, so `q` is in 0..31, and the weight is `FP32(q - 16) * FP32(d)`. All codes are valid. Finite negative, zero, negative-zero and subnormal deltas are valid; NaN and infinity are not. Bytes are read explicitly, not through a native-endian struct.

Experts are gate `[i, h]`, up `[i, h]`, down `[h, i]`, row-major, with no header or padding. Both dimensions must be positive multiples of 32. Payload size is `3 * h * i / 32 * 22`. A swap of equal-sized dimensions, or a flipped fifth bit that leaves a legal code, cannot be detected from the bytes; the region SHA-256 in the manifest covers corruption.

## Interface

| Item | Value |
| --- | --- |
| `q5_0_expert` | `DTYPE = "q5_0"`, `BLOCK_WIDTH = 32`, `BLOCK_BYTES = 22`, `payload_size`, `pack_matrix`, `pack_expert`, `decode_expert`, `Q5_0ExpertBackend` (`q5_0-reference`) |
| `native_q5_0_expert` | `NativeQ5_0ExpertBackend` (`q5_0-numba`), `scratch_bytes(h, i)` = `4 * i` |
| `q5_0_conversion` | `convert_experts(experts, output, hidden_size=, intermediate_size=, block_count=64)` returning `Q5_0ConversionResult` (`path`, sizes, immutable `regions`, `dtype`, `activation = "swiglu"`) |

`block_count` is keyword-only. Conversion holds one packed expert while writing and publishes through a same-directory temporary file, fsync and an exclusive hard link. It refuses to overwrite and removes the temporary file on failure; filesystems without hard links raise `OSError`.

## Quantisation policy

The delta is `max|block| / 15` rounded to binary16, with a nonzero underflow raised to 2^-24. Codes are rounded half to even against the stored delta, clipped to [-16, 15] and biased by 16. Zero blocks store `d = 0` and `q = 16`. Input must be finite and FP32-representable; binary16 delta overflow is an error.

## Execution

The scalar and compiled routines are separate implementations of the byte contract and share only lease, input and route handling. Neither allocates decoded weights. Scratch is one FP32 vector of `i` values, checked before any lease. Every scale is validated before arithmetic, including for zero-weight routes. Non-finite intermediates raise `ArithmeticError`, and partial output is never returned. Borrowed buffer frames are dropped from exceptions before the lease is released.

The compiled backend needs active Numba and never falls back to Python. A missing Numba or `NUMBA_DISABLE_JIT=1` makes it unavailable and `execute` raises `RuntimeError`. It is compiled with `nogil`, `fastmath=False` and no disk cache.

## Use in the OLMoE runtime

Q5_0 is accepted by the manifest validator, the SafeTensors packer (`pack_matrix`, no appended row scales), the OLMoE decoder and `openagent-olmoe pack --dtype q5_0`. `q5_0-reference` is registered by default; `q5_0-numba` is selected with `--kernel` or by the gateway from the manifest. The packer's default files are `openagent-experts.q5` and `openagent-experts.q5.manifest.json`.

## Tests

```text
.venv\Scripts\python.exe -W error -m unittest tests.engine.test_q5_0_expert tests.engine.test_native_q5_0_expert tests.engine.test_q5_0_olmoe -v
```

An independent NumPy `unpackbits` bit-plane decoder is the oracle. The documented tests cover all 32 codes, every high-bit lane, extreme and subnormal deltas, exact quantiser bytes, chunk-independent conversion, malformed payloads, scratch and route limits, buffered and mmap leases, and the missing-Numba case in a subprocess. Tolerances are rtol 5e-5 / atol 2e-7 against decoded matrices, rtol 5e-6 / atol 1e-9 between scalar and compiled experts, and rtol 8e-5 / atol 8e-6 for model logits.

## Limits

The fixtures are synthetic. There is no GPU kernel, GGUF import, upstream quantiser comparison, or quality and speed measurement on a public checkpoint.
