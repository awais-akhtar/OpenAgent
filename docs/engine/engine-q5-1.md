# Q5_1 Expert Format

Q5_1 is the affine 5-bit block format: a binary16 scale, a binary16 minimum, and 5-bit codes for 32 weights. The layout follows `block_q5_1` in [ggml-common.h](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h) (mutable upstream reference; only field declarations were consulted). The quantiser and kernels are independent, and no upstream byte parity is claimed.

## Block layout

A block is 24 bytes, little-endian.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 2 | binary16 delta `d` |
| 2 | 2 | binary16 minimum `m` |
| 4 | 4 | `qh`: bit k is the fifth bit of lane k |
| 8 | 16 | `qs`: low nibbles lanes 0 to 15, high nibbles lanes 16 to 31 |

The code `q` is the lane's nibble plus 16 times its fifth bit, in 0..31. Decoding is `q * d + m`, computed in binary64 and rounded once to FP32. No centred bias is applied. Both metadata fields may be signed, subnormal or zero; NaN or infinity in either is rejected before arithmetic, including on zero-weight routes. Q5_0 bytes cannot be read as Q5_1.

Experts use the same gate / up / down layout and multiple-of-32 rule as [Q5_0](engine-q5-0.md). Payload size is `3 * h * i / 32 * 24`.

## Interface

| Item | Value |
| --- | --- |
| `q5_1_expert` | `DTYPE = "q5_1"`, `BLOCK_WIDTH = 32`, `BLOCK_BYTES = 24`, `payload_size`, `pack_matrix`, `pack_expert`, `decode_expert`, `Q5_1ExpertBackend` (`q5_1-reference`) |
| `native_q5_1_expert` | `NativeQ5_1ExpertBackend` (`q5_1-numba`), `scratch_bytes(h, i)` = `4 * i` |
| `q5_1_conversion` | `convert_experts(...)`, `Q5_1ConversionResult` |

`openagent-olmoe pack --dtype q5_1` writes `openagent-experts.q51` and `openagent-experts.q51.manifest.json`. The scalar backend is registered by default; the compiled one is selected with `--kernel q5_1-numba` or by the gateway from the manifest.

## Quantisation policy

`m = binary16(min(block))` and `d = binary16((max - min) / 31)`. For non-constant blocks a nonzero delta that rounds to zero is raised to 2^-24; codes are rounded half to even against the stored metadata and clipped to [0, 31]. Constant blocks have `d = 0`, all-zero codes and the constant stored in `m`. Differences are computed in binary64 so that finite FP32 endpoints cannot overflow. Non-finite input or binary16 overflow of either field is an error. Conversion publishes through a temporary file and an exclusive hard link.

## Execution

Scalar and compiled projections are dedicated affine routines that allocate no decoded weights or scale arrays. The compiled kernel reads `d` and `m` once per block and accumulates in FP32 in column order; SwiGLU is evaluated stably for both signs of the gate. Non-finite results raise `ArithmeticError`. The format shares only integer validation, borrowed-frame cleanup and binary16 field reading with the Q5_0 modules. Scratch is one FP32 vector of `i` values, and one expert lease is held at a time. The compiled backend requires active Numba and never falls back to Python (`RuntimeError` when unavailable); it uses `nogil`, `fastmath=False` and no disk cache.

## Tests

```text
.venv\Scripts\python.exe -W error -m unittest tests.engine.test_q5_1_expert tests.engine.test_native_q5_1_expert tests.engine.test_q5_1_olmoe -v
```

The documented tests cover all 32 codes, every fifth-bit lane, signed and subnormal metadata, exact quantiser bytes, constants, overflow, malformed payloads, scratch and route limits, buffered and mmap leases, converter hashes and cleanup, and disabled JIT. The oracle is a NumPy `unpackbits` decoder with binary64 affine reconstruction. Tolerances are rtol 5e-5 / atol 2e-7 against matrix reductions and rtol 5e-6 / atol 1e-9 between scalar and compiled backends.

## Limits

The fixtures are synthetic; there is no GPU kernel, GGUF import, upstream quantiser comparison or public-checkpoint quality and speed result. Other packed formats are described in [engine-parity.md](engine-parity.md) and [engine-packed-quantization.md](engine-packed-quantization.md).
