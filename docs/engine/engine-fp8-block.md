# FP8 Block128 Experts

An OpenAgent expert format with FP8 E4M3FN weights and one FP32 scale per 128x128 block. The numeric equations come from the [ONNX float8 specification](https://onnx.ai/onnx/technical/float8.html); no reference implementation was used, and the format makes no claim of byte compatibility with any checkpoint.

## Interface

- Dtype `fp8-e4m3-b128-f32`.
- Scalar reference: `fp8_block_expert.FP8BlockExpertBackend`, name `fp8-e4m3-b128-f32-reference`. It needs no Numba.
- Compiled: `native_fp8_block_expert.NativeFP8BlockExpertBackend`, name `fp8-e4m3-b128-f32-numba`, plus `scratch_bytes(hidden, intermediate)`.
- `fp8_block_expert` provides `matrix_payload_size(O, I)`, `payload_size(hidden_size, intermediate_size)`, `pack_matrix(matrix, *, scale_encoding="f32")` and `pack_expert(gate, up, down, *, scale_encoding="f32")`.

Neither module registers itself; registration, manifests and gateways belong to the integration layer. A separate OLMoE conversion and gateway path exists for this contract (see [engine-parity.md](engine-parity.md)). Only `f32` scales are accepted; UE8M0 and unknown encodings are rejected.

## Byte layout

A projection of shape `[O, I]` is `O*I` uint8 E4M3FN codes in C row-major order, immediately followed by little-endian binary32 scales in row-major order over the grid `[ceil(O/128), ceil(I/128)]`. There is no header, padding or padded edge block. Size is `O*I + 4*ceil(O/128)*ceil(I/128)`, and weight `[o, i]` uses scale `[o//128, i//128]`. An expert concatenates gate `[intermediate, hidden]`, up `[intermediate, hidden]` and down `[hidden, intermediate]`, each followed by its own scale grid. Dimensions and integrity metadata are external and mandatory.

## Numerics

E4M3FN has a sign bit (bit 7), four exponent bits with bias 7 (bits 6:3) and three fraction bits. Exponent zero decodes as `(-1)^s * f * 2^-9`; otherwise the value is `(-1)^s * (8+f) * 2^(e-10)`. Magnitude code 127 (either sign) is NaN, all other codes are finite, and the maximum is +/-448. Execution rejects NaN codes and non-finite scales, even on zero-weight routes. Scaled weights, products, reductions, activation and route accumulation use FP32 with fastmath off; non-finite intermediates raise `ArithmeticError`.

Packing needs finite real inputs representable in FP32. Each 128x128 block, clipped at the edges, gets scale `FP32(max(abs(block))/448)`, raised to the smallest FP32 subnormal if it would underflow; all-zero blocks get zero. Codes are the nearest finite level, ties to the even low significand bit, saturating at +/-448, with signed zero preserved. This quantisation policy is OpenAgent's own.

## Memory and failures

The compiled kernel reads codes and scales directly from a borrowed uint8 view and allocates no decoded matrices. Its explicit scratch is `4*intermediate` bytes, checked before the lease is taken. Inputs, outputs, routing metadata, compiler workspace and the borrowed payload are not counted. One expert lease is held at a time. Checksums are the store's responsibility.

If Numba is missing or disabled the backend reports unavailable and raises on execution; there is no Python fallback and no JIT disk cache. The reference backend never imports Numba. It reads scales with `struct.unpack_from("<f", ...)`, has the same scratch limit, and validates the whole payload before arithmetic. Both clear borrowed traceback frames before rethrowing outside the lease. Reference and compiled results are compared with a numerical tolerance, not byte equality, because transcendental functions can differ in the last FP32 bit. Packing allocates output-sized bytes plus bounded 128x128 scratch. No SIMD, speed or quality claim is made.

Tests: `tests/engine/test_fp8_block_expert.py`, `test_native_fp8_block_expert.py` and `test_fp8_block_olmoe.py`.
