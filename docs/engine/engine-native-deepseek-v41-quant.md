# Local V4.1 FP4 Codec

A standalone C codec for E2M1 values with E4M3 group scales, with a ctypes wrapper `NativeDeepSeekV41Quant` (`families/deepseek/native_deepseek_v41_quant.py`, C source `native_deepseek_v41_quant.c`, exported lazily from `openagent.adaptive_engine`). The implementation is not a decoder or checkpoint reader. Constructing it needs an explicit compiled library file; importing the class loads nothing.

## Basis

- [V4.1 report, section 2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4): main KV is E2M1 with one E4M3 scale per 16 channels, applied after RoPE, with no second global scale; the product maximum is 2688. This codec does no RMSNorm or RoPE.
- [OCP MX specification v1.0, sections 5.3.1 and 5.3.3](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf): E4M3 and E2M1 definitions, subnormals, FP4 ties-to-even and saturation.
- Tests use PyTorch's `float8_e4m3fn` conversion as an external E4M3 oracle. The E2M1 tests are analytical format fixtures; no external FP4 oracle was run.

The report does not fix published packing, scale choice, ties or fused-kernel arithmetic, so no checkpoint or kernel compatibility is claimed. It is neither MXFP4 (E8M0 scales, group 32) nor NVFP4 with a global scale.

## Format

Inputs are contiguous row-major FP32 with rows 1 to 32 and channels 16 to 512, divisible by 16. Groups do not cross rows. Each group is 9 bytes: a positive E4M3 scale byte, then eight bytes of E2M1 payload with the even channel in the low nibble and the odd channel in the high nibble. This serialisation is local.

E2M1 has sign bit 3, exponent bits 2..1 (bias 1) and fraction bit 0. Codes 0 to 7 are 0, 0.5, 1, 1.5, 2, 3, 4, 6, and code 8 is negative zero. E4M3 has sign bit 7, exponent bits 6..3 (bias 7) and fraction bits 2..0. Accepted scale codes are 0 to 126: non-negative finite values from the minimum subnormal 1/512 and minimum normal 1/64 up to 448. Negative scales, negative zero and NaN codes 127 and 255 are rejected.

`oa_v41_quant_encode` takes scale bytes from the caller, divides by the exact decoded scale in FP64, rounds to the nearest E2M1 value with ties to the even low significand bit, and saturates at magnitude 6. Underflow gives signed zero. NaN and infinite inputs are rejected even where saturation would apply, and a zero scale allows only signed-zero inputs.

`oa_v41_quant_scales` is a local optional policy: group max-abs divided by 6 in FP64, rounded to the nearest finite positive E4M3 (ties to even), saturating at 448; a nonzero group whose scale rounds to zero uses 1/512, and an all-zero group uses zero. Clipping can occur, and inputs above 2688 saturate. Decoding multiplies the exact scale by the E2M1 value; these products are exact in FP32.

## ABI and wrapper

`oa_v41_quant_abi_version()` returns 1 and is checked before binding; a missing or different value rejects construction and releases the handle. Signatures (authoritative in the C source):

```text
scales(x, float_count, rows, channels, scales, scale_count, budget_bytes)
encode(x, float_count, scales, scale_count, rows, channels,
       packed_output, packed_byte_count, budget_bytes)
decode(packed, packed_byte_count, rows, channels,
       float_output, float_count, budget_bytes)
```

Symbols use the prefix `oa_v41_quant_`; dimensions are `uint32_t`, lengths and budget `size_t`. Counts must equal the geometry. Status 1: invalid geometry, count, null pointer, alignment or address extent. 2: insufficient staging budget. 3: non-finite input or invalid scale/value combination. Checks run in that order. Logical staging budgets are `group_count` bytes for scales, `9*group_count` for encode and `4*element_count` for decode, with no heap allocation and fixed stack arrays of 1024, 9216 and 65,536 bytes. All output is staged before publication, so a failure leaves outputs unchanged, and inputs may alias outputs. Callers guarantee truthful extents, float alignment and exclusive access.

The wrapper resolves the library path strictly (an existing regular local file; UNC and network paths and bare search names are refused) and never compiles or falls back. This does not sandbox or authenticate the library. A `weakref.finalize` callback frees the handle once (FreeLibrary on Windows, dlclose on POSIX), and `close()` is idempotent. Bool arguments are rejected, iterables are consumed at most `count+1` items, and buffer extents are checked before copying. Calls and close share a lock; a close from another thread waits, and a re-entrant close from an input iterator is refused. Raw function pointers retained by callers are not protected.

## Tests

```powershell
.accelerator-venv/Scripts/python.exe tests/engine/test_native_deepseek_v41_quant.py -v
```

The tests compile the C source (MSVC `/W4 /WX /O2` or C99 `-Wall -Wextra -Werror -O2`). The Torch oracle is optional in the base suite and skips with an explicit reason if Torch is absent; a skip is not parity evidence. Fixtures cover all 16 FP4 codes, signed zeros, subnormals, every FP4 midpoint and its neighbours, saturation, all 127 accepted scales, E4M3 midpoints against PyTorch, maximum geometry, row-chunk equality, re-encoding with explicit scales, wrapper validation, aliasing, alignment and address overflow, exact counts and budgets, canaries, late rollback, handle release on close and collection, and bounded iterables. The POSIX `dlclose` path has not been exercised. Not covered: decoder logits, GPU equivalence, checkpoint acceptance, cache integration, the publisher's scale policy and sanitisers.
