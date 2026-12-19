# V4.1 mHC equation fixture

`NativeDeepSeekV41MHC` is a bounded C equation fixture in `openagent.adaptive_engine.families.deepseek.native_deepseek_v41_mhc`. The implementation is not a checkpoint mapping, full V4.1 decoder, publisher implementation, or composition with the CED fixture. The wrapper requires a caller-built local library with the expected private ABI; it does not compile or download native code.

## State and timing

State carries the previous block's `A` coefficients across block depth. For the current block, `u = A_previous * X`; the current `B` and `C` coefficients form the residual update, then the new `A` becomes the delayed input for the next block. Rows are independent token positions. The caller supplies the initial `A`; no publisher boundary rule is assumed.

The predictor is fixture-specific: it normalizes each flattened row, applies the supplied projection and bias, maps `A` and `C` through sigmoid-based transforms, and derives `B` through exponentiation and row/column normalization sweeps. This does not establish a checkpoint-to-parameter mapping. The `run` path uses the supplied affine `F` projection. Attention, MoE, quantization, FP8, training, and fused GPU kernels are outside this fixture.

## Bounds and methods

Inputs are contiguous FP32. The wrapper bounds rows, streams, width, depth, chunks, vocabulary, and sweep count; validates finite values and extents; and checks overflow before writing. Commit operations accept explicit expected depth to reject stale calls. Snapshot, restore, and reset operate on fixture state; they are not portable checkpoint formats or branch identity checks.

The public wrapper methods are `mix`, `predict`, `commit`, `run`, `head`, `snapshot`, `restore`, `reset`, and `close`. Calls are serialized per instance. A close waits for other threads and rejects reentrant close. The native entry points use the private `pa_v41_mhc_` prefix and ABI version 1.

Run the focused test with:

```powershell
python -m pytest -q tests/engine/test_native_deepseek_v41_mhc.py
```

The test builds the native fixture with the platform C compiler. It does not certify checkpoint parity, GPU results, sanitizers, or accelerator behavior.
