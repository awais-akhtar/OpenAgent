# V4.1 index equation fixture

`NativeDeepSeekV41Index` is a local mathematical fixture in `openagent.adaptive_engine.families.deepseek.native_deepseek_v41_index`. The native C source is beside the family modules. The implementation is not a publisher indexer, checkpoint reader, decoder, or V4 alias. The wrapper loads only a caller-supplied local library with the expected private ABI version; it never builds or downloads one.

## Scoring

Inputs are contiguous finite FP32 arrays: query `[heads, width]`, keys `[rows, heads, width]`, and signed head weights `[heads]`. The wrapper admits rows 1–32, heads 1–8, and width 1–8. For each row and head it computes the query/key dot product, applies ReLU, multiplies by the signed weight, and sums across heads. Native accumulation uses FP64 and returns FP32 scores. This is the fixture's equation, not a claim of publisher numerical parity.

## Selection

The caller supplies a binary row admission mask and remains responsible for causal and compression visibility.

- Block mode ranks nonempty blocks by their maximum admitted row score, descending, with block ID as the tie breaker. Negative scores remain negative; empty blocks are not treated as zero.
- Candidate mode ranks admitted rows from the supplied candidate blocks by score, descending, with row ID as the tie breaker. Candidate order does not affect results.

The wrapper bounds iterable consumption, rejects invalid extents and IDs, and returns immutable tuples. It does not infer attention visibility or apply a publisher's separate selection cap.

## Native boundary

The private ABI exports `oa_v41_index_abi_version`, `oa_v41_index_score`, and `oa_v41_index_select`. Calls validate dimensions, extents, finite inputs, output capacity, alignment, and overlap conditions before writing outputs. The caller must provide truthful allocation extents and exclusive access. An ABI version check is not library authentication. Calls are serialized per wrapper instance, and close waits for active work while refusing reentrant close.

Run the focused test with:

```powershell
python -m pytest -q tests/engine/test_native_deepseek_v41_index.py
```

That test builds the C fixture with the platform compiler. Its result does not certify publisher compatibility, GPU execution, sanitizers, or hardware behavior.
