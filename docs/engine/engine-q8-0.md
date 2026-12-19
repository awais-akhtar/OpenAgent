# Q8_0 Expert Format

Q8_0 stores each expert as blocks of 32 signed INT8 codes with one binary16 scale. It is an explicit payload choice: selecting a Q8_0 manifest opts in, and it does not replace the FP16, FP32, row-INT8 or row-INT4 defaults. The block metadata follows the declarations in [ggml-common.h](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h); the packer and kernels are independent.

## Block layout

A block is 34 bytes, little-endian: one binary16 scale, then 32 signed INT8 codes. The weight is `scale * code` in FP32. All codes, including -128, are valid. Scales may be negative or zero but must be finite. There are no reserved codes or in-block checksums.

An expert is gate `[intermediate, hidden]`, up `[intermediate, hidden]`, down `[hidden, intermediate]`, row-major, with no header, padding or row scales. Both dimensions must be positive multiples of 32. Expert size is `3 * hidden * intermediate / 32 * 34` bytes, which sparse manifests enforce. Dimensions are trusted metadata: a swap of equal-sized dimensions cannot be detected from the bytes. `DiskExpertStore` supplies per-region SHA-256 and immutable-file checks. Every scale is checked before arithmetic, also for zero-weight routes. Overflow raises `ArithmeticError` and malformed payloads raise `ValueError`.

## Backends

The default registry holds `Q8_0ExpertBackend` as `q8_0-numpy` (priority -11000, `q8_0` only). It uses NumPy FP32 operations and declares no compiled or SIMD capability. The optional compiled backend, `q8_0-numba`, is described in [engine-q8-0-native.md](engine-q8-0-native.md).

## Matrix converter

`q8_0_conversion.convert_experts` packs caller-supplied NumPy matrices. It does not read GGUF, SafeTensors or checkpoints.

```python
from openagent.adaptive_engine.experts.q8_0_conversion import convert_experts
from openagent.adaptive_engine.experts.expert_runtime import SparseExpertRuntime

manifest = convert_experts(
    {"0": (gate, up, down)}, "experts.q8",
    hidden_size=gate.shape[1], intermediate_size=gate.shape[0],
    model_id="my-model", architecture="my-adapter",
    fingerprint="caller-supplied-source-identity",
)
manifest.write("experts.q8.json")
size = manifest.layers[0].regions["0"].size
with SparseExpertRuntime(
    ".", manifest, capacity_bytes=size, preferred_kernel="q8_0-numpy",
) as runtime:
    output = runtime.execute("block.0", hidden_vector, [("0", 1.0)])
```

Manifest paths are relative to the container's parent directory, which is the runtime root. The converter handles one layer per call, writes consecutive expert regions with individual SHA-256 hashes, validates the manifest, and then publishes the container through a same-directory temporary file and a hard link. It refuses to overwrite and removes the temporary file on failure. Writing the manifest JSON is a separate call, so the two files are not published atomically. The identity metadata is supplied by the caller and is not authenticated.

The scale is `max|block| / 127` rounded to binary16; codes are rounded half to even and clipped to [-127, 127]. Zero blocks have zero scale and codes. A nonzero scale that rounds to zero is raised to the smallest binary16 subnormal. Scale overflow and non-finite or FP32-unrepresentable weights are rejected. Because clipping follows scale rounding, the error can exceed half a scale step.

## OLMoE integration

The SafeTensors packer and `openagent-olmoe pack` accept `--dtype q8_0`; row INT8 stays the default. The default output files are `openagent-experts.q8` and `openagent-experts.q8.manifest.json`.

```text
openagent-olmoe pack MODEL --dtype q8_0
openagent-olmoe generate MODEL MODEL/openagent-experts.q8.manifest.json "Hello" --kernel q8_0-numpy
openagent-olmoe generate MODEL MODEL/openagent-experts.q8.manifest.json "Hello" --kernel q8_0-numba
openagent-olmoe verify MODEL MODEL/openagent-experts.q8.manifest.json oracle.json --kernel q8_0-numba
```

Saved full-model state binds expert content hashes and sizes, dimensions, dtype, selected backend and dense-weight identity. Restoring across a different content, precision or backend is rejected before the KV state is touched. The native leased OLMoE segment executor has its own Q8_0 payload contract. The older callback-based segment snapshot bridge is INT8-only.

## Measurement

One local run used `allenai/OLMoE-1B-7B-0125-Instruct` at revision `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`. Conversion produced 1,024 experts in a 6,845,104,128-byte container and took 116.8 s. The `q8_0-numba` run passed the four-token oracle in 25.3 s including loading and JIT compilation. This is a single smoke result, not a benchmark or a statement about model quality. It was not repeated.

## Memory

`block_count` bounds each decoded block group to `32 * block_count` weights, so execution scratch is `O(32 * block_count + hidden + intermediate)` regardless of expert count or batch length. Caller inputs and outputs, routes, borrowed payload bytes and NumPy workspace are excluded. One expert lease is active at a time and no weights are cached. `DiskExpertStore` capacity bounds resident payloads; in mmap mode it does not bound virtual mappings or the page cache. `decode_expert` allocates full matrices and is a convenience function only.

## Tests

```text
.venv\Scripts\python.exe -W error -m unittest tests.engine.test_q8_0_expert tests.engine.test_q8_0_integration tests.engine.test_q8_0_olmoe -v
```

They cover hand-built codes and scales, a struct-based independent decoder, routed FP32 differentials, mmap lease cleanup, exact manifest sizes, converter failure cleanup, and buffered and mmap `DiskExpertStore` execution with a one-expert cache and eviction.

## Limits

No GGUF import, implicit padding, accelerator kernel, upstream quantiser comparison or full-model quality evaluation. The [row INT4 format](engine-packed-quantization.md) is a separate byte contract.
