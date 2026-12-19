# Native Mixtral Text Execution

`NativeMixtralDecoder` runs FP32 Mixtral text arithmetic in a caller-built
C library. Its regular checkpoint loader accepts resident FP32 weights. The
NVMe directory loader maps the exact fused FP32 SafeTensors weights from the
source files. Python validates inputs, owns buffers and commits staged KV state.
The implementation does not delegate model arithmetic to Transformers or the
existing NumPy decoder. The official model is used separately by the tests.

```mermaid
flowchart LR
    Shards[Local SafeTensors] --> Admission[Exact config and weight budget]
    Admission --> Embed[C embedding]
    Embed --> Attention[C RMSNorm, GQA and default RoPE]
    Attention --> Experts[C top-k routing and SwiGLU experts]
    Experts --> Head[C final RMSNorm and vocabulary head]
    Head --> Commit[Publish logits and staged KV]
    Commit --> Attention
```

## Configuration and loading

The admitted identity is `mixtral`, with SiLU experts and default RoPE. The
resident checkpoint API accepts complete fused expert banks or complete
per-expert checkpoint layouts; partially mixed layouts are rejected. The
NVMe directory API currently admits only complete fused FP32 expert banks.
Split experts, F16/BF16 and packed or quantized files are not mapped by that
API. Tied embeddings must agree
with any supplied output head. A sliding window must be at least two tokens.
Window-one execution is rejected because the pinned oracle disagrees between
full and cached inference at that boundary.

Build `openagent/adaptive_engine/families/mixtral/native_mixtral_decoder.c` as a shared library
using a compiler for the Python process architecture. The private ABI is version
1. Imports and loading never compile or download code.

```python
from openagent.adaptive_engine import load_native_text_decoder

decoder = load_native_text_decoder(
    "local-mixtral-checkpoint",
    model_type="mixtral",
    library="build/mixtral.dll",
    max_weight_bytes=24 * 1024**3,
    max_bytes=16 * 1024**3,
    context_tokens=512,
)
result = decoder.forward([1, 3, 5])
decoder.reset()
```

The UniversalEngine owner is narrower: it requires a local native library and
an NVMe-resident checkpoint admitted as native `F32`/`float32`. Supply the
library path through the route options; optional limits are `context_tokens`,
`max_weight_mib`, `runtime_mib` and `max_snapshots`. Defaults are a 2048-token
context (bounded by the checkpoint), 262144 MiB mapped-weight budget, 4096 MiB
runtime/cache budget and four snapshots. It reports `weight_storage` as
`nvme-mapped`; KV state, snapshots, outputs and decoder scratch still use RAM.
This path is not registered for the other publisher families.

These budgets are examples, not a promise that a particular checkpoint fits.
Geometry is bounded: hidden width at most 16384, head width at most 256 and, in these tests, context at most 65536 tokens (also bounded by `max_position_embeddings`). The weight-loading budget and decoder
transaction budget are separate, not a complete process-RSS bound. Weights,
old KV, staged KV, outputs and estimated C scratch are admitted before execution.

## State and verification

Forward calls stage KV and publish it only after all layers and the vocabulary
head succeed. Invalid tokens, changed cached batch sizes, numerical failure and
capacity violations leave committed position and KV unchanged. `cache_snapshot`
returns copies. Calls are serialized by a per-decoder lock.

Native normalization rejects FP32 square/reduction overflow rather than claiming
oracle parity for those extreme values. Routing cutoff ties reject because
vendor top-k tie ordering is unspecified. Masks, explicit positions, scaled
RoPE, quantized weights, streamed experts and training are not implemented.

The compiled tests use the pinned Transformers 5.16.1 oracle with seeded tiny
models. They compare full, incremental and chunked logits, cached state, fused
and split expert layouts, tied embeddings and failure rollback. The local-shard
test also loads the model through the public checkpoint API. Tolerance is
`atol=4e-6, rtol=5e-5`. The tests show CPU correctness on small models. They say nothing about production-scale quality, speed, accelerator execution or upstream ABI parity.
