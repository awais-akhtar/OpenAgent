# Native GLM5-next Text Subset

## Scope

A compiled C implementation of a bounded GLM5-next text architecture, written independently of GLM-DSA, Qwen and other families. It covers KDA, NoPE MLA/DSA with learned KPool compression, MHC residual streams, dense and routed/shared expert MLPs, final stream collapse and an optional LM head.

The implementation is not a serving engine for the full-size GLM-5.3-Flash. Production checkpoint geometry exceeds the native bounds below and is rejected. Vision, MTP, tokenisation, generation loops, accelerator kernels and quantisation are not implemented. Experts can be supplied by a `Glm5PublisherExperts` provider (`expert_provider=`) instead of being held resident. Local sharded loading uses the [native text checkpoint loader](engine-native-checkpoints.md).

## Interface

Public constructor:

```python
from openagent.adaptive_engine.families.glm.native_glm5_next import NativeGlm5NextTextDecoder

decoder = NativeGlm5NextTextDecoder(
    config, tensors, library="/absolute/path/to/compiled/library",
    max_tokens=256, max_bytes=512*1024*1024,
)
result = decoder.forward([[1, 2, 3]], use_cache=True)
```

The config input is an explicit `glm5_next_text` dictionary or an object whose
`to_dict()` returns that dictionary. `glm5_next` multimodal configs are NOT
unwrapped. Layer, MLP, and indexer schedules must already be explicit. Unknown
config extensions fail closed. The contract/buffer owner
`IndependentGlm5NextTextDecoder(config, tensors, *, max_tokens=256,
max_bytes=536870912)` is not a Python arithmetic fallback; its `forward` raises. The native class also takes `max_snapshots` (default 4, at most 64) and `expert_provider`.

`tensors` must be a text-only state_dict mapping of finite NumPy FP32 arrays
with exact shapes. Canonical names include `embed_tokens.weight`, `norm.weight`,
and `layers.N.*`; the layout is enumerated in `tensor_layout`. Bare names and
the explicit prefixes `model.`, `language_model.`, or `model.language_model.`
are normalized by this module, so the checkpoint loader need not rename them.
Duplicate normalized names, missing tensors, wrong dtype/shape, and extra
tensors (including vision weights) fail closed. The caller must supply the
text tensor subset and the explicit text config, not an entire multimodal map.

`lm_head.weight` is optional and NEVER manufactured from embedding weights.
Without it, `status()['output_scope']` is `text-hidden-only`, and the result
contains `last_hidden_state` and `position`, with no `logits` key. With a
supplied head it is `text-causal-lm-head`, and `logits` is present. A supplied
tied head must equal the embeddings. Head presence does not imply support for
vision, generation, or a full-size checkpoint.

## Supported Bounds

- Resident FP32; one unpadded batch row; nonempty integer token arrays.
- SiLU, NoPE (`qk_rope_head_dim=0`), equal MLA attention/KV head counts,
  no attention biases or dropout. Grouped expert routing is supported: expert
  count must divide evenly into groups, each group must contain at least two
  experts, and selected groups must contain enough experts for token top-k.
- Always-selected incomplete KPool tails. Complete pools are actually ranked
  and pruned when their count exceeds the selection budget.
- A shared DSA layer must immediately follow a full-indexer DSA layer;
  shared chains or intervening KDA layers are rejected.
- Both finite-negative safe forget-gate bounds and the unbounded softplus
  variant are supported. Routed weights may be normalized or unnormalized.
- At most 64 layers, hidden width 256, vocabulary 65536, eight MHC streams,
  64 Sinkhorn iterations, 32 convolution taps or pool positions. Scalar
  dimensions otherwise cap at 256, except index_topk (4096) and configured
  maximum positions (1048576). KDA projection width caps at 1024; expanded
  MLA width caps at 2048. Context capacity is separately bounded to 4096 and
  the configured maximum; the constructor defaults to 256.
- Positive numerical constants are bounded to [1e-12, 1e12]; a non-null safe
  bound is in [-1e12, -1e-12]. Finite input is not a promise of finite execution:
  overflow/non-finite state is rejected without committing the transaction.
- Unsupported masks, position overrides, outer configs, unknown config fields,
  alternate/quantized contracts, shapes, geometry, and selection-boundary ties
  fail closed. Ties wholly inside a selected set do not affect its mask/sum.

## Independent Equations

All matrices use output-row/input-column storage. For each token the C engine
owns a scratch arena and evaluates the entire layer stack before advancing to
the next token. This differs from the oracle's layer-major, chunk-parallel
evaluation. There is no copied chunk algorithm, generated translation, or
runtime call to Transformers, PyTorch, or another native family.

Let X contain R residual streams of width H. MHC computes z=RMS(flatten(X))
without a learned norm weight, then a learned linear map produces pre, post,
and residual logits. Learned scales and bases give
pre=sigmoid(z_pre*s_pre+b_pre)+hc_eps and
post=2*sigmoid(z_post*s_post+b_post). The residual matrix starts with row
softmax plus hc_eps, then column-normalizes once. The remaining iterations
alternate row and column normalization, each with hc_eps added to the divisor.
The sublayer input is sum_r(pre_r*X_r), followed by its learned RMS norm.
The new stream matrix is post[:,None]*sublayer + residual_matrix.T*X.
This operation is repeated for the feed-forward site. Embeddings initialize
every stream identically; final collapse is the unweighted stream mean followed
by learned RMS normalization.

For KDA, separate Q/K/V projections pass through causal depthwise convolution
and SiLU. Q and K are divided by sqrt(sum of squares + 1e-6); Q also has the
1/sqrt(head_dim) scale. Per-head memory S has [key_dim,value_dim] axes. For a
token, the row-wise decay and delta update are:

```text
rate = exp(A_log)
u = F_b(F_a(x)) + dt_bias
log_decay = lower_bound * sigmoid(rate*u)             # safe variant
log_decay = -rate * softplus(u)                        # unbounded variant
S_decayed = diag(exp(log_decay)) * S
delta = sigmoid(B*x) * (v - k.T*S_decayed)
S_new = S_decayed + k*delta.T
core = q.T*S_new
output = O * (weighted_RMS(core) * sigmoid(G_b(G_a(x))))
```

Depthwise history stores the raw projected Q/K/V channels, oldest to newest,
including the current token; convolution coefficients follow that same order.
The C engine uses the same recurrent equation for prefill and continuation.

For NoPE MLA, q=Q_b*RMS(Q_a*x), latent=RMS(KV_a*x), and KV_b expands latent
into each head's key/value pair. The full indexer independently forms
queries from the query residual, LayerNorm-normalized keys from x, per-head
weights from x, and per-channel compression logits from x. For each complete
pool and key channel, compression is a softmax-weighted average of that pool's
keys, using token gates plus learned within-pool positional biases. A pool's
score sums head_weight/sqrt(index_heads) times
ReLU(query_head dot pool_key/sqrt(index_dim)). The largest
index_topk/index_kpool complete pools are expanded into token positions;
the current visible incomplete pool is appended. A shared layer uses the
immediately preceding full layer's selection, not its own key scoring.
Attention uses softmax(q dot k/sqrt(qk_nope_head_dim)) over selected positions.

Dense/shared/routed MLPs clamp the gate only ABOVE swiglu_limit, clamp the up
projection on BOTH sides, then apply SiLU(gate)*up before the down projection.
Routing ranks sigmoid(router_logits)+correction_bias, but combines experts
using the original sigmoid scores, optionally normalized, and multiplied by
routed_scaling_factor. The shared expert MLP is added without a separate gate.
Each group's score is the sum of its two largest corrected expert scores.
The top `topk_group` groups restrict the subsequent expert top-k selection.
Group-boundary ties are rejected, just like expert-boundary ties; ties within
the two largest values of a group do not change its summed score.

## Cache transactions and memory

Python owns the frozen weight buffers, cache buffers, validation and commit. All model arithmetic runs in C. NumPy is used for allocation, copies and layout only. The caller builds the library; the module does not compile.

Each cache-using `forward` copies committed state into a candidate. Every native token step mutates only the candidate. Position and cache are published after the whole chunk, including hidden and head outputs, has succeeded. Any validation error, native status, allocation failure or later-token exception discards the candidate. `use_cache=False` starts from empty state and leaves committed state alone. Snapshots are detached copies. `reset` and `forward` are serialised with a re-entrant lock.

KDA caches hold convolution history and recurrent memory. DSA caches hold expanded KV and raw indexer keys and gates; complete pools are recomputed at each token. The design favours correctness; it is neither a compressed cache nor tuned for throughput. The memory budget counts owned weights, committed and candidate caches, the C workspace and transaction outputs.

The exported step function is a private candidate-state ABI, not an atomic cache API for external callers. The library reports ABI version 3 (`oa_glm5_next_version`), and the geometry is passed as 26 int32 values including group count and selected-group count. Libraries with another version are rejected before any step call. Non-finite selection scores, router logits, softmax inputs, RMS sums and SwiGLU projections are rejected rather than clamped.

## Provenance

Equations and tensor layout were taken from the Transformers 5.16.1 `glm5_next` configuration and modelling files, used as a black-box oracle. No oracle code is copied or translated.

- [Transformers model documentation](https://huggingface.co/docs/transformers/main/en/model_doc/glm5_next)
- [Kimi Linear / KDA paper](https://arxiv.org/html/2510.26692v1)
- [GLM-5.3-Flash documentation](https://docs.z.ai/guides/vlm/glm-5.3-flash)
- [Model card](https://huggingface.co/zai-org/GLM-5.3-Flash)

The KDA paper gives the channel-wise delta rule. GLM-specific gates, MHC layout, clamping and pooling follow the pinned Transformers version.

## Verification

`tests/engine/test_native_glm5_next.py` (26 tests) compiles the C file (MSVC `/W4 /WX /O2 /fp:precise` on Windows, C99 `-Wall -Wextra -Werror -O2` on POSIX) and compares it with Transformers 5.16.1 on PyTorch CPU. The POSIX build path has not been run. Cases: mixed dense/MoE and KDA/DSA schedules; prefill, arbitrary chunking and single-token decode; expanded KV, indexer, convolution and recurrent caches; several pool, head and stream geometries; logits from a supplied head; absent head; shared DSA; safe and softplus gates; normalised and unnormalised routing; bit-exact chunk invariance of the native path; snapshots and reset; rollback after a late-chunk failure; tie, non-finite, stale-ABI and invalid-geometry rejection; and grouped routing. NumPy, Torch and Python fallbacks are disabled during native execution.

Most comparisons use `atol=rtol=1e-5`. The unbounded-softplus, unnormalised-routing fixture uses `atol=4e-5, rtol=2e-5` against the oracle's chunk and recurrent paths. Measured maxima on the seven-token fixture (seed 91, partition 1,4,2):

| Comparison | Hidden states | Indexer keys/gates |
| --- | ---: | ---: |
| Native vs full oracle | 2.741814e-6 | 4.529953e-6 |
| Native vs chunk oracle | 2.127886e-5 | 2.574921e-5 |
| Native vs single-token oracle | 1.621246e-5 | 1.949072e-5 |
| Full vs chunk oracle | 1.853704e-5 | 2.121925e-5 |
| Chunk vs single-token oracle | 5.066395e-6 | 6.258488e-6 |

Native versus full-oracle logits differ by at most 2.842397e-6. A hook measured an RMS-normalisation gain of up to 284.3632 at layer two, which amplifies accumulation-order differences between the oracle's chunked and recurrent paths. The native engine is bit-identical across all chunk boundaries. These are fixture bounds, not guarantees for arbitrary weights or lengths. Selection ties are rejected, not hidden by tolerance.

```powershell
$env:PYTHONPATH='D:/openagent/.tmp-native-decoder-oracle;D:/openagent'
$env:GLM5_NEXT_CERTIFY='1'
$env:GLM5_NEXT_MEASURE='1' # optional numerical diagnostics
.accelerator-venv/Scripts/python.exe -m unittest discover -s tests/engine -p test_native_glm5_next.py -v
```

Without `GLM5_NEXT_CERTIFY=1`, a missing Torch or Transformers, an older Transformers or a missing compiler skips the test. With it, those conditions are errors.

## Limits

Batch one, unpadded, resident FP32 text. Not supported: disabled-tail KPool, masks, caller-supplied positions, chains of shared indexers, production-size geometry, vision, MTP, quantisation, accelerator kernels. Only Windows/MSVC CPU execution has been run.
