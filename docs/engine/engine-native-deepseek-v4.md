# Native DeepSeek V4: Bounded Resident FP32 Replay

An original NumPy decoder and an original C decoder for a deliberately small subset of DeepSeek V4. All native model arithmetic is in one C file. There is no Transformers adapter, no identity alias and no Python arithmetic fallback. This implementation is not support for production-size V4. Both classes are exported from `openagent.adaptive_engine`. The `deepseek_v4` identity is not accepted by `load_native_text_decoder` (see [engine-native-checkpoints.md](engine-native-checkpoints.md)), so tensors are passed to the constructors directly.

## Constructors and identities

```python
from openagent.adaptive_engine.families.deepseek.independent_deepseek_v4 import IndependentDeepseekV4Decoder
from openagent.adaptive_engine.families.deepseek.native_deepseek_v4 import NativeDeepseekV4Decoder

python_decoder = IndependentDeepseekV4Decoder(
    config, tensors, max_context=128, max_bytes=512*1024*1024)
native_decoder = NativeDeepseekV4Decoder(
    config, tensors, library=compiled_library_path,
    max_context=128, max_bytes=512*1024*1024)
result = native_decoder.forward([[2, 3, 4]])  # logits shape [1, 3, vocab]
```

`config` is a mapping or an object with `to_dict()`. Floating tensors must already be FP32 with the exact manifest shapes; no F16/BF16 cast or quantisation happens. CPU Torch tensors are accepted without importing Torch. Weights are copied into immutable byte-backed arrays. `layer_spec()` defines every accepted layer tensor name and shape; extra, missing, malformed and non-finite tensors are rejected.

`tie_word_embeddings` must be a boolean. When true, the embedding is required and `lm_head.weight` may be absent. A supplied head must be finite FP32, of exact shape and element-wise identical to the embedding. Both names then share one immutable allocation, the C descriptors point to it, and resident memory counts it once. When false (default) the head is required and copied separately.

Hash routing needs `model.layers.{i}.mlp.gate.tid2eid`, exact int64 of shape `[vocab_size, num_experts_per_tok]`, with in-range IDs unique within a row. Ordinary routing needs the FP32 vector `model.layers.{i}.mlp.gate.e_score_correction_bias`. Expert tensors have shapes `[experts, 2*moe_intermediate_size, hidden_size]` and `[experts, hidden_size, moe_intermediate_size]`.

Identities: `compiled-c-deepseek-v4-token-replay` (native) and `independent-numpy-deepseek-v4-token-replay`. The private C ABI is version 2, which added an activation selector; version-1 libraries are rejected. Both report `native_range_execution=False` and `native_streamed_range_execution=False`. The API is `forward`, `reset`, `position` and `status`, with no range execution, generation adapter or cache import and export.

## Supported subset

- Batch of one, non-empty integer tokens, unmasked contiguous absolute positions from zero. Caller-supplied masks or positions are rejected, even all-ones masks.
- Sliding, CSA and HCA attention schedules; hash and ordinary MoE schedules.
- One KV head and one shared expert; SiLU or ReLU activation; sqrt-softplus affinity with normalised routing. No attention or MLP biases, attention dropout or router jitter. Other activations are rejected.
- Default unscaled RoPE with consistent partial-rotary metadata, and a positive even rotary width that fits the attention and index heads. Heads divide evenly into output groups.
- No MTP (`num_nextn_predict_layers=0`) and no quantisation metadata.
- An exact top-k cutoff tie in the router or indexer is rejected during inference rather than guessing a Torch tie order. Ties inside the selected set are accepted.
- Epsilons, the activation limit, the routing scale and RoPE theta must be finite and positive after FP32 conversion; booleans and non-numeric scalars are rejected. Both implementations use the converted values.

Hard limits (all positive integers):

| Dimension | Ceiling |
| --- | ---: |
| Resident context (`max_context`) | 256 |
| Hidden, query low-rank and output low-rank widths | 128 |
| Attention heads, output groups, index heads | 8 |
| Attention, index and rotary head widths | 64 |
| Hyperconnection streams / layers | 4 / 8 |
| Routed experts / experts per token | 32 / 8 |
| Expert intermediate width / vocabulary | 256 / 4096 |
| Window, either compression rate, index top-k | 256 |
| Sinkhorn iterations | 64 |

Context also cannot exceed `max_position_embeddings` (itself capped at 1,048,576). Real Flash and Pro checkpoints exceed these bounds or use quantisation, so they are out of scope.

## Equations

The numerical target is Transformers 5.16.1 eager FP32, as read from its public architecture documentation and Apache-2.0 modelling source. The loops and NumPy code here were written independently, not translated.

Attention, for query position `t`, compression rate `m` and compressed entry `w`:

1. RMS-normalise the low-rank query projection with learned weights, expand to heads and apply unweighted per-head RMS. RMS-normalise the single KV projection with learned weights and use it as both K and V. RMS uses mean squares plus `rms_norm_eps`.
2. Rotate trailing interleaved pairs. Sliding-only layers use the main theta; CSA and HCA use the compression theta for both the local and compressed branches.
3. HCA pools each disjoint `m`-token window with a per-channel softmax of gate plus offset bias. CSA pools the previous window's A channels with the current window's B channels; entry zero has no previous contribution. Pooled KV is RMS-normalised and rotated at `w*m`. Incomplete windows produce no entry.
4. Local visibility is `max(0, t+1-window)..t`. Compressed entry `w` is visible if `w < floor((t+1)/m)`. The two branches are concatenated, not deduplicated.
5. CSA index pooling uses the same overlap at index width. Index queries expand from the normalised low-rank residual without another query RMS. Scores sum weighted ReLU query-key dot products, scaled by the inverse square roots of the index head width and head count. Only ready entries compete for `index_topk`; HCA attends to all ready entries.
6. Main attention scales dot products by the inverse square root of head width. The softmax denominator includes a learned per-head sink but no sink value. The output is inverse-rotated at `-t`, then passes the grouped low-rank projection and the shared output projection.

Hyperconnections:

- RMS-normalise the flattened streams and project the pre, post and combine logits with independently learned segment scales and biases. Pre is sigmoid plus `hc_eps`; post is twice sigmoid.
- Combine starts as row softmax plus epsilon. Normalise columns first, then run `hc_sinkhorn_iters-1` row and column passes. Every denominator adds `hc_eps`.
- Pre collapses the branch input. Output stream `k` is `post[k]*branch + sum_j combine[j,k]*old_stream[j]`; combine is not symmetric.
- The head computes its own sigmoid-plus-epsilon collapse from the flattened RMS streams, then the model RMS and the language-model projection.

Routing:

- Affinity is `sqrt(softplus(logit))`. The correction bias affects selection only. Hash selection takes experts from the int64 table but still uses learned affinities for weights.
- Selected affinities are normalised by their sum plus `1e-20`, multiplied by `routed_scaling_factor`, and the expert outputs are summed with the shared expert's output.
- The gate is clamped above `swiglu_limit` and the up projection on both sides. `activation(gate)*up` is evaluated before the down projection, for routed and shared experts. `hidden_act` is `"silu"` (default) or `"relu"`.

## State and memory

State is a transactional token log, not an optimised compressed KV cache. Each call evaluates the whole pending prefix in one stateless C call, so replay slows as the prefix grows and the decoder is unsuitable for long-context serving. Only a successful call with finite logits replaces the log. Invalid input, budget or capacity failures, C errors, non-finite outputs and cutoff ties leave earlier state unchanged. Calls are lock-serialised, outputs contain only the new rows, and `reset` discards history.

Construction checks a two-weight-copy peak plus the maximum-context workspace before copying; each call checks resident weights plus a conservative workspace. The C entry point checks geometry, descriptor lengths, finite weights, hash contents, token range, output length and budget before allocating. `max_bytes` bounds owned numerical buffers, not process RSS, the interpreter or caller-owned checkpoint storage. Private ABI error 3 becomes `FloatingPointError`; errors 1, 2 and 4 mean descriptor or geometry failure, memory rejection and ambiguous cutoff. C top-k validates every candidate (not only selected ones) and checks index dot products before ReLU can hide NaN.

## Tests

`tests/engine/test_native_deepseek_v4.py` compares both decoders with the Transformers 5.16.1 eager FP32 oracle at `atol=8e-6, rtol=8e-5` (FP32 parity, not bit-identical reduction order). It covers prefill and chunked replay, window, CSA and HCA boundaries, hash and corrected routing, grouped projection, varied stream counts, rates and top-k values, clamped experts, mHC components, compressor and index visibility, tied and untied heads (including the official `save_pretrained` omission and reload), ReLU against SiLU, manifest, dtype and budget rejection, raw C rejection, and reset and failure rollback. Patching out the Python evaluator shows the native class has no fallback.

```powershell
$env:PYTHONPATH = "<path to an isolated Transformers 5.16.1 install>"
$env:OA_DEEPSEEK_V4_STRICT = "1"
.accelerator-venv/Scripts/python.exe -m unittest discover -s tests -p test_native_deepseek_v4.py -v
```

The tests compile only the one C file, with MSVC `/W4 /WX /O2 /fp:precise` or C99 `-Wall -Wextra -Werror -O2 -ffp-contract=off`. `OA_DEEPSEEK_V4_STRICT=1` turns a missing oracle, Torch or compiler into an error; otherwise the two oracle classes skip. Softmax routing is not implemented because the pinned oracle cannot construct it (its activation registry lacks `softmax`). Not covered: Linux and sanitiser runs, accelerators, streamed ranges, real quantised checkpoints and large models.

## V4.1

Transformers 5.16.1 has no `deepseek_v41` or `deepseek_v41_text` configuration or modelling source. The [published Flash config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) declares nested `deepseek_v41_text`, but that is not an oracle. The [upstream Transformers PR](https://github.com/huggingface/transformers/pull/48721) was unmerged when checked. It describes shared CSA2 state, Engram memory, single-pass mHC and output-visible activation quantisation, so V4 equations cannot stand in. Both constructors reject those identities; V4.1 components are in [engine-native-deepseek-v41.md](engine-native-deepseek-v41.md).
