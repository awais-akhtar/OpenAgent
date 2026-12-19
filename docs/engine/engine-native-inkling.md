# Native Inkling Text Decoder

## Scope

Resident FP32 C inference for the exact `inkling_text` architecture of Transformers 5.16.1. It is text only and is not an alias of the multimodal `inkling_mm_model`. The arithmetic is a serial token-stream algorithm with a time-major FIR history and a token-major KV cache.

Files in `openagent/adaptive_engine/families/inkling/`:

- `independent_inkling.py`: configuration and tensor validation, state ownership, NumPy diagnostic baseline.
- `native_inkling.py`: ctypes binding, memory budget, serialisation, transactional commit. The constructor also accepts an `InklingPublisherExperts` provider (`expert_provider=`) in place of resident experts.
- `native_inkling.c`: all native forward math; private ABI version 2 (`oa_inkling_version`).

The test is `tests/engine/test_native_inkling.py`. The decoder is exported by `openagent.adaptive_engine` and can be loaded through the [native text checkpoint loader](engine-native-checkpoints.md). Not covered: quantisation, GPU execution, throughput.

## Supported contract

- Explicit full (`hybrid`) and sliding (`hybrid_sliding`) attention schedules,
  with distinct full/sliding head geometry and grouped-query attention.
- Explicit dense, sparse, or mixed MLP schedules; SiLU dense gating and trained
  dense global scale.
- Routed experts with sigmoid/correction-bias top-k selection; selected routed
  and shared expert weights normalized jointly from unbiased log-sigmoid logits.
  Route scale and router global scale are applied. Routed experts are accumulated
  in expert-index order; shared expert gamma scales the intermediate activation.
- Embedding RMS normalization, per-head Q/K normalization, both decoder
  pre-norms, final normalization, and muP head scaling.
- Query-conditioned relative-position profiles, zero outside the backward extent,
  full-attention logarithmic scaling, and an optional unpadded vocabulary head.
- Four independent depthwise causal FIR histories per layer: K, V, attention
  output, and MLP output. Each filtered output adds its unfiltered input.
- Contiguous implicit positions, no masks, FP32 finite unquantized named weights,
  independent embedding and output weights, and a fixed cached batch until reset.
- Prefill, single-token decode, arbitrary chunk boundaries, reset, diagnostic
  cache snapshots, routing-weight diagnostics, and isolated cache-free calls.

Full attention scores for head dimension D are the normalized Q/K dot product
divided by D, plus the projected relative profile for the backward distance.
For full layers with a scaling floor, both normalized Q and relative bias are
multiplied by `1 + alpha * log(max((position+1)/floor, 1))`.
Sliding layers omit this logarithmic scaling and attend only to distances smaller
than the window. Their profile extent equals the window.

The cache retains the complete bounded KV history even for sliding layers; this
differs physically from the oracle's cropped sliding cache, but has the same
supported attention range and numerical results. FIR histories store the last K
unfiltered samples, oldest first, initially zero. FIR coefficients are indexed
oldest-to-newest. Processing tokens serially makes the numerical path independent
of call chunking.

## Rejection boundaries

Only the exact identity `inkling_text` and an absent or exact
`InklingForCausalLM` architecture declaration are accepted. Unsupported config
keys are rejected, including unknown logits settings, rotary settings, bias
options, quantization settings, and spelling aliases. Tensor names, shapes,
dtype, and finiteness must match exactly; extra or missing tensors reject.

Nondefault `local_layer_ids` rejects: callers must supply an explicit
`layer_types` schedule and leave `local_layer_ids=None`. MTP configurations,
tied weights, non-SiLU activations, nonzero dropout, non-FP32 dtype declarations,
encoder-decoder mode, and feed-forward chunking reject. Only default
cache/output config modes are accepted: `use_cache=True`, `return_dict=True`,
`output_attentions=False`, and `output_hidden_states=False`. The explicit native
return object provides final hidden states and routing diagnostics regardless.
Only default `shared_expert_sink=True` and `rms_norm_eps_moe_gate=1e-6` are accepted; the
5.16.1 text oracle does not implement alternative gate-epsilon/sink behaviors.

Positive shared/routed expert counts, positive route scale, and a valid top-k
are required. If selection has an exact FP32 tie across the top-k cutoff, the
whole call rejects transactionally instead of pretending to match an unspecified
backend-dependent tie order. Ties wholly inside a fully selected set do not
change expert membership and are allowed.

Sliding window 1 rejects. The pinned eager oracle's full-sequence and cached
single-token paths disagree at this boundary. The test suite explicitly retains
an oracle-only reproduction and a config rejection test, rather than weakening
native parity tolerances. Windows 2 and 3 cross-boundary parity are qualified.
This is a concrete unsupported oracle boundary, not a missing text oracle.

Resident limits include 128 layers, 128 batch rows, context capacity 65536,
convolution kernel length 64, and bounded dimensions validated in both Python
and C. Grouped-head products and head-relative products are at most 65536.
Other integer settings are bounded by 1048576. More restrictive per-instance
`max_bytes` checks account conservatively for resident weights, old and pending
cache, outputs, input conversion, and working buffers before state allocation.
Caller-owned inputs and explicitly requested snapshots are outside that budget.

## Transactions and API

`NativeInklingDecoder(config, tensors, library=path_or_cdll, max_bytes=...)`
requires a previously compiled library; importing the module does not compile,
install dependencies, or load Transformers. The NumPy diagnostic implementation
accepts the same config/weight contract without a library.

`forward(token_ids)` accepts integer `[tokens]` or `[batch,tokens]` arrays and
returns FP32 `logits`, `last_hidden_state`, and
`routing_weights[batch,tokens,layers,routed+shared]` (zeros for dense layers).
By default the call advances this decoder's owned cache. `use_cache=False`
instead evaluates from empty KV and all four empty FIR histories at position
zero, leaving the committed cache and position unchanged. It may use a different
batch size from the committed session and is bounded against its own token
length, not the session's remaining capacity. Only actual Python booleans are
accepted. Explicit attention masks or positions still reject.

Each call validates the complete input and budget, copies all previous cache
into staging storage, and invokes C only with staging pointers. C validates
geometry and all tensor counts before writing, then performs all embedding,
attention, FIR, MLP/MoE, normalization, and head math. Python publishes the staged
cache and new position only after success and finite-output checks. Invalid
inputs, capacity/budget failures, exceptions, nonfinite computation, and nonzero
C statuses leave prior committed state unchanged. Allocation failure returns
without committing. A per-decoder reentrant lock serializes calls, snapshots,
and reset; C itself uses no mutable global state.
Cache-free calls stage zeroed state without temporarily changing session fields;
the same native C transition runs with start position zero and its staged state
is discarded on success or failure. The budget accounts for the actual old
cache footprint even when the cache-free batch size differs. Non-finite RMS
sums reject rather than being hidden by a zero inverse-normalization scale.

Weights are owned immutable byte-backed copies; snapshots are detached copies.
The private C ABI assumes valid pointer storage and caller-owned staging buffers.
The implementation is not a public arbitrary-pointer or in-place transaction API.

## Verification

The oracle is `transformers==5.16.1` with Torch 2.14.1 (CPU, float32, eager attention and eager experts; the default grouped-mm CPU backend rejects tiny unaligned strides). Test models use amplified random weights, non-unit normalisation weights and non-trivial trained scales so that architecture mistakes show up.

```powershell
$env:PYTHONPATH='D:/openagent/.tmp-native-decoder-oracle'
$env:INKLING_CERTIFY='1'
.accelerator-venv/Scripts/python.exe -m unittest tests.engine.test_native_inkling -v
```

The test builds the C library in a temporary directory with MSVC `/W4 /WX /O2 /fp:strict /LD`. The portable recipe is C99 with `-Wall -Wextra -Werror -O2 -ffp-contract=off -shared -fPIC` and libm; it has not been run on Linux. A missing compiler or oracle skips the tests. With `INKLING_CERTIFY=1`, a missing dependency or a Transformers version other than 5.16.1 is an error.

The 18 tests cover dense/full and dense/sliding layers, all-sparse and mixed schedules, several shared experts, top-k of 1, 2 and all, different full and sliding head dimensions, batch 2, relative-extent and sliding-window boundaries, logarithmic scaling, unpadded heads, kernel length 1, cache-free calls with a changed batch size, and calls longer than the session's remaining capacity. Full calls, single-token decode and mixed chunks are compared with the oracle, including KV contents, all four FIR histories and routing weights. Other tests cover identity and config rejection, malformed weights and tokens, budget and capacity checks, post-computation failure, native non-finite failure, cutoff ties, ownership and reset, descriptor validation, concurrency, and a guard against NumPy or Transformers delegation.

Tolerances: logits and routing `atol=3e-6, rtol=2e-5`; hidden states and caches `atol=5e-6, rtol=2e-5`. Agreement is within these tolerances, not bitwise.

### Output selection

`forward(..., logits_to_keep=0)` returns every logit row. A positive integer selects the final rows (a value above the call length keeps all). A one-dimensional integer array selects call-local rows, including repeated or empty selections. Negative, boolean, floating, multidimensional and out-of-range selectors are rejected before execution, as are index arrays longer than the call (stricter than the oracle). All input tokens still update KV and FIR state, and hidden states and routing diagnostics stay full length. The full head is computed before rows are selected, so this saves no compute or memory.

## References

[Inkling documentation](https://huggingface.co/docs/transformers/model_doc/inkling) and the Transformers 5.16.1 configuration and modelling files. Neither decoder depends on them at run time.
