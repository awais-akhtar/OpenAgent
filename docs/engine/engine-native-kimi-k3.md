# Native Kimi K3 Fixtures

This page examines the Kimi K3 pieces implemented natively: a block Attention Residuals primitive, a dense NoPE-MLA text fixture, and what is known about the published model. A KDA/MLA hybrid fixture is on [its own page](engine-native-kimi-k3-hybrid.md). None of these modules registers a model family, changes a loader or gives the Kimi Linear engine K3 compatibility. Published-checkpoint inference is not supported.

## Published model

The official [model metadata](https://huggingface.co/api/models/moonshotai/Kimi-K3)
reported revision `f831ab66814297da540d832a5235f8e904f29d06`.
Its file list includes `configuration_kimi_k3.py`, `modeling_kimi_k3.py`, `modeling_kimi_linear.py`, the tensor index and 96 weight shards, so reference sources exist. Their presence does not show executable parity.

The official [configuration](https://huggingface.co/moonshotai/Kimi-K3/raw/f831ab66814297da540d832a5235f8e904f29d06/config.json)
identifies the outer model as `kimi_k3`, with architecture
`KimiK3ForConditionalGeneration`. Its text subconfig uses `kimi_linear` and
`KimiLinearForCausalLM`, but has K3-specific contracts. Relevant metadata:

| Contract | Published Value |
| --- | --- |
| Text geometry | 93 layers, hidden width 7168, vocabulary 163840 |
| Attention schedule | MLA at layers 4, 8, ..., 92 and 93; KDA elsewhere |
| KDA geometry | 96 heads, width 128, convolution kernel 4 |
| KDA extensions | Full-rank gate; decay lower bound -5 |
| MLA extensions | NoPE enabled; output gate enabled |
| Attention residuals | Block size 12 |
| Activation | SiTU; beta 4; linear beta 25 |
| Routed experts | 896 experts, 16 selected; latent width 3584 |
| Latent expert normalization | Enabled |
| Shared experts | 2 |
| Checkpoint quantization | Compressed-tensors MXFP4, group size 32 |

The [technical report, version 1](https://arxiv.org/html/2607.24653v1)
provides architecture sections on lower-bounded KDA decay, full-rank gates,
gated MLA, block Attention Residuals, normalized LatentMoE and SiTU-GLU.
K3 is therefore a distinct architecture from Kimi Linear. Scalar metadata alone does not fix tensor layout, residual scheduling, gate placement or cache semantics.

## Oracle availability

The Linear oracle in `.tmp-kimi-oracle` is not evidence for K3. For K3, `tests/probe_kimi_k3_oracle.py` fetches unchanged official sources into a temporary directory and imports them without patching. The vendor MLA path has an eager PyTorch implementation, but KDA dispatches to the FLA kernels (`chunk_kda`, `fused_recurrent_kda`), so selecting eager MLA does not remove the KDA dependency.

Results of the import attempts on Windows, CPU only, Python virtual environment with Torch 2.14.1:

| Environment | Outcome |
| --- | --- |
| Transformers 5.16.1, no extra packages | `ModuleNotFoundError: einops` |
| Transformers 5.16.1, `einops` and `fla-core` provisioned | `ImportError: cannot import name 'OutputRecorder' from 'transformers.utils.generic'` |
| Transformers 4.57.6, provisioned | needs `triton`; with `triton-windows` the text module imports |

With Transformers 4.57.6, `einops==0.8.1`, `fla-core==0.5.2` and `triton-windows==3.8.0.post29`, the vendor text module imports and its MLA path runs on CPU with `set_attn_implementation('eager')`. KDA kernels were not exercised: no CUDA device was available and FLA reports an unsupported Triton platform. No unchanged full-hybrid oracle run, KDA cache comparison or published-checkpoint logits exist.

```powershell
$env:PYTHONPATH='D:/openagent'
.accelerator-venv/Scripts/python.exe tests/probe_kimi_k3_oracle.py --provision-windows --verify-decoder
```

The probe downloads files and installs packages into a disposable directory only.

## AttnRes primitive

`openagent/adaptive_engine/families/kimi/native_kimi_k3_attnres.c` implements source
aggregation from the report's equations (8)-(10), independently of vendor
implementation bodies. For each row `v_i`, its key score is
`dot(query, gain * v_i / sqrt(mean(v_i^2) + epsilon))`; stabilized softmax
weights combine the unnormalized values. Omitted gain means unit gain;
an explicit gain is a caller-supplied key RMSNorm parameter, not inferred
checkpoint metadata. There is no extra query-width scale in equation (9).

The caller supplies the embedding, completed block sums and, when applicable,
the current block partial sum as distinct source rows, per equation (10).
This primitive does not implement block scheduling, projections, token
decoding, recurrent caches or checkpoint admission. Epsilon is explicit rather
than a guessed published-checkpoint constant. FP32 inputs/output use original
double-precision intermediate arithmetic, not vendor low-precision rounding.

The exported function `oa_kimi_k3_attnres` admits 1..128 source rows and
1..4096 channels, finite inputs/gain/query and positive finite epsilon.
It allocates no heap memory, stages results in bounded stack arrays (33792
bytes for the two main double arrays), and leaves output untouched on errors.
Direct C callers must supply correctly sized disjoint buffers; there is no
Python runtime wrapper or family export. Return codes: 0 success, 1 invalid
admission, 2 nonfinite input/intermediate.

`tests/engine/test_native_kimi_k3_attnres.py` builds a DLL using MSVC
`/W4 /WX /O2 /fp:precise /LD`: (6 tests). They cover
uniform weights, one source, a closed-form tanh result, random independent
scalar analytical comparisons, permutation invariance, 128-row/4096-channel
bounds, zero-valued sources, extreme scores, block/partial-sum inputs and unchanged
output on invalid/nonfinite admission. The random comparison uses absolute
tolerance `5e-7`, not an official model-parity tolerance.

```powershell
.accelerator-venv/Scripts/python.exe -m unittest tests.engine.test_native_kimi_k3_attnres -v
```

This checks the primitive only, not decoder logits, state or published-checkpoint behaviour.

## Dense MLA fixture

`native_kimi_k3_decoder.c` and `native_kimi_k3_decoder.py` implement an
explicit dense text fixture: embeddings, low-rank query and KV projections,
expanded causal MLA, sigmoid output gating before output projection, SiTU-GLU,
block Attention Residuals, final residual aggregation, RMSNorm and LM logits.
`independent_kimi_k3_decoder.py` evaluates independently written NumPy math.
Neither implementation imports, copies or aliases the Linear engine or vendor
implementation. Vendor names identify the admitted tensor inventory only.

The fixture requires positive query/KV ranks, equal query/KV head counts,
NoPE, output gating, dense feed-forward layers and Attention Residuals. NoPE
leaves the additional shared key coordinates unrotated; their width may be zero.
Query/KV latent normalization uses epsilon `1e-6`; residual and decoder norms
use the explicit fixture epsilon. SiTU parameters are positive and explicit.

Bounds: hidden/query/KV ranks 1..64, layers 1..8, heads 1..4, NoPE/value widths
1..16, additional key width 0..16, intermediate width 1..128, residual block
size 1..8, vocabulary 1..256 and cache capacity 1..128. Batch size is one.
Weights must exactly match the named FP32 tensor inventory and be finite.
Unknown config fields and forward options, missing/extra tensors, invalid IDs,
nonfinite buffers and capacity overruns are rejected. This implementation is not a general
Hugging Face config loader or published-checkpoint admission API.

Cache storage is expanded `[layer, capacity, head, channel]` K/V, not compressed
MLA state. AttnRes block sums are recomputed across depth for each token; they
are not persistent temporal state. C stages cache and logits in bounded heap
buffers and commits only on success. Return codes are 0 success, 1 admission,
2 nonfinite arithmetic, 3 explicit test fault, 4 capacity and 5 allocation.
Direct C callers must supply correctly sized, disjoint buffers. Detached
snapshots support reset and restoration with model-identity checks. This does
not certify thread-safe direct C buffer sharing or published-weight precision.

## Verification against the vendor module

The hash-checked vendor text module imports on a Windows CPU host using Transformers `4.57.6`, `einops==0.8.1`, `fla-core==0.5.2` and
`triton-windows==3.8.0.post29`. Dependencies and vendor files are provisioned
only in a disposable test directory. A child process releases native DLLs
before the probe cleans up. No vendor source or kernel is rewritten or stubbed.
The vendor model's public `set_attn_implementation('eager')` selects the CPU
MLA backend after construction; KDA is not exercised.

The strict vendor fixture uses 5 layers, hidden width 12, 2 heads, query rank 5,
KV rank 6, NoPE width 3, additional key width 2, value width 4, intermediate
width 17, block size 2, vocabulary 23 and seven tokens. Deterministic finite
FP32 weights include nonuniform norm gains and residual queries.

Results:

- `tests.engine.test_native_kimi_k3_decoder` (7 tests) and `tests.engine.test_native_kimi_k3_attnres` (6 tests) pass locally with MSVC `/W4 /WX /O2 /fp:precise /LD`. The vendor comparison is one further test and needs the provisioned oracle.
- C and NumPy full logits and all-layer K/V match unchanged vendor execution at absolute and relative tolerance `2e-5`. The largest full-logit absolute error is `2.26e-06`.
- Vendor tokenwise and irregular `[2,1,4]` chunked logits and K/V match the native path. Native full, tokenwise and chunked outputs and state are identical.
- Local tests cover block boundaries, zero additional key width, admission and capacity failures, detached snapshots, reset and restore, and an injected mid-chunk native failure that leaves both caller logits and cache unchanged.

```powershell
.accelerator-venv/Scripts/python.exe -m unittest tests.engine.test_native_kimi_k3_decoder tests.engine.test_native_kimi_k3_attnres -v
$env:PYTHONPATH='D:/openagent'
.accelerator-venv/Scripts/python.exe tests/probe_kimi_k3_oracle.py --provision-windows --verify-decoder
```

## Limits

The dense-MLA fixture does not cover hybrid K3. The [hybrid path](engine-native-kimi-k3-hybrid.md) adds lower-bounded KDA, full-rank gating, convolution and recurrent state, and normalised latent experts, tested against explicit equations rather than the unchanged vendor model. Not supported: multimodal input, MXFP4 checkpoint admission, padding and batches, RoPE, training, speculative decoding. A passing import of FLA is not evidence that KDA kernels run on this host.
