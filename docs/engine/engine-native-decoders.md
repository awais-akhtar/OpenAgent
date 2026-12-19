# Independent Decoders and Compiled Primitives

OpenAgent implements several MoE text decoders from published equations rather than wrapping a model library. Each exists as an independent NumPy decoder, a resident C decoder driven through ctypes, or both. Compiled libraries are always supplied by the caller; nothing is compiled or downloaded at run time. No reference implementation was copied or imported. Transformers is used only as an optional oracle in tests, never in production decoder code.

Coverage is partial: the families below are bounded resident text decoders, not full-size or streamed implementations. Current scope per family is in [engine-parity.md](engine-parity.md).

```mermaid
flowchart LR
    Tokens[Token IDs and masks] --> Embed[Resident embeddings]
    Embed --> Layers[Exact-family attention or hybrid layers]
    Layers --> Experts[Router and resident expert banks]
    Experts --> Head[Final normalization and vocabulary head]
    Head --> Logits[Logits and greedy generation]
    Layers <--> State[KV, convolution and recurrent state]
    Layers -. Explicit resident C decoder .-> C[Compiled layer and head arithmetic]
```

## Decoders

All modules are under `openagent/adaptive_engine/families/<family>/`.

| Decoder | Identity | Arithmetic | Native range execution |
| --- | --- | --- | --- |
| `mixtral.native_mixtral.IndependentMixtralDecoder` | `mixtral` | NumPy | False |
| `qwen35.independent_qwen35.IndependentQwen35TextDecoder` | `qwen3_5_moe_text` | NumPy | False |
| Same, with `CompiledGatedDeltaKernel` | `qwen3_5_moe_text` | NumPy plus C gated-delta step | False |
| `qwen35.native_qwen35.NativeQwen35TextDecoder` | `qwen3_5_moe_text` | resident C | True |
| `glm.independent_glm_dsa.IndependentGlmDsaDecoder` | `glm_moe_dsa` | NumPy | False |
| `glm.native_glm_dsa.NativeGlmDsaDecoder` | `glm_moe_dsa` | resident C | True |
| `qwen4.independent_qwen4.IndependentQwen4TextDecoder` | `qwen4_exp_text` | NumPy, optional C hyper-connection and delta kernels | False |
| `qwen4.native_qwen4.NativeQwen4TextDecoder` | `qwen4_exp_text` | resident C (linear, QSA, PLE) | True |

A `native*` file name does not by itself mean compiled execution; status reports expose the implementation and a `native_range_execution` flag. An unsupported identity is never aliased to a supported one. Other families have their own pages (GLM-5 next, Inkling, Kimi, Qwen3.5 vision, DeepSeek V4 and V4.1 in this directory).

## Mixtral

Pre and post RMSNorm, bias-free grouped-query causal attention, split-half RoPE, optional sliding-window masks, normalised softmax top-k routing and SiLU(gate)*up/down expert arithmetic with exact `w1/w2/w3` names. Batched prefill, chunked continuation, explicit padding masks and positions, KV reset and greedy generation are supported. In `IndependentMixtralDecoder` experts are resident, so there is no streaming or eviction; streamed experts live in `mixtral_streamed_experts.py`.

## Qwen3.5 text

A separate exact-family implementation, not Qwen3Next renamed. It has an explicit hybrid layer schedule, causal depthwise convolution with history, L2-normalised query and key vectors, grouped value heads, gated-delta recurrence, gated output RMSNorm, gated full attention with per-head Q/K offset RMSNorm and partial RoPE, packed gate/up expert banks and gated shared experts. Only default RoPE and 2D text positions are supported here; normalisation offset weights and gated-norm weights are distinct tensors. Tensor names, widths, finiteness and packed-bank orientation are validated.

`native_mixtral_delta.c` (loaded through `CompiledGatedDeltaKernel`) evaluates one gated-delta transition, key-by-value:

```text
S_decay = decay * S
error = v - k^T S_decay
S_new = S_decay + k outer (beta * error)
output = q^T S_new
```

It takes contiguous FP32 buffers from a caller-built library, checks finite inputs, gate bounds, size overflow and allocation failure, and commits state and output only after the update validates. State is FP32 with double-precision dot accumulation.

## GLM-MoE-DSA

Stores compressed latent, rotary and indexer keys, not expanded per-head KV. The decoder implements compressed latent attention, sparse indexer selection and grouped correction routing. C entry points cover embedding lookup, layers and the vocabulary head. Python validates contracts and owns buffers; the caller supplies the library and there is no silent NumPy fallback.

```mermaid
flowchart LR
    Input[Validated tokens and tensor contract] --> Admission[Memory admission]
    Admission --> C[Compiled resident layers]
    C <--> Pending[Pending cache and recurrent state]
    C --> Head[Compiled normalization and head]
    Head --> Commit[Commit validated state and logits]
    C --> Failure[Failure leaves committed state unchanged]
```

## Qwen4 mixed text

`IndependentQwen4TextDecoder` takes the exact `qwen4_exp_text` identity, resident floating-point tensors and an explicit linear/QSA layer schedule, with optional PLE on linear layers. Each layer has two learned hyper-connection mixers: group-normalise the residual streams with offset weights, form low-rank SiLU/sigmoid mixing gates, average the gated streams, then inject the attention or expert result with learned per-stream gates. A final learned mixer reduces the streams before the vocabulary head; there is no final RMSNorm tensor.

```mermaid
flowchart TD
    Tokens[Token embeddings] --> Streams[Repeated residual streams]
    Streams --> Mixer[Attention hyper-connection mixer]
    Mixer --> Delta[Convolution and gated-delta state]
    Mixer --> QSA[Compressed-block QSA selection and gated attention]
    Streams --> PLE[EOS-aware n-gram hashes and dilated lexical convolution]
    PLE --> Mixer
    Delta --> Inject[Per-stream result injection]
    QSA --> Inject
    Inject --> MoEMixer[Expert hyper-connection mixer]
    MoEMixer --> Experts[Top-k routed and gated shared experts]
    Experts --> Residual[Per-stream result injection]
    Residual --> Final[Final learned stream mixer]
    Final --> Head[Vocabulary logits]
```

The gated-delta equation above is reused with Qwen4's own inputs and state. `CompiledQwen4HyperKernel` runs the grouped normalisation, low-rank mixing and injection gates in C, staging outputs and publishing them only after validation. The independent decoder still does its other arithmetic in NumPy, so its `native_range_execution` is false.

`NativeQwen4TextDecoder` runs embedding lookup, hyper-connections, projections, convolution, recurrent updates, QSA indexing and selection, gated attention, PLE hashing, embedding and dilated convolution, expert routing and arithmetic, residual injection and the vocabulary projection in one caller-built library. It checks private ABI version 1 (`oa_qwen4_version`) and bounded geometry. Build `native_qwen4.c` with its neighbours `native_qwen35.c` and `native_qwen4_hyper.c` present, since it includes their shared primitives:

```powershell
cl /nologo /W4 /WX /O2 /fp:precise /LD openagent\adaptive_engine\families\qwen4\native_qwen4.c /link /OUT:qwen4.dll
```

```python
from openagent.adaptive_engine.families.qwen4.independent_qwen4 import IndependentQwen4TextDecoder
from openagent.adaptive_engine.families.qwen4.native_qwen4_hyper import CompiledQwen4HyperKernel
from openagent.adaptive_engine.families.qwen4.native_qwen4 import NativeQwen4TextDecoder

kernel = CompiledQwen4HyperKernel("/absolute/path/qwen4-hyper-library")
decoder = IndependentQwen4TextDecoder(config, tensors, hyper_kernel=kernel)
result = decoder.forward([2, 7, 4])

native = NativeQwen4TextDecoder(config, tensors, library="/absolute/path/qwen4-library")
native_result = native.forward([2, 7, 4])
```

Limits: quantised tensors, non-SiLU hidden activations and attention biases are unsupported; positions must be bounded 2D text positions; a QSA query with no visible key is rejected rather than producing NaN. The native decoder additionally has optional linear-RoPE and MRoPE entry points (see `native_qwen4.py` and [engine-parity.md](engine-parity.md)). Stable low-index tie breaking for routers and indexers is defined locally and is not shown to match Torch in every tie. The memory admission estimate counts resident weights, pending and cache buffers and known scratch; it is not a peak-RSS measure. This section's decoders hold experts resident; expert providers are separate (`Qwen4PublisherExperts`). The compiled ABI is OpenAgent's own, not an upstream Segment/Edge ABI. See [engine-native-checkpoints.md](engine-native-checkpoints.md) for directory loading.

## Other identities

| Identities | Status |
| --- | --- |
| `glm5_next`, `glm5_next_text` | Bounded resident C text decoding; see engine-native-glm5-next.md. Visual wrapper, masks and packed streaming are not covered. |
| `glm5_moe`, registry `glm` | Not implemented. `glm` in Transformers is the older dense GLM, not an alias. |
| `inkling_text` | Resident C execution; see engine-native-inkling.md. Legacy and multimodal wrapper identities are separate. |
| `kimi_linear`, `kimi_k3` | See engine-native-kimi.md, engine-native-kimi-k3.md and [engine-k3-execution.md](engine-k3-execution.md). |
| `qwen3_5_moe` | A depth-zero single-image wrapper fixture exists; see engine-native-qwen35-vision.md. |
| `deepseek_v4`, `deepseek_v41*` | See engine-native-deepseek-v4.md and engine-native-deepseek-v41.md. |

The OLMoE C range backend requires Q/K normalisation and has no hybrid recurrent state, so it cannot be reused unchanged for Mixtral or Qwen. Streamed expert execution is optional and is supplied through provider objects (`expert_provider=`) on some decoders, as described in the family pages; it is not part of the resident paths on this page.

## Tests

Tests are in `tests/engine/` (`test_native_mixtral.py`, `test_native_mixtral_qwen35.py`, `test_native_mixtral_delta.py`, `test_native_qwen35.py`, `test_independent_glm_dsa.py`, `test_native_glm_dsa.py`, `test_independent_qwen4.py` and others). They instantiate tiny random checkpoints in an optional Transformers oracle (4.57.6 for Mixtral, a newer isolated install, 5.16.1 when these tests were written, for Qwen3.5, GLM-DSA and Qwen4) and feed the same tensors to each decoder. They compare logits, hidden states, router choices and weights, convolution, recurrent and KV states, full versus chunked versus cached decoding, padding, and greedy IDs, plus rejection and memory-admission cases and atomicity after a late failure. Tolerances on these tiny fixtures are at most `atol=4e-6, rtol=5e-5`. C sources are built with MSVC (`/W4 /WX /O2 /fp:precise`) or `cc -std=c99 -Wall -Wextra -Werror`.

A test skips, and a skip is not evidence, when the matching oracle version or a compiler is missing. The Mixtral fixtures require per-expert `w1/w2/w3` modules; newer Transformers versions with fused expert banks skip, and are never converted. The results cover tiny random fixtures only: no large checkpoints, long contexts, throughput, GPU execution, quantisation or memory pressure.

## References

- [Qwen3.5 MoE in Transformers](https://huggingface.co/docs/transformers/model_doc/qwen3_5_moe) and the [Qwen3.5-35B-A3B config](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json)
- [Gated Delta Networks, Equation 10](https://arxiv.org/abs/2412.06464)
- [GLM-MoE-DSA](https://huggingface.co/docs/transformers/model_doc/glm_moe_dsa), [Qwen4](https://huggingface.co/docs/transformers/model_doc/qwen4_exp), [DeepSeek-V4](https://huggingface.co/docs/transformers/model_doc/deepseek_v4) and [KimiLinear](https://huggingface.co/docs/transformers/model_doc/kimi_linear) documentation
