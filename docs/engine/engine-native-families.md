# Native Family Execution

This page examines the resident CPU FP32 text decoder for the Qwen3.5 MoE text identity and lists which other model identities have native decoders in `openagent/adaptive_engine/families/`. It is the entry point for the per-family pages.

## Qwen3.5 text decoder

`NativeQwen35TextDecoder` (`families/qwen35/native_qwen35.py`) accepts only `qwen3_5_moe_text`. It loads a shared library built from `native_qwen35.c` that the caller names explicitly. It does not build, download or fall back to NumPy at inference time.

The forward pass runs in C:

- embedding lookup, offset RMSNorm and the final vocabulary projection;
- full GQA attention: per-head offset Q/K RMSNorm, partial split-half RoPE, causal and padding masks, softmax, value accumulation and sigmoid output gates;
- linear-attention layers: masked projections, depthwise causal convolution with history, L2-normalised Q/K, grouped value heads, scalar decay and write gates, gated-delta state transition, output RMSNorm/SiLU gating and output projection;
- router logits, softmax top-k selection, packed gate/up expert banks, SiLU expert evaluation, down projections and sigmoid-gated shared experts;
- residual additions.

Python validates buffers, allocates them, dispatches layers, commits caches and picks greedy tokens. NumPy holds the buffers and does no transformer arithmetic. The class inherits tensor-contract validation and greedy control flow from `IndependentQwen35TextDecoder`; the inherited NumPy forward pass is not called.

```python
from openagent.adaptive_engine.families.qwen35.native_qwen35 import NativeQwen35TextDecoder

decoder = NativeQwen35TextDecoder(config_dict, tensor_arrays,
    library="/absolute/path/to/qwen35.dll", max_bytes=256 * 1024 * 1024)
result = decoder.forward([1, 4, 7])
tokens = decoder.generate_ids([1, 4, 7], max_tokens=4)
```

`status()` reports `model_type = qwen3_5_moe_text`, `implementation = c-qwen35-fp32-double-dot`, `native_range_execution = True` and `upstream_abi_compatible = False`. `native_streamed_range_execution` is true only when the decoder was built with an expert provider. The native-range flag applies to these private, counted-buffer kernels. It does not imply compatibility with the shared Segment ABI.

`IndependentMixtralDecoder` and `IndependentQwen35TextDecoder` remain NumPy implementations with `native_range_execution = False`.

## Bounds and failure behaviour

The Python facade checks names, shapes and finiteness of the weights before the library is loaded. The C code checks geometry, tensor counts, finite buffers, positions, masks and allocation results.

Each forward pass works on private copies of the caches and commits them only after every layer and head has succeeded. A failed input check, budget check, descriptor check or late native failure leaves the committed position, mask and caches unchanged. Calls on one decoder, including a whole generation run, are serialised with a re-entrant lock.

The default budget is 256 MiB (`max_bytes`). It counts resident weights, old and new caches, diagnostics, activations, logits, input buffers and the largest per-layer scratch allocation, and is checked before the call buffers are allocated. It is an allocation budget, not a measurement of process RSS. Output arrays the caller still holds are not counted. The C code also limits each scanned tensor and scratch allocation to 67,108,864 float elements.

Compiled limits: hidden and head dimensions at most 4096, head counts at most 128, batch at most 128, convolution kernel at most 64, experts at most 4096, physical context at most 65,536 tokens, vocabulary at most 1,048,576. `context_tokens` selects the physical context and must not exceed `max_position_embeddings`. Only default partial RoPE and 2D text positions are supported. Scaled RoPE is not. Vision input is handled by a separate class, described in [engine-native-qwen35-vision.md](engine-native-qwen35-vision.md).

## Numerical checks

`tests/engine/test_native_qwen35.py` compiles the C source and compares the decoder against a separately installed Transformers `Qwen3_5MoeForCausalLM` on small random weights. The test is skipped, not passed, when torch, transformers or a compiler is missing. It was developed on Windows with MSVC (`/W4 /WX /O2 /fp:precise`). Linux and macOS builds are not verified.

Compared quantities: hidden states, logits, attention probabilities, router logits and expert choices, convolution history, recurrent matrices, KV tensors and greedy token ids. Cases include batched padded prefill, chunked and one-token continuation, explicit positions, tied embeddings, asymmetric key/value/head widths, convolution size one, mixed and all-full layer schedules, and non-zero normalisation offsets. Tolerances are `atol=4e-6, rtol=5e-5` for decoder outputs and `3e-6` for state tensors.

Further tests cover rejection of unsupported identities, missing, mis-shaped or non-finite weights, malformed tokens and masks, corrupted native tensor counts, budget boundaries, and failure after an earlier layer has already run on private state.

Two things are not established. A schedule with only linear-attention layers was not compared, because the oracle's `Cache.get_seq_length()` raises when the cache has no attention layer. Tie-breaking among equal router scores is stable by index in C; agreement with Torch's tie order is not shown.

## Other identities

| Identity | State | Page |
| --- | --- | --- |
| `qwen3_5_moe` | Vision fixture with depth-zero vision blocks and a single merged image. Pretrained vision blocks, general spatial positions and video are not supported. | [engine-native-qwen35-vision.md](engine-native-qwen35-vision.md) |
| `glm_moe_dsa` | NumPy and resident C decoders with compressed latent state; default and static YaRN RoPE. | [engine-native-glm-dsa.md](engine-native-glm-dsa.md) |
| `glm5_next_text` | Compiled KDA/KPool/mHC with dense and MoE layers. | [engine-native-glm5-next.md](engine-native-glm5-next.md) |
| `glm5_next` | Visual wrapper not supported by the native decoder. | |
| `glm5_moe`, `glm` | `glm5_moe` is not an identity here; `glm` is the older dense GLM and is not aliased to GLM-DSA. | |
| `inkling_text` | Resident C text subset with convolution and KV state, dense and MoE. | [engine-native-inkling.md](engine-native-inkling.md) |
| `inkling_mm_model`, `inkling` | Not supported. | |
| `kimi_linear` | Resident C token-to-logit subset. | [engine-native-kimi.md](engine-native-kimi.md) |
| `kimi_k3` | Hybrid KDA/MLA text with AttnRes and latent/shared experts. Not an alias of Kimi Linear. | [engine-native-kimi-k3.md](engine-native-kimi-k3.md) |
| `qwen4_exp_text` | Resident NumPy and C linear, QSA and PLE execution. | [engine-native-qwen4.md](engine-native-qwen4.md) |
| `deepseek_v4` | Resident C attention, indexer, low-rank output, hash/corrected routing and hyperconnections. State strategy replays token history. | [engine-native-deepseek-v4.md](engine-native-deepseek-v4.md) |
| `deepseek_v41`, `deepseek_v41_text` | Full/Reindex/Reuse publication primitive only. | [engine-native-deepseek-v41.md](engine-native-deepseek-v41.md) |
| `mixtral` | Resident C decoder with fused and split expert banks, GQA, default RoPE and sliding attention. | [engine-native-mixtral.md](engine-native-mixtral.md) |

Mapping presence in Transformers does not mean a native decoder exists. Segment and packed-format execution is a separate contract from these resident decoders. Local checkpoint loading is described in [engine-native-checkpoints.md](engine-native-checkpoints.md).

## Sources

- [Qwen3.5 MoE architecture documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5_moe)
- [Qwen3.5-35B-A3B config](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json)
- [Gated delta rule](https://arxiv.org/abs/2412.06464)

The equations come from these sources and from observed tensor layouts. The installed Transformers model serves only as a numerical oracle in tests and is not part of the production decoder.
