# DeepSeek V4.1 Native Components

OpenAgent does not provide a standalone DeepSeek V4.1 native decoder with checkpoint acceptance and a published-oracle comparison. It provides small compiled equation components, each tested against independent NumPy equations, and a composed equation executor in `openagent/adaptive_engine/v41_execution/` (see [engine-v41-execution.md](engine-v41-execution.md)). V4 equations must not be substituted for V4.1: the V4 decoder ([engine-native-deepseek-v4.md](engine-native-deepseek-v4.md)) rejects the V4.1 identities.

| Component | Page | C source (`families/deepseek/`) |
| --- | --- | --- |
| CSA2 publication ownership and CED projection | this page | `native_deepseek_v41_csa2.c` |
| Dense CED encoder/decoder fixture | [CED](engine-native-deepseek-v41-ced.md) | `native_deepseek_v41_ced.c` |
| Engram memory | [Engram](engine-native-deepseek-v41-engram.md) | `native_deepseek_v41_engram.c` |
| Block and row index selection | [Index](engine-native-deepseek-v41-index.md) | `native_deepseek_v41_index.c` |
| Delayed-input mHC | [mHC](engine-native-deepseek-v41-mhc.md) | `native_deepseek_v41_mhc.c` |
| E2M1/E4M3 key-value codec | [Quant](engine-native-deepseek-v41-quant.md) | `native_deepseek_v41_quant.c` |

The local codec packing and scale policy do not establish compatibility with published checkpoints.

## Sources

The architecture follows the [V4.1 technical report](https://arxiv.org/html/2609.19969v1) (sections 2.2 to 2.4) and the publisher's [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) and [config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/config.json), which declares outer `deepseek_v41`, nested `deepseek_v41_text` and `DeepseekV41ForCausalLM`. The publisher's [inference README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/inference/README.md) describes dense-FP8 and MoE-FP4 kernels; its self-test checks shapes and kernel wiring with uninitialised weights, so it is not a numerical reference. [Transformers PR 48721](https://github.com/huggingface/transformers/pull/48721) was closed without merging. No publisher or contributor implementation code was copied, translated or executed, and the components do not depend on any of these sources at run time.

Transformers 5.16.1 has no `deepseek_v41` configuration or modelling source, and the test environment had no Triton or TileLang. There is therefore no executable exact V4.1 oracle here. Removing activation or cache quantisation to build an FP32 oracle could change the semantics being checked.

## Architecture to preserve

- 20 causal encoder layers followed by 20 decoder layers. Decoder global KV comes from the final encoder states; local sliding-window attention stays per layer.
- CSA2 removes CSA overlap and absolute compressor position embeddings and projects index keys from main KV. A Full layer publishes KV, index keys and a selection; Reindex rescores the shared keys with its own query; Reuse consumes the latest selection. Decoder candidates use block-maximum scores, then deeper indexers search only the selected blocks.
- Single-pass mHC uses the previous block's input-mixing coefficients, not the current block's.
- Engram uses compressed tokens, multi-head hashing, context-aware gating and multi-branch integration, with no causal convolution.
- Main KV is quantised after RoPE as E2M1 values with one E4M3 scale per 16 channels; sliding-window KV stays FP8.
- Config metadata: KV sources `[2, 8, 14, 20]`, index sources `[2, 8, 14, 20, 24, 28, 32, 36]`, candidate source 20, candidate block size 8, 2048 candidate blocks, Engram layers `[1, 14]`, compressed vocabulary 99,092, orders up to 4, eight hash heads and padding ID 2. These values alone do not fix hash multipliers, token normalisation, table primes, tensor layouts or rounding.

## CSA2 ownership primitive

`native_deepseek_v41_csa2.c` implements only publication ownership from report section 2.3.1. The implementation is not a decoder, compressor, index scorer or quantiser. Caller-provided FP32 buffers are opaque payloads.

Each state owns one query's publication chain. Mode 0 (Full) copies main KV, index keys and selection; mode 1 (Reindex) replaces only the selection; mode 2 (Reuse) keeps all payloads. Reindex and Reuse must name the current Full owner. Layer IDs strictly increase until reset, and a new Full invalidates the old selection and ownership. Ownership means source-consumer identity and lifetime, not shared memory: copies isolate callers.

The private ABI bounds rows to 32, KV and index widths to 8, and selections to 8 unique in-range entries. Buffer counts must match geometry. Validation completes before any state or output write, so every error leaves buffers unchanged. Errors: 1 invalid buffer or geometry, 2 invalid ownership or lifecycle, 3 non-finite payload. Use the size query and reset API; do not build serialised state by hand. The caller guarantees truthful lengths, non-overlapping outputs, live pointers and exclusive access. Separate queries need separate states. There is no token append, chunking or logits API.

## CED projection

The same C file implements `oa_v41_ced_project`, report equation (1): `C = H_encoder W_KV` and `Z = H_encoder W_Z`. Arrays are contiguous row-major FP32 with rows 1 to 32 and hidden and output widths independently 1 to 8. Products accumulate in FP64 before one conversion to FP32. This is an equation fixture, not publisher kernel rounding; `Z` is a compression-weight projection, not an indexer key. Both outputs are staged before either is written. Status 1 is invalid geometry or pointers and 3 is non-finite input or output overflow. Inputs may alias outputs.

## Tests

`tests/engine/test_native_deepseek_v41_csa2.py` compiles the C file separately (MSVC `/W4 /WX /O2` or C99 `-Wall -Wextra -Werror`) and checks selection fixtures, Full/Reindex/Reuse payloads and provenance, input copies, owner replacement, byte-exact rollback after failure, invalid dimensions, duplicate and out-of-range selections, output bounds and reset, plus CED projection against NumPy FP64 at minimum, asymmetric and maximum geometry, chunk consistency and overflow rollback. `tests/engine/test_deepseek_v41_oracle.py` records which oracle prerequisites are installed and checks that the probe never reports numerical certification; it is not a decoder test.

Not tested for V4.1: compiled full-prefix versus chunked parity, cache boundaries and numerical parity with a publisher oracle. A missing oracle must be reported as unavailable, never as a parity pass. Open questions are the exact Engram addressing and gating, compressor visibility, candidate ordering and ties, initial and final mHC coefficients and every output-visible quantisation step.
