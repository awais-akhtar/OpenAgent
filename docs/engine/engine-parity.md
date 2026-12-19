# Engine Implementation Boundaries

This page lists, per model identity and per packed format, what the adaptive engine executes and what it does not. It describes execution contracts, not a percentage of coverage or binary compatibility with any other engine. The engine uses its own manifest, state and execution interfaces, and no third-party engine is imported at run time. An identity is an exact `model_type` string: a similarly named model (for example an older dense `glm`) is not an alias.

## Model families

| Exact identity | What executes | Not covered |
| --- | --- | --- |
| `olmoe` | Streamed NumPy decoder; compiled resident FP32 ranges and leased packed INT8-row/Q8_0 C phases, native embedding and head | Further native packed formats, broader checkpoint evidence |
| `qwen3_5_moe_text` | NumPy decoder and compiled resident FP32 decoder with local sharded loading | Packed streaming, production-scale validation |
| `qwen3_5_moe` | Vision blocks of depth 0 to 4, single-merged-image C fixture, exact-wrapper local loader, cached text continuation | General pretrained geometry, spatial positions, raw-image processing, video, full multimodal checkpoints |
| `glm_moe_dsa` | NumPy baseline and compiled resident FP32 decoder with compressed latent state, sparse indexing, default and static YaRN RoPE, tested local sharded loading | Other scaled or partial rotary contracts, packed streaming |
| `glm5_next_text` | Bounded resident C NoPE text execution with KDA, KPool, mHC, dense and MoE layers, transactional caches | Masks, rotary variants, packed streaming, visual wrapper, broad checkpoints |
| `glm5_next`, `glm5_moe`, registry `glm` | Not accepted as native decoders | Visual wrapper and independently specified exact identities |
| `inkling_text` | Resident NumPy/C text execution with full and sliding attention, convolution state, dense and MoE layers | Window-one oracle inconsistency, cutoff ties, masks, multimodal wrapper, packed streaming |
| `inkling_mm_model`, `inkling` | Not accepted as native decoders | Multimodal contract; `inkling_text` is not an alias |
| `kimi_linear` | Bounded NumPy/C token-to-logit execution with KDA/MLA, grouped experts, low-rank Q, tested against a pinned vendor oracle for the fused schema | Published-checkpoint compatibility, broader geometry, packed streaming |
| `kimi_k3` | Dense MLA comparison against the vendor implementation; native hybrid KDA/MLA with latent and shared experts and transactional caches, checked against independent equations | Full-hybrid vendor parity, published checkpoints, multimodal input, MXFP4 execution |
| `qwen4_exp_text` | NumPy and compiled resident FP32 text decoder with linear/QSA attention, PLE, local sharded loading | Packed streaming, non-default RoPE |
| `qwen4_exp` | No visual-wrapper implementation | Visual/text wrapper and multimodal contracts |
| `deepseek_v4` | Bounded resident NumPy/C sliding, CSA and HCA attention, mHC, hash and corrected routing, transactional token-history replay | Optimised compressed KV ownership, cutoff ties, quantised execution, packed streaming |
| `deepseek_v41`, `deepseek_v41_text` | Ownership and projection primitives, hierarchical index equations, local E2M1/E4M3 codec, and the execution paths in [engine-v41-execution.md](engine-v41-execution.md); not accepted as a registered native decoder | Numerical agreement with the publisher implementation |
| `mixtral` | Bounded resident C text decoder with GQA, default RoPE, sliding attention, fused and split expert layouts | Masks, scaled RoPE, packed streaming, broader geometry |

Mixtral's NumPy and resident C decoders are separate paths. The seven Transformers-based adapters run library code and are not independent native implementations. Details are in [engine-native-families.md](engine-native-families.md) and [engine-native-decoders.md](engine-native-decoders.md).

## Packed formats

The engine's execution formats differ from the GGML block-type list, and adding a GGML-style block format does not by itself provide grouped, lattice or floating-block execution.

| Format | Status |
| --- | --- |
| FP32, row INT8 | Executable expert contracts; NumPy and optional compiled CPU paths |
| Row INT4 | Own row contract, compiled nibble reductions; no byte-compatibility claim with other engines |
| Row INT2 | Signed row bit stream, scalar and compiled CPU kernels, OLMoE conversion and gateway integration |
| Grouped INT4 | Signed nibble stream with fixed group-64 identity, scalar and compiled CPU kernels, OLMoE integration |
| Grouped INT3 | Signed bit stream with group-64 scales, scalar and compiled CPU kernels, OLMoE integration |
| E8/IQ3 lattice with transformed activations | Caller-defined E8 codebook, hashed transform contract, scalar and compiled CPU kernels; no persisted-model integration |
| MXFP4 with UE8M0 scales | E2M1/UE8M0 row-group codec, scalar and compiled CPU kernels, OLMoE integration |
| Block E4M3 FP8 | E4M3FN with 128-element blocks and FP32 scales, reference and compiled CPU kernels, OLMoE conversion and gateway integration; other scale encodings are rejected |
| Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 | Own CPU formats with synthetic byte, arithmetic and integration tests; see [Q4_0](engine-q4-0.md), [Q4_1](engine-q4-1.md), [Q5_0](engine-q5-0.md), [Q5_1](engine-q5-1.md), [Q8_0](engine-q8-0.md) |

No GPU packed-format kernel and no general model-quality result follows from these tests. [engine-packed-quantization.md](engine-packed-quantization.md) gives the byte layouts.

## Segment and edge execution

Bounded native components are documented separately: [CED token-to-logit equations](engine-native-deepseek-v41-ced.md), [Engram lookup and gating](engine-native-deepseek-v41-engram.md) and [single-pass mHC](engine-native-deepseek-v41-mhc.md). They are not a composed decoder compatible with the publisher checkpoint. [Kimi K3 checkpoint inspection](engine-native-kimi-k3-vendor-checkpoint.md) reads metadata and reports unsupported contracts without loading tensors; it is not an execution or conversion API. [Rowwise MXFP4](engine-native-mxfp4.md) implements the E2M1/E8M0 scale-32 contract separately from checkpoint admission, and [dense hybrid layers](engine-native-kimi-k3-dense-hybrid.md) extend the K3 fixture while keeping the earlier default schema.

```mermaid
flowchart LR
    Checkpoint[Validated checkpoint and manifest] --> Load[Admitted resident FP32 loading]
    Load --> Embed[Native embedding]
    Embed --> Range[Native OLMoE layers]
    Range --> Head[Native vocabulary head]
    Head --> Commit[Atomic logits and KV commit]
    Commit --> Resume[Identity-bound in-memory continuation]
    Disk[Bounded disk expert store] --> Lease[Selected INT8-row or Q8_0 lease and checksum]
    Lease --> Packed[Native packed expert phase]
    Range --> Packed
    Packed --> Head
```

The compiled OLMoE transaction keeps the previous output and committed KV when anything fails, including the vocabulary head. Resident composed ranges share immutable loaded weights while each session keeps its own state. The leased path keeps packed storage bounded and verifies selected expert bytes before calling C. Python coordinates leases and transactions; it is not a C-owned disk or network runtime. The ABI and snapshots are OpenAgent's own and are not interchange formats of another engine ([engine-segment-abi.md](engine-segment-abi.md)).

See [engine-packed-quantization.md](engine-packed-quantization.md) and [engine-native-segment-execution.md](engine-native-segment-execution.md) for buffers, memory admission and session ownership. Linux, CUDA/HIP and Metal behaviour can only be certified on those platforms ([engine-platform-certification.md](engine-platform-certification.md)); Windows CPU results and skipped tests do not count.
