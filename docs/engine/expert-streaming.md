# Disk-Backed Expert Execution

The adaptive engine can read the selected experts of a mixture-of-experts (MoE) model from local storage on demand instead of holding every expert in RAM. The components are a validated sparse-expert manifest, a SafeTensors packer, a bounded expert store with leases and read-ahead, and a routed SwiGLU executor with several CPU backends. This page examines those components, the OLMoE decoder that uses them, and the operator commands. Measurements are single-machine observations with their conditions stated.

The expert store is a reusable component, not a universal decoder. A model family needs an exact adapter (tensor names, router semantics, attention and state) before it can use it. The families that have one are listed in [engine-model-families.md](engine-model-families.md) and [engine-native-families.md](engine-native-families.md). Dense models need every layer for every token and do not benefit from expert routing.

## Decoder and execution paths

- Independent NumPy decoders exist for Mixtral and the Qwen3.5 MoE text identity ([engine-native-decoders.md](engine-native-decoders.md)); the Qwen path can use a compiled gated-delta primitive. A separate native Qwen3.5 text decoder does its arithmetic in C with resident FP32 weights and transactional hybrid caches, without packed disk-streamed experts.
- The [native OLMoE range executor](engine-native-segment-execution.md) does embedding, layer-range and head arithmetic in C. Its resident loader decodes INT8 experts to FP32 banks, so native arithmetic there does not mean bounded expert residency.
- For large local OLMoE checkpoints, the model gateway can use `NativeLeasedOlmoeCPUDecoder` when `OPENAGENT_OLMOE_NATIVE_LIBRARY` points at the segment executor library. It streams expert payloads from the manifest in INT8-row, Q4_0/Q4_1, Q5_0/Q5_1 or Q8_0/Q8_1 format, splits prompt prefill into 32-token calls, and clears partial KV state on cancellation. Large checkpoints in other packed formats are rejected until a matching consumer exists. This serving adapter has not been run on the large local checkpoints.
- Packed formats: row INT4 ([engine-packed-quantization.md](engine-packed-quantization.md)), [Q4_0](engine-q4-0.md), [Q4_1](engine-q4-1.md), [Q5_0](engine-q5-0.md), [Q5_1](engine-q5-1.md) and [Q8_0](engine-q8-0.md), each with a converter, a scalar reference backend and an explicitly selected compiled CPU kernel. They do not amount to support for all GGUF formats or FP4/FP8 checkpoint layouts.

The JSON conformance report keeps independent Python decoders, resident native ranges and complete native streamed decoders as separate flags.

## Design

```mermaid
flowchart LR
    Router[Backend router: expert IDs and weights] --> Execute[CPU routed SwiGLU]
    Execute --> Lease[Acquire expert lease]
    Lease --> Cache[Bounded RAM LRU]
    Cache -->|miss| Disk[Immutable ranges across named storage roots]
    Disk -->|exact bytes| Cache
    Cache --> Compute[NumPy CPU matrix operations]
    Compute --> Release[Release lease]
    Execute -. advisory next-expert read .-> Cache
```

`DiskExpertStore` validates file ranges under the model directory or a declared named storage root and can verify each payload's SHA-256. Buffered mode reads into a preallocated buffer. Memory-mapped mode creates read-only range views and releases every exported view before closing the mapping. An entry is published only after a complete read. Leased entries cannot be evicted, and when no unleased entry can make room a demand load raises a capacity error instead of dropping an expert.

Read-ahead has configurable worker and queue limits. It reserves payload bytes before submitting work, keeps headroom for the next demand read, and never evicts cached weights, so a wrong prediction cannot displace a useful entry. Speculative I/O runs outside the cache lock and is skipped when it is known not to fit. I/O modes are buffered, mapped and aligned direct reads, plus Linux `uring` through a liburing bridge, which fails explicitly when its dependencies or kernel and filesystem support are missing. The Linux path has not been executed on the development machine (Windows).

The runtime groups a token batch by expert, loads each selected expert once and runs its matrix operations over every token routed to it, preserving router weights and output order. A small transition model records route history, proposes advisory reads and can promote a byte-budgeted hot set. Profiles are stored separately and accepted only when model ID and fingerprint match the manifest.

Expert arithmetic is chosen through `ExpertKernelRegistry`. The built-in backend is deterministic NumPy with FP32 accumulation. A provider can register a compiled backend, which is used only when its dtype and batch capabilities match; a native-SIMD claim is rejected without verified binary evidence. Runtime status lists the selected preference and every registered backend.

`ExpertTierManager` models storage, mapped host, hot host and accelerator residency with separate byte budgets. Promotions are asynchronous, leases and pins prevent eviction, and a failed upload falls back to the best lower tier. The bundled in-memory adapter is a test backend and reports that it does not run experts on a GPU.

The cache budget counts weight payloads, including one being read. Interpreter overhead, temporaries, activations and the OS page cache are extra. Source files must not change while the store is open, and callers must not keep tensor views after releasing a lease.

## Interface

```python
from openagent.adaptive_engine import ExpertRegion

# Each payload contains gate [I,H], up [I,H], down [H,I], row-major.
regions = {
    "layer0.expert0": ExpertRegion("experts.bin", offset=0, size=payload_bytes),
    "layer0.expert1": ExpertRegion("experts.bin", offset=payload_bytes, size=payload_bytes),
}
with engine.open_expert_store(model_directory, regions,
                              capacity_bytes=payload_bytes * 2) as weights:
    output = engine.execute_routed_experts(
        weights, hidden_vector,
        [("layer0.expert0", 0.7), ("layer0.expert1", 0.3)],
        hidden_size=hidden_size, intermediate_size=intermediate_size,
        dtype="float32",
    )
    measurements = weights.status()
```

`engine` is an `AdaptiveExecutionEngine`. The caller supplies dimensions, offsets and router output. The primitive handles little-endian FP32 and FP16 payloads and the row-wise INT8 container, accumulates in FP32, and neither changes routing weights nor substitutes experts. Other formats need their own backend, and shared experts or other activations are not handled.

For a full sparse layer, build an `ExpertLayerBinding` from a family adapter and call `pack_safetensors_experts`. The packer validates the named gate, up and down tensors, keeps their FP16 or FP32 bytes, writes aligned payloads atomically and returns a `SparseExpertManifest`. `open_sparse_expert_runtime` accepts that manifest or its JSON path.

```python
from openagent.adaptive_engine import (
    ExpertLayerBinding,
    ExpertTensorBinding,
    pack_safetensors_experts,
)

binding = ExpertLayerBinding(
    id="block.0",
    hidden_size=hidden_size,
    intermediate_size=intermediate_size,
    experts_used=2,
    experts=(
        ExpertTensorBinding("0", "block.0.expert.0.gate", "block.0.expert.0.up", "block.0.expert.0.down"),
    ),
)
manifest = pack_safetensors_experts(
    "model.safetensors",
    "experts.bin",
    model_id="example",
    architecture="adapter-owned",
    fingerprint="sha256:...",
    layers=[binding],
)

with engine.open_sparse_expert_runtime(
    ".", manifest, capacity_bytes=512 * 1024 * 1024
) as sparse:
    output = sparse.execute("block.0", hidden, [("0", 1.0)])
```

The tensor names are placeholders; an adapter has to take exact names and routing semantics from the target architecture. The packer does not infer them.

## OLMoE decoder

Install the dependencies with `pip install -e ".[engine]"` (or the `full` extra). The OLMoE path targets the `allenai/OLMoE-1B-7B-0125-Instruct` geometry: 16 layers, 64 experts per layer, top-8 routing. `OlmoeConfig` validates the checkpoint and creates the bindings. `pack_olmoe_experts` reads sharded SafeTensors, converts one BF16, F16 or F32 projection at a time to deterministic row-wise INT8 (or another admitted dtype) and writes aligned payloads, so peak memory is one projection plus its quantised copy. It can write one container or place whole experts round-robin across named containers on separate storage roots.

`OlmoeModel` implements embedding lookup, RMS normalisation, whole-vector Q/K normalisation, split-half RoPE, a causal KV cache, grouped-query attention, router softmax, stable top-k, optional top-k probability normalisation, streamed expert execution, residuals, the final norm and the untied head. The gateway exposes it as `olmoe-direct` when `OPENAGENT_OLMOE_MODEL_DIR` and `OPENAGENT_OLMOE_MANIFEST` point to complete local artifacts. The gateway also reads `OPENAGENT_OLMOE_KERNEL`, `OPENAGENT_OLMOE_IO_MODE`, `OPENAGENT_OLMOE_CONTEXT`, `OPENAGENT_OLMOE_EXPERT_CACHE_GB`, `OPENAGENT_OLMOE_STORAGE_ROOTS`, `OPENAGENT_OLMOE_WEIGHT_STORAGE` and the prefetch and native-limit variables in `model_gateway.py`.

```text
openagent-olmoe inspect D:\models\olmoe
openagent-olmoe pack D:\models\olmoe
openagent-olmoe pack D:\models\olmoe --stripe ssd-b=E:\olmoe\experts-b.i8
openagent-olmoe verify D:\models\olmoe D:\models\olmoe\openagent-experts.manifest.json oracle.json
openagent-olmoe generate D:\models\olmoe D:\models\olmoe\openagent-experts.manifest.json "Explain sparse routing." --storage-root ssd-b=E:\olmoe
openagent-olmoe benchmark D:\models\olmoe D:\models\olmoe\openagent-experts.manifest.json "Explain sparse routing." --warmup 1 --runs 3 --max-tokens 16
```

`inspect` parses every SafeTensors header and checks the tensor count. `pack` writes through a temporary container, reports progress and publishes the manifest only after conversion succeeds. `pack --dtype` accepts the formats listed in `olmoe_cli.py` (INT8, INT4, Q8_0, Q4/Q5 and others). `verify` compares greedy token IDs against an oracle file, which is stricter than comparing text. `benchmark` records each run, median and p95 first-token latency, throughput, model fingerprint, I/O mode, cache budget and final telemetry, and does not report a warm page-cache run as storage speed.

The operator CLI runs on CPU only. It rejects `openvino-*`, `torch-*` and `vulkan-*` kernels and `numpy-reference`; the gateway likewise selects a CPU kernel from the persisted format and rejects accelerator kernel settings. The accelerator backends below are libraries with their own tests, not selectable from the operator CLI or the gateway.

### Sessions and snapshots

The decoder can stream target-model token IDs and save compact v2 session snapshots holding only committed KV positions. The execution identity binds loaded dense-weight bytes, expert content hashes and sizes, payload dtype and backend names, and every OLMoE expert region must have a SHA-256 (custom manifests without hashes are rejected). Restore rejects v1 state, identity or geometry mismatches and non-finite values before changing KV, and validates every key and value array before replacing state. Hashes detect corruption, not publisher authenticity.

`OlmoeService` adds a bounded persistent request queue, request IDs, priority and deadline selection, cooperative cancellation, lifecycle and token events, per-request failures and isolated resumable sessions. `OlmoeChatDecoder` keeps one KV snapshot per session and appends only the next user turn after restoring it. Session state has its own byte budget with LRU eviction, and message history allows a full replay after eviction. One decoder request runs at a time. The service bounds session count, conversation characters and buffered events, so a slow consumer can lose the oldest activity events. A decoder must check the cancellation callback between steps. History and snapshots are published only after successful generation.

### Tests and evidence

```text
.\.venv\Scripts\python.exe -m unittest tests.engine.test_expert_store tests.engine.test_adaptive_engine -q
```

The tests compare streamed FP32, FP16 and row-INT8 outputs with resident NumPy references, and cover a one-expert cache, exact reads and hits, leases, eviction, checksums, file boundaries, mapped-view shutdown, parallel read reservations, named storage roots and planner accounting. A generated tiny OLMoE checkpoint exercises the decoder: batched prefill and incremental KV decoding give matching final logits, and the sharded BF16 to INT8 path matches FP32 reference math. A tiny-model test compares logits and greedy tokens with Transformers using explicit quantisation tolerances. `olmoe_validation.validate_olmoe` compares every teacher-forced logit with an injected reference and reports errors, argmax agreement and timings; the independence of the reference is up to the caller. These are component and tiny-model results. A comparison of streaming against resident execution must use the same model, quantisation, prompts, routing and settings, and record first-token latency, throughput, peak memory, bytes read and cache state.

The graph compiler keeps packed GGUF byte sizes under memory pressure, reserves KV memory before weight placement, and requires a backend adapter for storage-backed MoE plans.

## Other backends

**Library MoE families.** Install `.[engine-hf-moe]`. `openagent-hf-moe MODEL_DIRECTORY "PROMPT" --offload-directory OFFLOAD_DIRECTORY` runs a local checkpoint with experts on disk and dense tensors on CPU; `--resident-device cuda:N` needs a real CUDA device. No hub download or remote model code is allowed. These adapters reuse the library's attention, router and generation and have no packed formats or native kernels. The model is created on the meta device and loaded shard by shard, so dense tensors and shard working data still need RAM and an unsharded checkpoint may not fit a small budget. Setting `OPENAGENT_HF_MOE_MODEL_DIR` (and optionally `OPENAGENT_HF_MOE_OFFLOAD_DIR`, `OPENAGENT_HF_MOE_DEVICE`, `OPENAGENT_HF_MOE_MAX_TOKENS`) registers `hf-moe-direct` in the gateway. Output is buffered, not token-streamed.

**Vulkan.** `.[engine-vulkan]` with `vulkan-wgpu` needs a Vulkan hardware GPU and checks adapter identity. Two WGSL passes compute gate/up activation and the down projection, with token rows sharing each expert dispatch. Weights are uploaded per expert and not cached on the device. Arithmetic is FP32, including row-scaled INT8. It was tested on an Intel Arc 140T (driver 101.8132); it is not a tuned INT8 or cooperative-matrix kernel.

**PyTorch.** `.[engine-torch]` with `torch-expert` uses a CUDA/HIP or MPS device found by a real allocation and matmul probe; without one the backend is unavailable and does not fall back to CPU. Experts are transferred one at a time, computed in FP32 with row scales (not a native INT8 kernel), and not cached. A CPU test mode exists for differential tests only. No accelerator run has been made.

**OpenVINO.** `OpenVINOExpertBackend` sends activation vectors and validated file ranges over the worker pipe; the worker reads and checks the expert, builds a SwiGLU graph for the device and keeps compiled FP32 constants in an LRU under a byte budget (driver and compiler memory are extra). INT8-row weights are expanded to FP32 constants. On the development machine the graph ran on an Intel Arc GPU and, with `NPU_COMPILER_TYPE=PLUGIN` (the default driver compiler failed), on the NPU for FP32, FP16 and INT8-row tiny payloads, matching NumPy. Full-model NPU performance is unmeasured. The opt-in test is:

```text
OPENAGENT_TEST_EXPERT_DEVICES=CPU,GPU,NPU python -m unittest tests.engine.test_expert_hardware -v
```

It checks each selected device's reported placement and compares three payload formats with NumPy; a missing selected device fails.

**Compiled CPU.** `.[engine-native]` provides `native-cpu-numba` and `vectorized-cpu-numba` (also selectable with `OPENAGENT_OLMOE_KERNEL`). Code compiles on first use and is cached by Numba. The vectorised kernel lets the compiler reassociate FP32 reductions, so it is not bit-identical to serial accumulation; it keeps finite checks. It matched the public smoke continuation and the differential fixtures, which does not prove identical output for every prompt. No SIMD tuning or full-model speed-up is claimed.

**Linux storage.** `--io-mode uring` needs Linux, a C compiler and the liburing development files. The bridge compiles lazily into a per-user cache and reads with aligned `O_DIRECT` buffers and real ring submissions. One `read_region` call completes synchronously; overlap comes from the store's worker pool, and there is no persistent multi-file queue. See [engine-linux-validation.md](engine-linux-validation.md), [engine-cuda-hip-validation.md](engine-cuda-hip-validation.md) and [engine-metal-validation.md](engine-metal-validation.md); Linux, CUDA, HIP and Metal execution is unverified, and CPU results and skipped tests are not certification.

## Operator commands

**Serving.** `openagent-olmoe-serve` takes a model directory, manifest, kernel and I/O mode (`--io-mode` default `direct`; `--cache-gb` default 4.0). It starts a local JSONL process, not a network listener, accepting submit, cancel, session, clear, status and shutdown commands and emitting request-scoped events. Decoding is serial by default, with dense layers read from the checkpoint (`--weight-storage file-backed`, the only accepted value). `--continuous --batch-size 4 --active-kv-mb 2048` lets independent sessions share dense and expert operations at token boundaries, each with its own attention state; admission is bounded by batch size and active KV memory (excluding weights, expert caches and workspace), and committed snapshots use a separate LRU budget. `--prompt-chunk-tokens` defaults to 32. Cancellation does not publish partial history. Direct reads fail explicitly when the filesystem lacks the required alignment, and the store still checks exact lengths and checksums.

**Thread profiles.** `openagent-olmoe tune MODEL MANIFEST PROMPT PROFILE.json` evaluates thread settings with real generation. A candidate qualifies only if its token IDs match the baseline in every warmup and measured run. The profile stores timings and recommends the best candidate for that workload, written as validated JSON with an atomic replace. BLAS controls are process-wide, so tune only in a dedicated idle process. Session KV is reset before and after measuring. The profile identity includes workload, library and BLAS versions, CPU details, storage mode, cache and prefetch settings and backends, and loading requires an exact match. `--blas-threads N` limits BLAS threads for one operator command and is restored on exit.

**Checkpoint recovery.** `openagent-checkpoint-recovery SPECIFICATION.json --allow-download` is an explicit external transfer, never called by inference. Each entry gives a filename, pinned HTTPS URL, exact size and SHA-256. Bounded parallel range reads are committed in order to a separate recovery file, and range identity, response length and final checksum must match before the checkpoint is replaced. Interrupted prefixes can resume; unidentified fragments are not joined. HTTPS redirects cannot downgrade to plaintext, and a failed full-size file is quarantined before a retry.

## Layer segments

`OlmoeEdge` owns the embeddings, final normalisation and head. `OlmoeSegmentEngine` loads dense weights and expert regions only for a half-open layer range, and each segment session has its own KV state.

```text
token IDs -> edge embeddings -> segment [0, k) -> segment [k, n)
                                                        |
                                          edge final head -> logits
```

Create each engine from the same checkpoint and manifest, one session per segment per conversation, pass each session's `forward()` output to the next, and call `edge.final_head()` on the last. Close sessions before engines. Segment state v2 binds the checkpoint fingerprint, loaded dense values, expert hashes and sizes, range, context capacity and numeric class; restore validates the whole snapshot before changing KV and rejects v1 state. Errors and cooperative cancellation leave state unchanged. This Python path uses NumPy FP32 dense operations and row-INT8 experts and rejects other expert kernels. Callers serialise session mutation.

`write_segment_snapshot(session, stream)` and `restore_segment_snapshot(session, stream, max_bytes=...)` give a portable binary form without pickle: a bounded JSON header, then little-endian FP32 KV arrays written in chunks. Restore checks identity, dimensions, allocation bounds, finite values, exact length and SHA-256 before it changes the session. The checksum detects corruption and does not authenticate the sender. See [engine-segment-abi.md](engine-segment-abi.md) for the C interface and the native snapshots.

## Measurements

All numbers are single runs or short series on one Windows machine, with the OS cache state uncontrolled. They are not benchmarks.

Public checkpoint `allenai/OLMoE-1B-7B-0125-Instruct`, revision `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`, all shards checked against pinned SHA-256 digests. A 21-token prompt and four-token greedy continuation matched a Transformers 4.57.6 BF16 run.

| Quantity | Value |
| --- | --- |
| Row-INT8 container | 1,024 experts, 6,459,228,160 bytes |
| Q8_0 conversion | 1,024 experts, 6,845,104,128 bytes, 116.823 s |
| Q8_0, `q8_0-numba`, 1 GiB cache, 1 BLAS thread | tokens `[19, 5043, 374, 18207]` matched, 25.291 s including load and JIT |
| Row-INT8, NumPy CPU, default BLAS | 81.589 s total |
| Row-INT8, NumPy CPU, 1 BLAS thread | 21.066 s total |
| Row-INT8, Vulkan on Intel Arc, 1 BLAS thread | 34.493 s total |

Operator benchmark, same prompt, four output tokens, one warmup, two measured runs, 1 GiB expert cache, 1 BLAS thread (load and JIT excluded):

| Expert backend | Median first token | Median output tokens/s |
| --- | ---: | ---: |
| NumPy reference | 9.134 s | 0.271 |
| Intel Arc Vulkan | 18.329 s | 0.128 |
| Vectorised Numba CPU | 2.659 s | 1.186 |

Tokens per second includes prompt processing and is not steady-state decode speed. The vectorised first-token samples ranged from 1.761 to 3.557 s. The reference run is BF16 and these runs are FP32 with INT8 experts, so the times are not a like-for-like comparison. The Vulkan runs predate the CPU-only restriction of the operator CLI.

## Limits

- Only the OLMoE decoder is a complete native path from checkpoint to tokens here. Bounded paths for Kimi K3, Inkling text, DeepSeek V4 and V4.1 exist ([engine-parity.md](engine-parity.md), [engine-v41-execution.md](engine-v41-execution.md)) but do not establish full family or published-checkpoint support, and the family inventory excludes several identities (GLM variants other than `glm_moe_dsa`, Inkling multimodal, full Kimi, Qwen multimodal).
- Public-checkpoint evidence is one four-token oracle check per format. No broad quality evaluation or controlled speed comparison exists, and no large-model throughput on a laptop has been shown.
- Accelerator paths (CUDA/HIP, Metal, io_uring on Linux) have not been run on their target platforms. The operator CLI and gateway are CPU-only.
- GGUF import, further quantisation formats, and fused attention and recurrent kernels per family are not implemented.
- Storage latency depends on the device and cache state; a buffered read can come from the page cache and must not be quoted as drive bandwidth.
