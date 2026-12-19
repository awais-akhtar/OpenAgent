# Publisher Checkpoint Loading

`openagent.adaptive_engine.publisher_checkpoint` maps the tensors of two published checkpoint families (`kimi_k3` and `deepseek_v41`) from local SafeTensors files into explicit, named tensors with bounded memory. It converts real tensor payloads (BF16, FP8, MXFP4 and similar) to FP32 or to repacked MXFP4 arrays, and can lend selected experts, Engram rows and FP8 projection tiles on demand. It does not register a decoder, fetch weights or run remote code. Every report and payload reports `inference_supported = False`; running the model is the job of the execution packages ([K3](engine-native-kimi-k3.md), [V4.1](engine-v41-execution.md)).

## Facade

```python
from openagent.adaptive_engine.publisher_checkpoint import PublisherCheckpoint

checkpoint = PublisherCheckpoint.open(
    directory, family="kimi_k3", max_metadata_bytes=256 * 1024**2,
    max_tensors=1_000_000, max_shards=4096,
)
report = checkpoint.report
payload = checkpoint.load(
    targets=("k3.text.layers.1.moe.experts.0.gate",),
    max_weight_bytes=128 * 1024**2,
    output_encoding="mxfp4-e2m1-g32-ue8m0",
    max_chunk_bytes=1024**2,
)
for block in checkpoint.stream(
    targets=("k3.text.layers.1.moe.experts.0.gate",),
    output_encoding="float32", max_chunk_bytes=1024**2,
):
    stage(block.target, block.shape, block.offset, block.payload)
```

`open` reads only metadata (config, index, shard headers) and requires `family` to be `kimi_k3` or `deepseek_v41` and to match the config's `model_type`. `PublisherCheckpointService.load(directory, family=..., max_weight_bytes=..., ...)` opens and loads in one call.

`report.contracts` lists, per tensor, the exact source names, logical shape, conversion encoding and execution target. `report.unsupported` lists missing, mismatched and unmapped tensors, and `report.execution_gaps` lists remaining coverage limits. By default, `load` and `stream` reject the whole inventory if any mapping gap exists. Passing an explicit unique `targets` sequence admits a subset without removing the gaps from the report. Unsupported configuration schemes raise `UnsupportedPublisherContract`, malformed structures raise `ValueError`, and exceeded budgets raise `MemoryError`. Loaded arrays are owned, read-only NumPy arrays. The config digest is the SHA-256 of the local config bytes; it does not authenticate a publisher revision.

## Tensor mapping

Shapes are derived from the published configuration; nothing is guessed. Other naming profiles (for example exported Hugging Face or tensor-parallel layouts) are not aliased: a local index must supply exactly the expected names and shapes.

**Kimi K3** requires outer `kimi_k3` / `KimiK3ForConditionalGeneration`, a nested `kimi_linear` text config, untied embeddings, a one-based hybrid schedule ending in an MLA layer, and a dense prefix. Mapped groups:

- embedding, final norm, attention-residual norm and query, `lm_head`;
- per layer: MLA query and KV low-rank weights, norms, output and optional gate; KDA Q/K/V, rank-3 convolution weights, `A_log`, `dt_bias`, decay projections, beta, gated norm and output; input and post-attention norms, `self_attention_res_*` and `mlp_res_*` (residual queries keep shape `(1, hidden)`);
- dense-prefix MLP, and for MoE layers the router, correction bias, routed-expert latent projections and norm, a combined shared MLP, and `experts.<e>.w1/w3/w2` mapped to gate, up and down without stacking;
- the bias-free vision tower (patch embedding, rank-3 position embedding, encoder blocks, final norm) and the projector (`mm_projector.proj.0`, `proj.2`, `post_norm`).

**DeepSeek V4.1** requires `deepseek_v41` / `DeepseekV41ForCausalLM`, a nested `deepseek_v41_text` config, explicit compression ratios (including MTP accounting), per-layer source inventories, and FP8 32x32 UE8M0 plus FP4 expert configuration. Mapped groups:

- `embed.weight`, `norm.weight`, `head.weight`;
- `layers.<i>.attn.wq_a/wq_b/wkv/wo_a/wo_b.weight` with `.scale`, norms and the attention sink (`wo_a` keeps its stored block-diagonal rank-2 shape);
- `layers.<i>.ffn` gate weight and biases, shared experts, routed `experts.<e>.w1/w3/w2.weight` and `.scale`;
- hyper-connection tensors `hc_attn_*` and `hc_ffn_*`;
- compressor, index and Engram tensors only at the layers the config assigns them to;
- window-only DSpark stages under `mtp.<stage>`, vision weights, the aligner, and the `image_start`, `image_end` and `image_newline` tensors.

Unknown hash auxiliaries stay reported as gaps and are neither inferred nor dropped. The K3 rules follow the publisher's `modeling_kimi_linear.py` and `config.json` at revision `f831ab66814297da540d832a5235f8e904f29d06`, and the V4.1 rules its `convert.py`, `model.py` and index at revision `2cba9e42aa026125f3ed06c6d98c1db82f7ca027`. The mapping was written from those files and from header-only range reads of a few shards; a header survey of every layer and shard was not done, and a model-source hash is not attested.

## Conversion and bounds

F32, F16 and BF16 convert to finite FP32 in bounded flat chunks. MXFP4 inputs are U8 packed `(rows, columns/2)` for K3 (U8 scales `(rows, columns/32)`) and I8 packed bytes with `F8_E8M0` scales for V4.1 experts. Nibbles are adjacent low and high E2M1 values and E8M0 scales use bias 127; code 255 and non-finite results are rejected. FP8 linear weights use one UE8M0 scale per 32x32 tile; Engram tables use one scale per row and 32-column group. E4M3 subnormals and top-exponent finite values decode, and NaN is rejected. The optional packed output is 17-byte row-group records (scale byte plus 16 code bytes), the local MXFP4 matrix format, produced by repacking stored bytes without requantising. K3's Situ activation is not compatible with the existing SwiGLU expert backend.

Header extents, overlaps, holes and all shards are checked before any payload is admitted. Files are read by range, one descriptor at a time, with no mmap in the base loader, no whole-shard read and no whole-expert-stack allocation. Metadata limits and chunk limits are separate budgets. The materialisation budget covers output arrays and conversion headroom, not Python metadata, allocator overhead or process RSS. The conversion itself is a Python loop and is not tuned for throughput.

`load` returns nothing on failure. `stream` yields blocks as they convert, so a late failure can occur after earlier blocks were yielded; consumers should stage blocks and publish only after the iterator is exhausted. File stamps detect ordinary modification but not a malicious overwrite that preserves the stamp. Checkpoint directories must be immutable.

## Selected Engram rows

`checkpoint.read_embedding_rows(target, row_ids, max_output_bytes=..., max_rows=4096, round_to_bfloat16=True)` reads only the requested rows of a row-scaled FP8 table. IDs must be Python integers inside the table; duplicates keep their order. By default values are dequantised and rounded to BF16 (ties to even) and returned as read-only FP32; `round_to_bfloat16=False` keeps the FP32 result. Rows are staged until all reads succeed. The method does not hash tokens or look up Engram addresses.

## V4.1 profile and payload

`v41_publisher_profile(checkpoint.config, capacity=...)` returns an immutable description of the backbone: attention and index head widths, low-rank sizes, grouped output geometry, mHC stream count, normalisation constants, YaRN parameters, per-layer cache owners, expert counts and widths, routed scale, activation limit, and the routing policies. `V41EngramProfile` carries Engram layer IDs, row counts, n-gram order, heads per order, head width, vocabularies and padding ID. Capacity must fit the publisher context. Compressed layers need earlier or same-layer KV and index sources with the same compression ratio. Window layers use the base rotary frequency without YaRN; compressed layers use the compressed rotary base.

The publisher's storage precisions are FP8 E4M3 with UE8M0 group-32 scales for window KV, FP4 E2M1 with E4M3 group-16 scales for compressed KV, and FP4 E2M1 with UE8M0 group-32 scales for index keys and queries. The profile records them as a contract; the equation executor does not implement all three.

`checkpoint.load_v41_execution_payload(capacity=..., max_weight_bytes=..., max_chunk_bytes=...)` (also on `PublisherCheckpointService` with a directory argument) returns a `V41ExecutionPayload`: the profile, the untouched publisher config and digest, contracts, gaps, and read-only FP32 arrays under their source names. A resident quantised weight and scale pair becomes one dequantised weight. With the default `use_providers=True` the Engram tables and routed FP4 expert banks (backbone and MTP) are not loaded; they are exposed through providers instead. With `use_providers=False` everything is materialised in FP32, which exceeds typical laptop memory. Resident attention, shared-expert, MTP and vision weights can still exceed `max_weight_bytes`.

## V4.1 providers

Providers lend bounded, owned, read-only arrays inside a `with` block. Each rejects nested or concurrent leases and closing during a lease, and checks file stamps before and after use. Their `identity` hashes metadata and stamps, not tensor content. Arrays kept after the lease are outside the budgets and must not be reused.

```python
prepared = checkpoint.load_v41_execution_payload(
    capacity=4096, max_weight_bytes=resident_budget, use_providers=True,
    max_expert_bytes=64*1024**2, max_chunk_bytes=1024**2,
    max_engram_bytes=4*1024**2, max_engram_rows=4096,
)
with prepared.engram_provider.lease_rows(
        "layers.1.engram.embed.weight", selected_hash_rows) as tables:
    rows = tables["layers.1.engram.embed.weight"]
with prepared.expert_provider.lease(0, selected_expert) as tables:
    codes = tables[f"layers.0.ffn.experts.{selected_expert}.w1.weight"]
    scales = tables[f"layers.0.ffn.experts.{selected_expert}.w1.scale"]
with prepared.expert_provider.lease(0, draft_expert, namespace="mtp") as tables:
    pass  # mtp.0.ffn.experts.<id>.w1/w3/w2 weight and scale
prepared.engram_provider.close()
prepared.expert_provider.close()
```

- `V41EngramRowProvider.lease_rows(source, row_ids)` calls the selected-row reader above. `tensor_shapes` reports logical full-table shapes without allocating them.
- `V41PackedExpertProvider.lease(layer, expert, namespace="layers")` yields the six U8 arrays (weight and scale for `w1`, `w3`, `w2`) of one expert in format `e2m1-low-first-e8m0-g32`, with raw nibble bytes and raw E8M0 codes, neither dequantised nor requantised. `max_expert_bytes` bounds those arrays, and `max_preparation_bytes` reports the allowance including chunk headroom (allow at least twice `max_chunk_bytes` on top).
- `V41FP8ProjectionProvider` (`prepared.fp8_provider`) keeps FP8 projection weights as E4M3 bytes with UE8M0 scales. `tile_rows(source)` gives the largest admitted tile and `lease(source, row_start=..., row_count=...)` yields the weight and scale arrays of that row tile. Row starts must be multiples of 32 and only the last tile may be partial. The scale array has shape `[ceil(tile_rows/32), columns/32]`, relative to the tile. Unknown sources, partial blocks, budget overflow and scale code 255 fail before anything is published. `max_projection_bytes` (default 64 MiB) bounds the weight and scale bytes. `wo_a.weight` stays resident because its grouped projection uses an explicit BF16 conversion.

## K3 payload and mmap provider

`checkpoint.k3_config(capacity=..., expert_format=..., include_vision=...)` builds the executor's config without reading payloads: hidden size, vocabulary, hybrid layer types, MLA and KDA geometry, convolution width, dense prefix, expert widths and counts, AttnRes block, RMS epsilon, Situ parameters, routed scale, and expert groups. Vision is `None` unless `include_vision=True`. Projection epsilon, L2 epsilon and rotary mode are runtime equation choices, not claimed publisher constants.

`checkpoint.load_k3_execution_payload(capacity=..., max_weight_bytes=..., expert_format=..., ...)` (also on the service with a directory) maps the generic `k3.text.*` targets to the names `K3Execution` expects. It compares the complete destination table with the executor's `tensor_shapes(config)` before allocating, and raises a typed gap on any difference. With `expert_format="fp32"`, each expert is decoded to `w1/w3/w2.weight`; with a packed format the separate U8 `.weight_packed` and `.weight_scale` arrays are kept. The result, `K3ExecutionPayload`, holds the family, runtime config, tensors, the original `publisher_config` and `config_sha256`, contracts and gaps. No executor is built; the caller passes the payload to `K3Execution` with explicitly supplied compiled libraries, under the equation-execution policy and not as exact publisher admission.

```python
prepared = PublisherCheckpointService.load_k3_execution_payload(
    directory, capacity=4096, max_weight_bytes=non_expert_weight_budget,
    expert_format="e2m1-low-first-e8m0-g32", include_vision=True,
    use_expert_provider=True, max_expert_bytes=selected_expert_budget,
    max_mapped_bytes=aligned_mapping_budget,
)
model = K3Execution(prepared.config, prepared.tensors,
                    library=library, attention_library=attention_library,
                    operators_library=operators_library,
                    mxfp4_library=mxfp4_library,
                    expert_provider=prepared.expert_provider,
                    require_publisher_exact=False)
model.close()
prepared.expert_provider.close()
```

With `use_expert_provider=True`, only non-expert tensors (including vision when selected) are materialised. `K3MmapExpertProvider(checkpoint, max_expert_bytes=..., max_mapped_bytes=...)` lends one expert as six read-only U8 arrays (`w1/w3/w2.weight_packed` and `.weight_scale`). It maps only the selected tensor ranges, aligned down to the OS allocation granularity, never a whole shard. The mapped-bytes budget defaults to the expert budget plus six allocation units. Every expert must fit both budgets before any lease is admitted. Each lease checks shard and metadata stamps, scans scales for code 255 in chunks, admits one lease at a time, and clears the borrowed mapping before unmapping. It builds on `k3_execution.packed.MappedMXFP4Experts`. A retained reference to a leased array becomes invalid on exit. Memory mapping does not defend against a same-stamp hostile modification or concurrent truncation, and it does not bound page-cache use.

### Vision tensors (K3)

Header-only reads at the K3 revision above gave these stored shapes; no weight payload was read.

| Tensor | Dtype | Shape |
| --- | --- | --- |
| `vision_tower.patch_embed.proj.weight` | BF16 | (1024, 3, 14, 14) |
| `vision_tower.patch_embed.pos_emb.weight` | BF16 | (64, 64, 1024) |
| `vision_tower.encoder.blocks.N.wqkv.weight` | BF16 | (4608, 1024) |
| `vision_tower.encoder.blocks.N.wo.weight` | BF16 | (1024, 1536) |
| `vision_tower.encoder.blocks.N.mlp.fc0 / fc1.weight` | BF16 | (4096, 1024) / (1024, 4096) |
| block `norm0`, `norm1`, `final_layernorm` | BF16 | (1024,) |
| `mm_projector.proj.0.weight` | BF16 | (4096, 4096) |
| `mm_projector.proj.2.weight` | BF16 | (7168, 4096) |
| `mm_projector.post_norm.weight` | BF16 | (7168,) |

All 27 configured encoder layers must match these shapes. The policy is RMSNorm, bias-free projections, fixed spatial position storage with bilinear interpolation, `sd2_tpool` merging and `patchmergerv2` with GELU. Temporal positions are computed by the executor and are not checkpoint tensors. `vision_tower_epsilon` defaults to `2**-23`, an FP32 equation choice that is not claimed to match the publisher's BF16 RMSNorm.

## Limits

Not covered by this package: numerical parity for K3 BF16, FLA, Situ, routing and vision; publisher image and token-placeholder processing; any tensor outside the pinned text and vision profile; and unexpected convolution biases, new quantisation fields or alternative inventories, which need new explicit rules. Loading throughput is unoptimised. A separate package, `openagent.adaptive_engine.publisher_loading`, provides the gateway provider (`NativePublisherProvider`) and media-input handling that consume these payloads.
