# DeepSeek V4.1 Native Execution

`openagent.adaptive_engine.v41_execution` holds two native token-to-logit executors for the DeepSeek V4.1 architecture. `PublisherV41Execution` follows the published tensor layout and runs on the payload and providers produced by [publisher checkpoint loading](engine-publisher-loading.md). `V41Execution` is a separate equation graph with explicit, repository-defined tensors; it does not read publisher checkpoints. Both use C arithmetic with Python scheduling and buffer transport, and neither has a Python numerical fallback. For both, `inference_supported` and `published_checkpoint_supported` stay false: no independent numerical oracle has confirmed agreement with the publisher's GPU implementation.

## Publisher text path

`PublisherV41Execution` (`v41_execution/publisher.py`) is the publisher-shaped scheduler. Its contracts come from the architecture and kernel sources of `deepseek-ai/DeepSeek-V4.1-Flash` at revision `2cba9e42aa026125f3ed06c6d98c1db82f7ca027` (`inference/model.py`, `inference/kernel.py`). The arithmetic is original scalar C, not a copy of the reference.

**Native operations.** Operations 16 to 26 of the composition library implement:

- learned-scale mHC (pre, post and comb source ordering, an epsilon-offset pre term, an initial row softmax with column normalisation, then fixed Sinkhorn sweeps with an epsilon denominator);
- YaRN on adjacent trailing channels with inverse output rotation;
- multi-head shared latent attention with K equal to V and zero-value sinks;
- weighted rectified index scoring and candidate selection that pins the newest block;
- signed-square-root Engram gates;
- sqrt-softplus routing, and clipped SwiGLU with the route weight applied before the down projection;
- operation 26: BF16 nearest-even casting and the publisher's roundtrips: FP8 with UE8M0 scales at group 32 for window KV, FP4 E2M1 with E4M3 scales at group 16 for compressed KV, and FP4 with UE8M0 at group 32 for index keys and queries, each with the pinned scale floors. The private FP4 codec and the block-128 FP8 backend have different contracts and are not reused for these.

The library reports `oa_v41_publisher_contract_version() == 1`, and the publisher constructors require that value, so an older composition library cannot run these operations by accident. The earlier private operations and the version-2 composition ABI are unchanged.

**Scheduling.** The scheduler uses `V41PublisherProfile`, low-rank Q, block-diagonal grouped `wo_a`, delayed per-sublayer input mixing, learned final FFN pre coefficients, the configured KV and index ownership, and complete compression groups. Compressed KV and index keys rotate at the group's first position. Each token has its own causal local window and the compressed entries that are complete for it; incomplete groups persist across calls. Index sources pass selections to their consumers within each token. The final RMSNorm and the untied head produce logits for each incoming token without rerunning history. Selection ties go to the lower index, a local choice that is not shown to match GPU `topk` tie behaviour.

**Construction.** `PublisherV41Execution.from_payload(payload, arithmetic, library=..., max_bytes=...)` takes a `V41ExecutionPayload`. Contract targets resolve to the payload's original source names, with no renaming. `arithmetic` supplies an immutable `identity`, `linear(source_name, input)`, `cast(row)`, `roundtrip(row, encoding)` and, when needed, `engram_rows(layer, token_history)`. The direct constructor accepts a target-name provider with `tensor`, `linear`, `cast`, `roundtrip` and optional `engram_rows`. Returned buffers are copied and checked for finite values and exact extents.

`NativePublisherV41Arithmetic(payload, execution_library=..., mxfp4_library=..., tokenizer=... or compressed_ids=..., max_bytes=...)` is the concrete arithmetic. Routed experts come from `payload.expert_provider` as six-array packed leases and go through the native MXFP4 matvec, with group-32 FP8 activation roundtrips before quantised projections and BF16 rounding at model boundaries. Non-expert FP8 projections use aligned row leases from `payload.fp8_provider` and `fp8_projection.c`, which multiplies E4M3 bytes by UE8M0 tile scales directly. The kernel allocates output staging only, not a dense FP32 weight matrix. Supply `fp8_library` or include that ABI in the composition library. Dot products accumulate in FP64, whereas the publisher's GPU kernel uses FP32. `wo_a` is cast to the publisher's BF16 grouped representation.

**Engram.** Compressed-token normalisation follows the pinned normalisation sequence using the `tokenizers` package; an explicit compressed-ID map is also accepted. Hash parameters are per-layer PCG64 odd multipliers and ordered, non-reused prime bucket sizes from `sympy.nextprime`, with checked offsets. A native uint64 hash XORs newest-first look-backs into bucket rows, and `payload.engram_provider.lease_rows` reads only the selected rows. `tokenizers` and `sympy` must be installed when tokenizer-derived maps or prime metadata are used.

**State.** History commits only after the whole incoming call yields finite logits, so a failed call leaves the history and attention caches unchanged. Providers must be immutable with respect to the supplied token history. `forward`, `reset` and `close` are serialised and reentrant mutation is rejected. Window, compressed and index rows are kept as `PackedPublisherRow` byte buffers with explicit encoding and scale bytes and are decoded transiently during attention; pending compressor groups stay FP32. Admission estimates cover staged and committed cache rows and output allocation. They are not an OS memory quota: provider weights, provider scratch, Python objects and library overhead need separate budgets, and peak memory has not been measured.

`snapshot()` returns an immutable `PublisherV41Snapshot`. `restore()` checks identity, token ranges, source-only global and index inventories, local lengths and pending-group remainders before replacing state. `publisher_checkpoints.py` adds a separate bounded on-disk codec for this packed state. The arithmetic object closes its own native handles but only borrows the loader providers, so a service factory must close the model and the arithmetic together.

Image-aware forward passes, the image processor and DSpark speculative generation are in the publisher execution modules and CLI. An optional distributed projection bank exists in the publisher modules; it does not provide sharded full-model loading or distributed sessions.

## Equation graph (`V41Execution`)

`V41Execution` is a bounded graph over explicit FP32 tensors and trusted native libraries. The implementation is not an alias of the V4 decoder and does not load publisher checkpoints.

```python
model = V41Execution(config, tensors, libraries=libraries,
                     engram=layer_descriptors, compressed_ids=vocabulary_map,
                     max_bytes=64 * 1024**2)
logits = model.forward(token_ids)  # numpy.float32 [incoming_tokens, vocabulary]
saved = model.snapshot()          # V41Snapshot(identity, tokens, cache)
model.restore(saved)
model.reset()
model.close()
```

### Inputs

`V41Config(schema='openagent.v41.composed-equations.v1')` is the only accepted schema. The caller supplies exactly the inventory that `tensor_shapes(config)` returns: finite, contiguous FP32 arrays, matrices as `[output, input]`, with no implicit transpose, fusion, padding, tying, bias inference or name translation. Admission ceilings are: hidden width a multiple of 16 from 16 to 16384 (5120 included); vocabulary up to 1,048,576; intermediate width up to 65,536; context capacity up to 1,048,576; experts up to 4096; layers 2 to 64; residual streams up to 8. A single native call is limited to 268,435,456 elements, so larger matrices are split into output-row tiles, each with a complete input-width dot product. Inconsistent geometry is rejected before allocation; these are ceilings, not a promise that every combination fits the byte budget.

`libraries` is a dict with `execution` (built from `v41_execution/kernels.c`) and `quant` paths to trusted, separately built libraries. Nothing is built or registered automatically. The composition ABI must be version 2, which includes the retrieved-hash entry point; version-1 libraries are rejected. An `engram` library is needed only for layers with a legacy descriptor, and a legacy `mhc` key is accepted but unused. Every layer needs an Engram descriptor with matching streams and width, including its hash seeds, multipliers, table metadata, scales and projections. `compressed_ids` maps token IDs to the Engram vocabulary. Large widths need retrieved Engram, since the resident-table primitive only supports width 256.

### Equations

Dynamic-width mHC runs in the composition library: full-stream RMS, an affine prediction of H, sigmoid A and C, positive B with fixed Sinkhorn sweeps, full B-X mixing and delayed A reduction. The implementation is not tiled across streams. Embeddings are repeated over the residual streams, gated Engram deltas are added, mHC coefficients are predicted, and attention runs on the stream mix of the previous coefficients. The commit applies the current residual mixing and injection and delays the current input coefficients to the next block. Attention and MoE are separate depth steps, and mHC depth resets per token. The final head applies explicit final stream coefficients, a weighted RMSNorm, a projection and a bias.

Attention puts the causal sliding-window local K/V and the complete compressed global entries under one softmax. Encoder Full layers project their own mixed input and decoder Full layers project the final encoder representation. Reuse keeps the source and selection of the same phase; Reindex refreshes the selection against that source, and a decoder Reindex is limited to the Full layer's candidate blocks. Entry scores and block maxima break ties toward the lower index. Channel-wise compression softmax covers complete ratio blocks only, and index keys come from unrotated pooled entries. Local Q/K and global Q use interleaved trailing-channel RoPE at the token position, and pooled global KV uses the block's last-token position. These are conventions of this fixture and not claims about the publisher's layout.

With `cache_policy='fp4-all-projected-v1'`, local rotated K, local V and rotated pooled global KV are stored with the private E2M1 codec (scales per 16 channels, tiles of at most 512 channels) and decoded for attention. Global KV serves as both key and value. Index keys, compression inputs and gates stay FP32. Quantisation happens when an entry is created and never uses scales that depend on later tokens. This implementation is not the publisher's mixed-channel cache format.

MoE uses sqrt-softplus affinity, corrected top-k selection, uncorrected normalised route weights and an explicit route scale. Routed and shared experts use clipped SwiGLU with a positive activation limit, and one shared expert is always added. Hash and group routing are not inferred. Index top-k uses a bounded worst-first heap with lower-index tie-breaking.

### Retrieved Engram

For a large-width layer the descriptor has `kind='retrieved'`, `dim`, `branches`, `vocabulary`, `pad`, `epsilon`, `heads`, `key`, `value`, `query_scale`, `key_scale`, `provider` and a nonempty immutable `revision`; `weight_budget` optionally caps resident Engram projection weights. Projection shapes are `[branches, dim, memory]`, `[dim, memory]` and `[branches, dim]` (both scales), where `memory` is the sum of the head row widths. Each head states `order`, `width`, `rows`, `seed`, `multipliers`, `table_id` and `row_format`. Orders 2, 3 and 4 must all appear, with four uint64 multipliers per head. No full table is loaded.

The C hash is the seed XOR the uint64-wrapping products of chronological n-gram IDs and the multipliers, modulo the head's row count. Missing prefix tokens use the compressed-vocabulary pad ID, and the session keeps only the last three compressed IDs. The provider implements `fetch_rows(requests)`, where each request is `EngramRowRequest(head, table_id, row, width, row_format)`; it returns one `RetrievedEngramRow(request, payload)` per request in the same order and performs I/O only. `row_format='fp32'` needs a contiguous FP32 `[width]` payload. `'local-fp4-block16-v1'` needs `PackedEngramRow(codes, scales)`: `width/2` low-nibble-first E2M1 bytes and `width/16` unsigned E4M3 scale bytes, with width divisible by 16. This encoding is private to the repository and is not the publisher's embedding-table layout.

Hashing, row decoding, key and value projections, per-branch RMS normalisation, query and key scaling, sigmoid gating and delta generation are done in C. A provider failure, a row of the wrong identity, extent or encoding, or a native arithmetic failure prevents the history commit. The declared revision and table metadata enter the snapshot identity, but the facade cannot confirm that a provider is honest about its revision. Fetched rows are not stored in snapshots.

### State and recovery

Only incoming tokens execute on each call; caches and Engram sessions are staged from the committed state, and history commits only after successful execution and a finite result. Native, iterator, input and admission failures leave history unchanged. A snapshot carries immutable token history and a digest of the config, composition weights, compressed IDs and Engram weights and hash metadata (including the declared table revision). Local caches keep only the sliding window, completed compression blocks release their pending buffers, and mHC is token-local. Restore checks layer inventories, row extents, values, prefix positions and Engram history before committing. Methods are serialised. A fresh-factory service can use the facade with `NativeExecutionService` and its bounded prompt chunks.

`save_v41_checkpoint(model, destination, max_payload_bytes=...)` and `load_v41_checkpoint(model, source, max_payload_bytes=..., cancelled=None)` give explicit local recovery. Files use bounded JSON metadata, typed row records, identity checks and a SHA-256, never pickle. Saving fsyncs a temporary file before an atomic replace (POSIX also fsyncs the directory), and loading validates the complete file before restoring. The payload limit excludes filesystem overhead and is not an RSS quota.

### Packed experts

`V41PackedExperts` (`packed.py`) consumes `PackedExpertBinding` records and a caller-owned `PackedStore`. Each selected expert has six separately hashed regions (gate, up and down codes and scales) in the private low-nibble-first E2M1 format with E8M0 group-32 scales. Passing `expert_provider` removes the routed FP32 expert banks from the constructor inventory, while shared experts and other projections stay FP32. It requires an `mxfp4` library. Projection runs on the leased bytes without decoding a full expert, and each lease is released before the next. Admission accounts for cache layout, pending compression, index and attention buffers, output rows, weights and selected experts; those estimates have not been measured.

## Limits

- Neither executor is validated against the publisher's numerics. The new native operations have not been compared with GPU rounding.
- The equation graph needs the publisher's exact fused layouts, head geometry, rotary channels, Engram placement and token compression, final mixing and mixed-precision packing to be specified separately; any other schema ID is rejected. It does not relabel itself as the published decoder, and `modes`, the encoder split and all shapes stay explicit.
- Existing standalone CSA2 ownership and index ABIs have narrower width bounds than this graph, so selection and ownership are implemented in the composition library.
- Projection, embedding, head and shared-expert weights are resident FP32 in the equation graph, so admission can reject a full-size model even where its hidden width is supported. Width-5120 execution is implemented but has not been demonstrated on a full model.
- No performance figures exist, and tensor parallelism across the whole model is not provided.
