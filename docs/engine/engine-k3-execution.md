# K3 Execution

`openagent/adaptive_engine/k3_execution` is an original implementation of the Kimi K3 text decoder and its MoonViT3d image tower. It is written from the pinned publisher source, not imported or copied from it. Pinned revision: `f831ab66814297da540d832a5235f8e904f29d06`. Sources used:

- [Text source](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/modeling_kimi_linear.py)
- [MoonViT3d and projector source](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/modeling_kimi_k3.py)
- [Model config](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json)
- [Image processor](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/kimi_k3_vision_processing.py), [media utilities](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/media_utils.py) and [preprocessor config](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/preprocessor_config.json)

Equivalence with the publisher's BF16 execution is not established by default; see Numerical limits.

## Facade and libraries

```python
model = K3Execution(
    config, tensors, library=kimi_library, max_bytes=budget,
    operators_library=tensor_ops_library,
    attention_library=k3_attention_library,
    mxfp4_library=mxfp4_library, expert_provider=provider,
)
logits = model.forward(token_ids)  # numpy.float32 [N, vocab]
state = model.snapshot()
model.restore(state)
model.reset()
position = model.position
model.close()
```

Library paths are explicit. Nothing is compiled, downloaded or silently replaced by a fallback. Optional library paths default to `library`, so one combined binary works. The executor needs the native Kimi matrix, attention and KDA ABI, the shared `NativeTensorOps`, and the `attention.c` symbols in this package (compressed and paged softmax, grouped routing, vision GELU, complex-pair RoPE). Packed experts also need the `NativeMXFP4` ABI.

`K3Config` is an exact equation schema, not a permissive reader of vendor configs. `tensor_shapes(config)` defines the publisher-name inventory. FP32 tensors must be finite, contiguous and of exact shape; unknown or extra tensors fail. Packed expert tensors are U8 `.weight_packed` and `.weight_scale` pairs. Owned arrays are immutable copies. The config and the owned tensor bytes enter the snapshot identity, and an external expert provider adds its own identity (its immutability contract, not a hash of the whole bank). `vision=K3VisionConfig(...)` adds the MoonViT3d and patchmergerv2 schema.

Token IDs are a one-dimensional integer array of 1 to 4096 entries per call, which is the prefill chunk limit, not the context limit. `forward` returns logits for every input position; image expansion changes the count. Forward and restore stage state and commit atomically. Snapshots are detached and contain all latent pages and KDA state. Reentrant calls are rejected before any coercion or provider callback, and a closed executor rejects forward, reset, snapshot, restore, position and encode. `close()` is idempotent, releases owned library handles and never closes a caller-owned expert provider. Memory budgeting estimates arrays, native scratch and leased experts, not process RSS.

## Decoder

- An explicit MLA/KDA layer schedule, a final global MLA layer and a dense prefix.
- Row-tiled native projections for large dense, shared and vocabulary matrices (matrix columns up to 65,536, rows up to 1,048,576).
- Compressed MLA query and KV projections with projection RMS norms and a full output gate. Limits: heads at most 128, Q/K width at most 512, value width at most 256, latent rank at most 65,536.
- The cache stores the normalised latent plus the shared key coordinates in 256-token pages (`[tokens, kvrank+rope]`), not expanded per-head K/V. Nothing is allocated at full capacity on reset, and transaction forks share immutable pages. Capacity can be set up to 1,048,576 tokens; memory grows with use and is subject to byte admission. Attention is evaluated exactly, so this is not a long-context throughput claim.
- `mla_mode="publisher-expanded"` (default) expands each latent page through the KV projection into FP32 K/V before scoring and value aggregation, following the publisher's projection order. The expanded buffers are page-local and counted in the byte estimate. `mla_mode="compressed"` instead projects the NoPE query into latent space through each head's key-expansion transpose, accumulates weighted latents with a native online softmax, and applies the value projection afterwards. That reassociates floating-point operations.
- `rotary_mode="publisher-none"` (default) follows the pinned source, in which `rotary_emb=None`: the named rope coordinates are not rotated. `split-half` rotates them by explicit token positions and theta and is not a publisher mode.
- Native KDA recurrence with publisher-shaped depthwise taps, decay lower bound -5, beta sigmoid, full output gate and dimension-based query scaling. KDA heads at most 128, dimension at most 256, kernel at most 64.
- Native SiTU gate/up saturation in dense, routed and combined shared MLPs.
- Publisher grouped routing: sum the top two corrected scores per group, choose groups, mask expert candidates, take expert top-k. The original sigmoid scores give the weights, renormalised when top-k exceeds 1 and then scaled. Ties fail closed, and non-finite scores or weights are rejected.
- Routed experts go through a latent down projection, weighted aggregation, then latent RMS norm and up projection. One combined shared MLP works in the original hidden space.
- Rank-two `(1, hidden)` residual queries, block-boundary prefix capture and native AttnRes for attention, MLP and final aggregation. The residual norm gain and query are multiplied in FP32 first and the product is passed to the native operator with unit gain, matching the source's rounding boundary.
- Text norm, sigmoid, SiTU, AttnRes and optional rotation use the shared native operators.

## Packed experts

`expert_format="e2m1-low-first-e8m0-g32"` selects `NativeMXFP4.matvec`: row-wise E2M1 codes, low nibble first, E8M0 scales per 32 weights. The native reductions read packed bytes without dense expansion. Shared, dense, attention and vision arrays stay FP32. A packed scale byte of 255 fails closed. The hidden latent and expert intermediate sizes must be multiples of 32.

Without a provider the tables are owned resident copies. With `expert_provider`, the caller's tensors must omit every routed expert bank entry. The provider supplies `identity`, `max_expert_bytes`, exact full-name `tensor_shapes` and a context-manager `lease(layer, expert)` that returns six read-only contiguous U8 tables (`w1`, `w3`, `w2`, each with `.weight_packed` and `.weight_scale`). One expert is leased at a time, a lease failure rolls back the whole forward, and the caller keeps the provider's lifecycle.

`MappedMXFP4Experts(spans, max_expert_bytes=...)` is an on-demand mmap provider. `PackedTensorSpan(path, offset, shape)` gives absolute payload offsets including any SafeTensors header. The constructor checks the inventory and file extents; selected tables are mapped read-only and unmapped after the matvecs. File stamps are checked before and after each lease. They detect ordinary modification only, not authenticity or a deliberate same-stamp change. Shard and header parsing belongs to checkpoint integration.

## Vision and media

`K3VisionConfig` defaults to the bias-free pinned MoonViT3d: hidden 1024, intermediate 4096, QKV 1536, 12 heads, 27 layers, patch 14, spatial 64x64 and temporal 4, 2x2 merge, text width 7168. `vision_tensor_shapes` lists patch embed and projection, position embedding, per-layer norms, `wqkv`, `wo`, `mlp.fc0` and `fc1`, the final norm and patchmergerv2 `mm_projector.proj.0`, `proj.2` and `post_norm`.

The tower runs a flattened native patch convolution, learned spatial position embeddings with half-pixel, edge-clamped bilinear interpolation, fixed temporal sin/cos, native x/y-interleaved complex-pair 2D RoPE, non-causal attention isolated per media item, RMS pre-norm blocks, tanh GELU, a final norm, 2x2 spatial packing with a temporal mean over all frames, and the patchmergerv2 projection (erf GELU, final projection, RMS post-norm). The tower's RMS epsilon follows `nn.RMSNorm(eps=None)` for FP32.

`encode_media(pixel_values, grid_thws)` returns projected per-media sequences without touching the text cache. Patches are finite contiguous FP32 `[sum(t*h*w), 3, patch, patch]` and grids are integer `[media, 3]`. Time is at most the configured 4, height and width at most 512, and divisible by the merge kernel.

`forward(ids, pixel_values=patches, grid_thws=grids, media_token_id=id)` runs the tower and projector and expands each placeholder into its feature sequence, one media item per placeholder in order. Position IDs address the expanded tokens. `forward(ids, images=[...], media_token_id=id)` also applies the pinned still-image processor to PIL or uint8 RGB/RGBA images: bicubic resize, size limits, padding, 0.5 mean/std, patch order and compositing of transparency over an 8-pixel chessboard (255/180). This path needs Pillow, which the package does not install. `projected_media` accepts one precomputed row per placeholder. Placeholder IDs and counts, grid-derived expansion, cache capacity and position IDs are checked before the tower runs, and the tower and preprocessing draw on the remaining transaction budget. Missing, conflicting or mismatched media fails before commit.

Video is accepted only as decoded frames. `k3_execution/video_input.py` (`K3VideoInput`, `prepare_media`) takes selected frames and timestamps, requires uniform sampling because the tower encodes frame indices, and applies the image transformation to each frame. The pinned image processor defines no video sampling policy, so the package includes no video decoder or sampler.

## Numerical limits

The default execution uses native FP64 accumulation, and several steps are not shown to match the publisher's BF16 results: optional compressed-MLA reassociation, SiTU and AttnRes rounding, spatial interpolation, temporal pooling, KDA gate rounding and FLA chunk and recurrent precision. The exact FLA safe-gate formula and L2 epsilon need a pinned numerical contract. MXFP4 nibble handling, exceptional scales and accumulation order need publisher parity that config and header shapes cannot show.

`require_publisher_exact=True` is an explicit mode. It requires a `K3BF16Arithmetic` instance and a pinned `K3ExactEvidence` from whole-model comparison, and construction fails without both. The class attribute `published_checkpoint_supported` is `False`.

Not supported: batch, padding and packed text masks, training, tied embeddings, alternative activation, tower or projector families, conversion of non-expert BF16 checkpoints, and automatic checkpoint or tokenizer loading.
