# Scalable Execution

`openagent.adaptive_engine.scalable_execution` provides model-independent infrastructure for running a decoder whose weights and per-session state do not fit in memory. It supplies a transactional session facade, a durable paged state cache backed by SQLite, a checksum-checked store of packed expert weights, bounded memory pools, and a scheduler that streams expert phases. It does not change the existing engines or `execution_service.py`, and it contains no default model: the caller supplies a planner that does the arithmetic.

## Session facade

A caller-supplied factory creates a fresh `ScalableSession`:

```python
session = ScalableSession(
    executor, session_id, owner, planner, vocab_size=vocab_size,
    create=True, prefix_id=None,
)
logits = session.forward(token_ids, cancelled=cancelled)  # numpy [N, vocab]
checkpoint = session.snapshot()                         # durable prefix handle
session.restore(checkpoint)                             # atomic session rollback
session.release_snapshot(checkpoint)                    # explicit pin release
session.reset()                                        # atomic empty state
session.close(preserve_durable_session=False)
```

`planner(tuple[int, ...])` returns `ExecutionPlan(steps, finish, scratch_bytes)`. Each `DispatchStep(key, callback)` calls `callback(context, packed_memoryview)` while a checksum-checked lease on the packed region `key` is held. A `None` key runs a non-packed phase with `None` as payload. `steps` may be a generator, so routed experts can be emitted after an earlier callback computed the routes. `finish(context)` returns floating-point logits; shape and type are checked, and NaN or Inf is rejected in bounded chunks, before the cache commits. The scratch estimate must include the finite-check buffers (up to 4096 values and a boolean mask). Iterator ingestion, integer conversion, planning, callbacks and output checks run under one active guard.

The lower-level call is `executor.dispatch(session_id, owner, token_ids, steps, finish, scratch_bytes=..., cancelled=...)`.

Callbacks use `context.state` for scratch, `context.cache.read_page(ordinal)` (a context manager) and `context.cache.append_page(token_ids, payload)` for new immutable pages. `context.cache.page_count()` includes staged pages and `context.position` is the committed start position. Every admitted token must be appended exactly once, in order, in groups of at most `page_tokens`. Omissions, extra tokens, wrong byte counts, cancellation and callback failure roll back the whole dispatch.

All persistent adapter state must live in cache pages. Hidden mutable backend state and external side effects cannot be rolled back. Snapshot handles pin their pages until released; reaching the prefix quota is an admission error, and nothing is evicted silently. Generation rollback across separate `forward` calls requires an explicit snapshot.

## State codec planner

`StateCodecPlanner` binds a backend to the cache through hooks:

```python
codec = StateCodec(
    backend_identity=geometry.identity,
    cache_layouts=geometry.cache_layouts,
    create=create_request_local_state,        # (committed_position) -> state
    decode_page=decode_exact_cache_page,       # (state, readonly_view, metadata)
    encode_pages=encode_appended_state_pages, # (state, tokens, page_tokens)
    dispose=release_request_local_state,      # (state) -> None
)
planner = StateCodecPlanner(
    geometry, codec,
    phases=backend_phases,                    # (context, state) -> DispatchSteps
    logits=backend_owned_logits,             # (context, state) -> numpy[N,vocab]
    scratch_estimate=estimate_request_bytes,  # (tokens, max_context_tokens) -> int
)
```

The codec identity and layouts must match the cache contract. For each dispatch the planner creates fresh request-local state and rebuilds it from checksum-checked pages. `CachePageMetadata` gives each page's ordinal, causal position, original token IDs and payload size. The planner then streams backend phases, obtains an owned logits array, and streams encoded new pages into the transaction. Phase and encode generators are closed deterministically, and state cleanup runs before commit; a cleanup failure rolls back. The logits must stay valid after the state is disposed, and a failing `create` hook must free its own partial allocations. No model's snapshot format is assumed portable.

## Geometry and memory admission

`Geometry` records backend identity, hidden and intermediate widths, layer count, attention and KV head counts, head dimension, cache scalar width, context and batch limits, supported packed formats, and one `CacheLayout` per layer. It does not assert that a given native kernel accepts that geometry.

`CacheLayout(kind, bytes_per_token, layout_identity)` states the serialised bytes per token for a layer. Kinds are `dense-kv`, `latent-kv`, `recurrent-state` and `custom`. Only `CacheLayout.dense_kv(kv_heads, head_dim, scalar_bytes, layout_identity=...)` uses the K+V formula; MLA, CSA, mixed and recurrent layers declare their real serialisation. The layout identity covers ordering, numeric format, positional rules and version, and the cache persists every layer layout, not only the total. A token's page is the sum of its layer sizes in an adapter-defined order. Recurrent layers store a per-step snapshot, not a rolling state. `variable_size=True` declares an upper bound, which the generic cache enforces for nonempty payloads while the architecture codec enforces exact frame length.

Separate `Budget` pools cover mapped packed regions, cache read and bind buffers, and dispatch scratch and output. A mapped lease is charged for alignment padding and page-rounded extent. Cache read and bind admission needs twice one page for transient copies. Pools fail fast and release on exceptions. The executor also limits in-flight requests and streamed step count. These are accounting limits on explicit allocations, not an RSS or page-cache cap: Python objects, SQLite internals and third-party kernels are not counted, and trusted callbacks must stay within their reservation.

## Packed storage

`PackedStore(root, regions, mapped_budget=..., storage_roots=...)` takes `PackedRegion(path, offset, size, sha256, packed_format, storage="")` descriptors, and `PackedStore.from_sparse_manifest(...)` adapts an existing sparse manifest. Every region needs a SHA-256. Named storage roots are containment-checked, and the opened file is compared with the shard signature recorded at open. Only the requested aligned range is mapped, never a whole shard. The SHA-256 is recomputed incrementally on every lease, with cancellation checks, and each mapping is released before the next step.

Files must not change while open. The stat and checksum checks do not protect against a privileged writer modifying mapped bytes after hashing. Callbacks must not retain buffer views or native pointers; an escaped Python buffer export raises and keeps its reservation until released, and closing rejects unreleased exports. Raw native pointers are the adapter's responsibility.

## Durable cache and recovery

`DurablePagedCache(directory, geometry, capacity_bytes=..., page_tokens=..., read_budget=..., max_sessions=..., max_prefixes=..., journal_records=..., sqlite_cache_bytes=...)` stores immutable payload blobs, not only metadata. A synchronous (`FULL`) SQLite database in WAL mode journals page data, session positions, reference ownership, quota accounting and a bounded audit journal in one transaction. Reference counts are indexed, so unreferenced pages are deleted without scanning session histories. The directory is locked exclusively per process on Windows and POSIX. There is one writer; threads serialise write transactions, and parallel math or distributed scheduling is not provided.

`create_session(id, owner, prefix_id=None)` forks an immutable prefix without copying payloads. Owner strings gate mutation, checkpoints, reset and release, and must come from the caller's own authentication, which this package does not provide. A prefix handle binds the whole causal chain, not isolated token chunks. Appends allocate new pages instead of changing a shared tail; short pages are allowed and there is no tail coalescing or automatic eviction of live sessions.

Reopening the directory recovers committed sessions from the WAL. Metadata, shape, reference and capacity checks run at open, and payload and causal-chain hashes are checked on each page lease. `sessions(owner)` lists IDs, positions and revisions, and a facade built with `create=False` resumes a session.

`snapshot(destination)` uses SQLite's backup API and fsync, then an atomic rename; the destination must be outside the live cache directory. On POSIX the parent directory is also fsynced; on Windows directory-entry durability is left to the OS. `restore_snapshot(source)` requires an empty inactive cache, checks the layout contract and budgets, and copies records in one transaction. `restore_session` atomically swaps page references to a pinned prefix.

The payload quota is not a disk quota: B-tree overhead, WAL growth, free pages, backups and filesystem behaviour add to it. A commit error from SQLite or the OS can be ambiguous, so a caller should reopen and query the durable revision before retrying a non-idempotent operation. Cancellation is honoured while waiting for the writer and at callback, stream, hash and pre-commit boundaries, but not inside a native kernel, a SQLite commit or a backup.

Related modules in the package: `create_scalable_service` (`serving.py`) wires an executor into a service, and `session_transport.py` moves sessions between caches.

## Kimi K3 bindings

**Expanded-KV hybrid.** `K3HybridSnapshotCodec(native_hybrid, mla_layout="expanded-head-kv-v1", max_payload_bytes=...)` binds the native `NativeKimiK3Hybrid` class, not the dense-only decoder.

```python
codec = K3HybridSnapshotCodec(
    admitted_native_hybrid,
    mla_layout="expanded-head-kv-v1",
    max_payload_bytes=4 * 1024 * 1024,
)
geometry = codec.geometry(max_batch_tokens=8)
session = bind_k3_session(executor, codec, session_id, owner, create=True)
logits = session.forward(token_ids, cancelled=cancelled)

payload = codec.encode_snapshot(admitted_native_hybrid.snapshot())
snapshot = codec.decode_snapshot(payload)
codec.restore(admitted_native_hybrid, payload)  # complete parse before mutation
```

Each frame is one token (`page_tokens=1`), and a read budget of at least `2 * codec.step_bytes` is enough. The codec writes canonical JSON config with its SHA-256, model weight and KDA component identities, a version, the MLA layout and exact array descriptors (name, `<f4`, shape, C layout, offset, extent). Frames carry a magic value, exact length, absolute position and SHA-256. There is no pickle, object dtype, or payload-driven allocation shape, and decode validates everything before the native restore. Each page holds that token's expanded MLA K/V rows plus the KDA matrix and the Q/K/V convolution histories at that position. `K3HybridPlanner` rebuilds a request-local native cache from committed pages and runs the native forward one token at a time. The template's own state is not touched, and it must stay open while sessions are bound. The native hybrid runs its own resident experts, so this binding does not stream expert weights. The layout string is checked against the native array shapes, and a compressed-MLA snapshot is rejected rather than expanded.

**Compressed MLA.** `K3CompressedStateCodec`, `K3CompressedPlanner` and `bind_compressed_k3_session` do the same for the compressed-MLA `K3Execution`. Frames bind the config, weight identity, occupied position, each MLA latent and rotary row, and the KDA state and convolution histories. A fresh executor factory is required, and its template and expert provider remain caller-owned. With `checkpoint_interval=1` the fixed-frame codec is used. With a larger interval, the separate `OAK3C002` variable-frame identity records the interval: every token keeps its MLA rows, while complete KDA matrices and convolution histories are written at interval boundaries and at the last token of each dispatch. Recovery checks each frame's checksum, position and extent and rejects a prefix with no terminal checkpoint, so only whole dispatch endpoints are exposed as prefixes. A single-token dispatch still writes the full recurrence. The two contracts cannot share a cache directory. Admission and read budgets use the full-frame maximum, while the payload quota charges actual bytes. Recovery rebuilds the whole occupied MLA prefix, and scratch admission reserves capacity-sized copies, full frames, logits and the finite-check buffers on top of the native executor's own memory. `encode_model_step` is coupled to `K3Execution` internals and is not a portable codec interface.

**Packed experts.** `K3PackedExpertProvider(config, store, max_expert_bytes=...)` implements the decoder's selected-expert lease. Store region keys are the decoder's expert tensor names from `tensor_shapes(config)`. Each lease maps six read-only uint8 tables, checks them against region sizes, formats and checksums, and releases them after the native call. The provider identity binds the tensor inventory and content digests. Pass it as `expert_provider` to both the template and the factory's `K3Execution`, with only non-expert tensors resident. Concurrent contention for the map budget fails admission instead of waiting, and an optional `cancelled` check runs during leasing and hashing, not inside native kernels.

## Tests

`tests/engine/test_scalable_contracts.py` covers the core contracts and `tests/engine/test_scalable_k3.py` the K3 serialisation and native bindings. The native cases need `OPENAGENT_K3_TEST_LIBRARY` to point at an existing library; the tests never compile one.

## Limits

- Publisher-exact FLA, BF16 and quantisation semantics, native parity, and crash and power-loss recovery are not verified, and no throughput figures exist.
- Native memory reservations are supplied by the caller; the pools do not enforce RSS.
- Architecture-specific planners and measured scratch estimators must be added per model.
- Rolling recurrent state, sparse codecs, asynchronous device transfers and parallel or distributed scheduling are not implemented.
