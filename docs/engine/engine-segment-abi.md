# Segment/Edge ABI v1

OpenAgent splits a decoder into layer ranges (segments) and the embedding and output head (edges). This page examines the interfaces that carry hidden states between them: a C lifecycle bridge with a Python callback, a callback-free native OLMoE executor, and a binary snapshot format for native sessions. The ABI was designed here from the local `olmoe_segments.py` and `segment_snapshot.py` contracts. The implementation is not compatible with any upstream segment or edge ABI, and no such compatibility has been tested.

## Components

| Component | Source | Does the model arithmetic in |
| --- | --- | --- |
| Callback bridge | `native/segment_bridge.c`, `segments/segment_abi.py` | Python/NumPy (C holds lifecycle and bounded transfers only) |
| RMSNorm primitive | `native/segment_math.c`, `NativeSegmentMath` | C, standalone |
| Native OLMoE executor | `native/segment_executor.c`, `segments/native_segment_executor.py`, `families/olmoe/native_olmoe_segments.py`, `native_leased_olmoe_segments.py` | C |
| Native snapshots | `segments/native_segment_snapshot.py` | Python serialises native buffers |

For the callback bridge, `SegmentBridge.native_range_execution` and `upstream_abi_compatible` are both `False`. Nothing compiles automatically and there is no silent Python fallback.

## Native OLMoE execution

```text
Token IDs -> C embeddings -> C layer range -> C final norm/head -> logits
                                |
                         staged KV cache
                                |
                       publish on success
```

The resident path decodes INT8-row experts to FP32 banks at load time and runs a full range through the head as one C transaction. The leased path (`native_leased_olmoe_segments.py`) keeps FP32, INT8-row or supported GGML block expert payloads in bounded storage. Python coordinates leases, hashes and transactions, and C performs attention, routing, expert products and residuals. No Python callback supplies transformer results.

KV state is copied before work and published only after all layers, the head and the cancellation checks succeed. Cancellation is checked before each layer, before each expert lease and before the head; it cannot interrupt a C kernel that is already running. On failure the previous position and KV state remain, and expert leases are released either way. The interfaces target OLMoE; they do not cover every model or packed format, and there is no network transport.

### Q8_0 experts

Q8_0 manifests select the exports `oa_executor_swiglu_q8_0` and `oa_executor_apply_q8_0`. A library without them rejects Q8_0 before loading the checkpoint; there is no decoded-bank or Python fallback. Each projection is row-major 34-byte blocks (binary16 scale, 32 signed INT8 codes); both widths must be multiples of 32. C decodes scales from their bit fields and takes block dot products directly, keeping only activation and output scratch. Finite negative, zero and subnormal scales and code -128 are accepted. Non-finite scales, wrong lengths, invalid routes and FP32 overflow are rejected before any output is published.

The accumulation uses double block dots with FP32 projection outputs. The numeric class is `c-fp32-dense-double-block-dot-native-q8_0-leased-v1`; INT8-row uses `c-fp32-dense-double-dot-native-int8-row-leased-v1` and Q4_0 uses `...-block-dot-native-q4_0-leased-v1`. Snapshots bind the numeric class, the hashes of the selected experts and the dense-weight identity, and mixed-format compositions are rejected. See [engine-q8-0.md](engine-q8-0.md) for the format.

### FP32 experts

Float32 expert manifests use `oa_executor_apply_f32` (numeric class `c-fp32-dense-double-dot-native-f32-leased-v1`). The payload is the gate `[I,H]`, up `[I,H]`, down `[H,I]` sequence written by the expert packer. The leased store checks each expert's size and SHA-256 before handing it to C, which validates values, routes and dimensions before publishing a staged accumulator. Python holds no decoded bank.

### Composition

`NativeLeasedOlmoeSegmentEngine.compose([left, right, ...])` needs distinct, ordered, adjacent, open leased engines with equal configurations and manifests. It shares their immutable dense buffers and pins their expert stores without copying experts or adopting source sessions. Sources cannot be closed while a composition is live: close sessions, then the composition, then the sources. Native transfer, staging and snapshot limits default to the smallest source limit, and context capacity cannot exceed the smallest source capacity. The reported expert cache is the sum of the sources' caches, not a new allocation.

```python
with NativeLeasedOlmoeSegmentEngine.compose([left, right]) as engine:
    with engine.create_decoder_session(edge) as session:
        logits = session.forward([1, 2, 3])
        saved = session.snapshot_state()
```

A decoder needs full layer coverage and a matching edge. Each call stages all KV buffers once, runs the ranges in order and the head, then publishes position and KV together; any failure or cancellation leaves the earlier state. The composition identity hashes the ordered constituent identities, so a different partition of the same model has a different snapshot identity and no implicit migration occurs.

### Native-state snapshots

`write_native_snapshot(session, stream)` and `restore_native_snapshot(session, stream)` (in `native_segment_snapshot.py`) serialise resident, leased and composed sessions.

```python
with open("run.snapshot", "wb") as output:
    write_native_snapshot(session, output)
with open("run.snapshot", "rb") as source:
    restore_native_snapshot(session, source)
```

The format is the 8-byte magic `OANAT\x00\x01\x00`, a little-endian uint32 header length, canonical JSON metadata (at most 64 KiB), the active-prefix FP32 keys then values, and a SHA-256 over all preceding bytes. The header binds the numeric class, range identity, capacity and position; decoder snapshots also bind the edge-weight identity. The checksum detects corruption and is not authentication. Writing streams the active KV under the session locks without a full-cache copy. Restore rejects wrong identity, dimensions or position, non-finite values, truncation, checksum failure and trailing bytes before it changes state, charges the wire length and the full-cache staging against `max_bytes` and the engine snapshot budget, and zeroes the inactive KV. These are local files, not a network protocol.

### Build and tests

```text
cl /nologo /W4 /WX /LD openagent/adaptive_engine/native/segment_executor.c /link /OUT:segment_executor.dll
.\.venv\Scripts\python.exe -m unittest tests.engine.test_native_segment_executor tests.engine.test_native_segment_adversarial tests.engine.test_native_olmoe_segments tests.engine.test_native_leased_olmoe_segments -v
```

The tests compile the C source and compare outputs and KV state with independent NumPy paths. They cover direct Q8_0 blocks at H32/I32 and H64/I96, signed and subnormal scales, malformed descriptors, composed Q8_0 token-to-logit runs against the Python model, snapshot resume, final-head rollback, checksum corruption, identity mismatch, cancellation and ownership. Without a compiler the compilation-dependent tests skip, and a skip is not evidence.

### Public checkpoint measurements

Two runs of the leased C path on the public OLMoE checkpoint (all 16 layers, 32-token capacity, 256 MiB expert cache) produced the four tokens `19, 5043, 374, 18207`, matching the BF16 continuation. They were taken on different days and configurations, so they are not comparable with each other.

| Run | Load | First token after load | Total including load | Dense weights | Packed cache in use |
| --- | --- | --- | --- | --- | --- |
| Q8_0 manifest | 2.456 s | 75.057 s | 90.730 s | 1,082,654,720 B | 267,386,880 B |
| Second run | 3.020 s | not recorded | 32.123 s | 1,082,654,720 B | 264,929,280 B |

Byte counts are dense weights and cache occupancy, not process RSS. Each is a single short run: not a quality evaluation or a controlled speed comparison.

## Callback bridge

### Build

```text
cl /nologo /W4 /WX /LD openagent/adaptive_engine/native/segment_bridge.c openagent/adaptive_engine/native/segment_math.c /link /OUT:segment_bridge.dll
```

```text
cc -std=c99 -Wall -Wextra -Werror -fPIC -shared \
  openagent/adaptive_engine/native/segment_bridge.c \
  openagent/adaptive_engine/native/segment_math.c -lm -o segment_bridge.so
```

Use a compiler matching the Python architecture; no Python headers are needed. The tests find a compiler (MSVC through `vswhere`), build in a temporary directory and load the real library:

```text
.\.venv\Scripts\python.exe -m unittest tests.engine.test_segment_abi tests.engine.test_olmoe_segments tests.engine.test_segment_snapshot -v
```

A missing compiler skips with "Native Segment ABI unavailable"; compile errors fail. On Windows the temporary DLL directories are kept because a loaded DLL cannot be deleted. The C is portable, but only Windows has been exercised.

### C contract

The header is authoritative. Exports use C linkage and `cdecl` on Windows. Signatures contain no structs or enums: versions, operations and kinds are uint32, status is int32, and handles, rows and byte lengths are uint64. Call `oa_segment_version()` first; registration requires version 1.

`oa_segment_register` binds a callback and a borrowed context to a new handle. Kinds are engine=1, session=2, edge=3. Only a session has a parent, and the parent must be a live engine. The library has 256 slots. Non-zero IDs increase monotonically and are never reused, even after release, and allocation stops at uint64 exhaustion. IDs are valid only within one loaded library instance.

`oa_segment_call` takes the operation, row count, input pointer and length, output pointer and capacity, and a required written-length pointer. Input and output are bounded by the registered `max_bytes` and `SIZE_MAX`. Zero-length buffers may be null. Length checks do not make arbitrary pointers safe; this is not a sandbox.

| Operation | Kind | Input | Output |
| --- | --- | --- | --- |
| forward=2 | session | rows x hidden_size LE float32 | same shape |
| embed=3 | edge | rows LE signed int64 token IDs | rows x hidden_size LE float32 |
| head=4 | edge | rows x hidden_size LE float32 | rows x vocab_size LE float32 |
| reset=5 | session | none, rows=0 | none, capacity=0 |
| snapshot=6 | session | none, rows=0 | OASEG v2 bytes |
| restore=7 | session | OASEG v2 bytes, rows=0 | none, capacity=0 |

Tensors are tightly packed, C order. Finite values, vocabulary range and tensor width are checked by the Python callback, not by C. C rejects zero-row tensor calls, wrong input lengths, malformed reset, snapshot and restore envelopes, and insufficient output capacity before any callback runs. Snapshot export is bounded while writing, and too small a capacity returns LIMIT without changing state.

`oa_segment_release` calls close=1 synchronously. A live child blocks closing its engine. A failed release keeps the handle and callback for retry; a successful one removes the handle, and a second release returns HANDLE.

| Status | Meaning |
| --- | --- |
| OK=0 | success |
| INVALID=1 | invalid arguments, operation or kind, or backend validation |
| VERSION=2 | registration version mismatch |
| HANDLE=3 | absent or stale handle, or wrong parent kind |
| BUSY=4 | reentrant handle use, or engine has live children |
| LIMIT=5 | transfer capacity, registry capacity or ID exhaustion |
| CALLBACK=6 | callback exception or invalid callback result |
| CANCELLED=7 | Python range cancellation |

The written length is zero until success; on any failure the output buffer must be ignored. Callbacks must return a known status, must not unwind through C, and must not claim more bytes than the capacity. C cannot undo side effects of a faulty callback.

### Ownership and threading

All calls on one loaded library, including register and release, must be serialised: the C registry is not thread-safe. Per-handle busy flags guard synchronous reentry only. The Python adapter shares an `RLock` per library handle and rejects reentry; code calling the raw ctypes interface must take `bridge.lock` and must not release handles that the adapter owns.

Callbacks, contexts and buffers are borrowed and synchronous. The adapter keeps itself and its callbacks alive until every handle is released, so forgetting to release leaks resources instead of leaving C with a dangling pointer. Release sessions before engines. A successful registration transfers responsibility for closing the backend; a failed one leaves it with the caller. A backend may be registered once across all adapters and libraries in the process.

`bridge.close()` releases sessions, then engines and edges, and is idempotent once successful. If a release fails, close continues with unrelated handles and raises `SegmentABICloseError` (a `SegmentABIError`) with `failures` as `(handle, error)` pairs and `remaining_handles`. The bridge is not marked closed, so fix the cause and call `close()` again. Used as a context manager, `with SegmentBridge(...) as bridge:` closes on exit; if the body raised, the original exception propagates with a note about any cleanup failure.

Python failures surface as `SegmentABIError` with a numeric status and the original exception as `__cause__`. Cancellation is passed as `hidden(..., cancelled=)` and checked at range boundaries only. Validation errors, kernel exceptions and cancellation keep the transactional KV behaviour. A process crash or an allocation failure after the backend committed is not rolled back.

### Snapshots

The bridge reuses the bounded, checksummed OASEG v2 snapshot format and its identity checks: checkpoint fingerprint, layer range, context capacity and numeric class. v2 also binds `execution_identity` (expert region hashes and sizes, and hashes of the loaded dense weights), so equal metadata with different weights cannot be restored. Old v1 snapshots are rejected. The snapshot version is independent of the bridge ABI version, which remains 1. The `max_bytes` bound limits transfer buffers but is not a total memory budget.

### Native RMSNorm

`oa_segment_rmsnorm_f32` takes FP32 input `[rows, width]`, FP32 weight `[width]` and a separate non-overlapping output. Dimensions must be positive, sizes are checked for overflow against `max_bytes` and `SIZE_MAX`, and epsilon must be positive and finite. Non-finite inputs or weights, or FP32 output overflow, return INVALID without writing; a bound that is too small returns LIMIT. Squares and the square root are computed in double precision and rounded to FP32, so results are not bit-identical to an FP32 NumPy reduction. `NativeSegmentMath(library, max_bytes=...).rmsnorm(hidden, weight, epsilon=...)` validates shapes, allocates the output and fails if the export is missing; it does not fall back to NumPy and does not use the bridge registry or lock. The tests compare against NumPy double and FP32 references, including zeros, extreme finite values and strided inputs.

### Example

```python
from openagent.adaptive_engine.families.olmoe.olmoe_segments import OlmoeEdge, OlmoeSegmentEngine
from openagent.adaptive_engine.segments.segment_abi import SegmentBridge

with SegmentBridge("segment_bridge.dll", max_bytes=64 * 1024 * 1024) as bridge:
    edge = bridge.register(OlmoeEdge(model_directory))
    engine = bridge.register(OlmoeSegmentEngine(
        model_directory, manifest, 0, 2, expert_cache_bytes=cache_budget))
    session = bridge.create_session(engine)
    hidden = bridge.embeddings(edge, [1, 2])
    hidden = bridge.hidden(session, hidden)
    logits = bridge.hidden(edge, hidden, final_head=True)
    snapshot = bridge.snapshot(session)
    bridge.reset(session)
    bridge.restore(session, snapshot)
```

The layer range here is illustrative and must fit the checkpoint. Applying the head after a partial range does not give the model's logits; compose all ranges for that. If registration itself fails, the unregistered backend must be closed by its caller.
