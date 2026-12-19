# Native Execution Sessions

`NativeExecutionService` coordinates an executor supplied by the caller. It does not choose a provider, download weights, compile a library or validate a model family. The factory must return a fresh mutable model session on every call; immutable weights may be shared between sessions.

```mermaid
flowchart LR
    Factory[Explicit executor factory] --> Session[Independent session]
    Session --> Snapshot[Save state]
    Snapshot --> Prompt[Prompt forward]
    Prompt --> Decode[Greedy token and incremental forward]
    Decode --> More{Stop or length reached?}
    More -->|No| Decode
    More -->|Yes| Commit[Commit token history]
    Decode -->|Failure or cancellation| Restore[Restore saved state]
    Restore -->|Recovery failure| Quarantine[Quarantine session]
```

## Executor contract

An executor provides `forward`, `snapshot`, `restore` and `reset`; `close` and `release_snapshot` are optional. `forward` takes token IDs and returns a NumPy logit matrix of shape `[input tokens, vocabulary]`. The service checks the shape and that values are finite, then samples greedily from the last row. Every generated token is fed back to the executor, so cached state and committed history stay on the same prefix. If the executor has durable snapshots, the service calls `release_snapshot` after commit or successful rollback.

`ExecutionLimits` sets vocabulary, context capacity and the per-request token limit, plus session count, `prefill_chunk_tokens` (default 512), snapshots per session, sampling and logit buffer limits, generation concurrency and admission settings. Prompts are fed in chunks inside one request transaction. The chunk size must fit the executor's per-call limit, and the whole prompt must fit the context capacity. The service does not lift native kernel limits and does not bound process RSS.

```python
from openagent.adaptive_engine import NativeExecutionService, ExecutionLimits

service = NativeExecutionService(
    factory=create_configured_executor,
    limits=ExecutionLimits(vocabulary=256, context=512, max_new_tokens=64),
)
session_id = service.open_session()
result = service.generate(session_id, [1, 4, 2], max_new_tokens=16,
                          stop_ids=(3,))
service.close_session(session_id)
```

`create_configured_executor` is an application-owned factory that supplies the tensors, native library and model configuration. Each session is serialised and reentrant mutation through the service is rejected. A cancellation object only needs an `is_set` method, for example a `threading.Event`.

An optional `on_event` callback receives prefill and token events with `committed=False`; these are not a completion signal. The returned `GenerationResult` gives the committed tokens, context length and stop reason. A callback exception or cancellation restores the request's starting snapshot. If restoring fails, the session is quarantined and must be closed.

`service.close()` stops new sessions and tries to release every idle executor without holding registry locks or interrupting native computation. Active requests and failed cleanups stay registered and the call reports incomplete cleanup, so the caller can cancel requests and retry. A factory call already in progress cannot publish a session after shutdown begins. Borrowed providers must stay open until cleanup finishes.

## Factories

`create_k3_execution_service` connects a `K3ExecutionPayload` to the service. It takes a `K3Libraries` inventory and a per-executor memory budget (not a process-wide bound across sessions). Library paths are checked before a session is built, and packed expert execution needs an MXFP4 library. An injected expert provider stays caller-owned and must remain open until its sessions close; a provider carried by the payload is used directly, and a different explicit provider is rejected. The helper uses the equation executor's non-certified admission path and does not claim publisher numerical equivalence.

The factory wraps a borrowed packed-expert provider in a shared lease gate. Sessions keep separate recurrent and attention state, and selected expert mappings are acquired one at a time:

```text
Session A --+
            +--> shared lease gate --> selected expert mapping --> release
Session B --+
```

`SerializedExpertProvider(provider, lease_timeout_seconds=...)` is in `openagent.adaptive_engine.experts.shared_expert_provider`; the default wait is 30 seconds, and a timeout fails the request and rolls it back. Services that share a provider should share the same gate. The gate never closes the provider, rejects nested same-thread leases before waiting, does not bound native kernel time, and does not make leased arrays safe after their context exits.

`create_v41_execution_service` is the equation-schema factory for V4.1. It freezes the supplied tensor, Engram-head and token-map inventories; each session builds its own native executor and cache state and copies the numerical weights. External table and expert providers stay caller-owned. It does not translate publisher checkpoint names.

`create_publisher_v41_execution_service` is the publisher-shaped factory. It takes a `V41ExecutionPayload`, a native library and an arithmetic factory. Each session gets a fresh decoder and arithmetic facade, and shutdown tries to close both. The facade must implement the decoder's quantised projection, cache round-trip, BF16 boundary and Engram lookup contracts; dequantised tensors alone do not satisfy them. Providers borrowed by the facade stay caller-owned unless its documentation says otherwise.

The concrete CPU facade is `NativePublisherV41Arithmetic`. It takes the prepared payload, composition and MXFP4 library paths, and either the publisher tokenizer or an explicit compressed token map. It uses scalar accumulation with documented BF16 and quantisation boundaries and does not claim parity with publisher kernels. See [engine-v41-execution.md](engine-v41-execution.md) for its storage and model-coverage limits.

```python
from openagent.adaptive_engine import (
    NativePublisherV41Arithmetic, create_publisher_v41_execution_service,
)

def arithmetic_factory():
    return NativePublisherV41Arithmetic(
        prepared, execution_library=composition_library,
        mxfp4_library=packed_library, fp8_library=fp8_library,
        tokenizer=tokenizer,
        max_bytes=arithmetic_budget,
    )

service = create_publisher_v41_execution_service(
    prepared, arithmetic_factory, library=composition_library,
    runtime_max_bytes=session_budget,
)
```

The payload, tokenizer, library paths and budgets come from the application, and the libraries must already be built.
