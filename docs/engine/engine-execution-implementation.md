# Decoder Execution Packages

The execution packages separate model arithmetic, checkpoint admission, storage and comparison. They are explicit APIs; adding a package does not route application chat traffic through it.

```mermaid
flowchart TD
    Files[Local publisher configuration and tensor shards] --> Loader[Publisher checkpoint admission]
    Loader --> Weights[Validated tensor inventory and packed expert provider]
    Weights --> K3[K3 execution]
    Weights --> V41[V4.1 execution]
    K3 --> Sessions[Transactional generation sessions]
    V41 --> Sessions
    Storage[Leases and durable cache pages] --> K3
    Storage --> V41
    Sessions --> Logits[Logits and token IDs]
    Logits --> Compare[Whole-model comparison adapters]
    Reference[Unchanged local reference implementation] --> Compare
    Compare --> Evidence[Comparison reports]
    Runners[Compatible self-hosted platform runners] --> Evidence
```

| Area | Code | Guide |
| --- | --- | --- |
| V4.1 composition | `openagent/adaptive_engine/v41_execution/` | [V4.1 execution](engine-v41-execution.md) |
| Publisher loading | `openagent/adaptive_engine/publisher_checkpoint/` | [Checkpoint loading](engine-publisher-loading.md) |
| K3 composition | `openagent/adaptive_engine/k3_execution/` | [K3 execution](engine-k3-execution.md) |
| Storage and recovery | `openagent/adaptive_engine/scalable_execution/` | [Scalable execution](engine-scalable-execution.md) |
| Comparison | `openagent/adaptive_engine/wholemodel_validation/` | [Whole-model validation](engine-wholemodel-validation.md) |
| Platform runners | `openagent/adaptive_engine/platform_certification/` | [Platform certification](engine-platform-certification.md) |
| Session coordination | `openagent/adaptive_engine/execution_service.py` | [Execution service](engine-execution-service.md) |
| Shared native arithmetic | `openagent/adaptive_engine/native_ops/native_tensor_ops.c` | [Native tensor operations](engine-native-tensor-ops.md) |

## Admission and ownership

Admission starts from the local configuration and shard headers. Tensor names, shapes, scales and encodings must match an explicit contract. Unsupported fields are reported as findings and are not replaced by a different architecture. A prepared payload is not numerical validation.

Each generation session has its own mutable executor; immutable weights may be shared where the executor allows. A failed or cancelled request restores the starting snapshot. If a restore or reset fails, the session is quarantined so no later request sees uncertain cache state.

Packed expert leases belong to the provider. A decoder uses the selected expert only while the lease is held and must not keep borrowed arrays afterwards. Native library paths are explicit; the coordinator never compiles or downloads code.

## Validation

Comparison tooling covers full and incremental logits, caches and generation. A result needs the unchanged reference implementation run with matching checkpoint pins. Linux, CUDA, HIP and Metal runners need matching hardware; a probe result is separate from engine validation, and skipped checks or CPU fallbacks do not count as target-platform results.

## Not covered

| Package | Not yet covered |
| --- | --- |
| V4.1 decoder | Executed publisher comparisons, full cache alignment, operational limits listed in the V4.1 guide |
| Publisher loading | Complete shard-header coverage and numerical admission of the V4.1 handoff |
| K3 execution | Numerical parity with the publisher, processor and placeholder checks, video input |
| Scale and recovery | Measured large-model resource use; single-token dispatch still persists a terminal KDA state |
| Whole-model comparison | Executed oracle comparisons, hybrid KDA alignment, authoritative V4.1 cache alignment |
| Platforms | Runs on real compatible hosts; current suites do not cover complete model families |
