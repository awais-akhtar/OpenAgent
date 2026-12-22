# Adaptive Engine Source Map

This map shows how the adaptive engine is organised. Shared lifecycle code is kept apart from the arithmetic of individual model families.

- `runtime.py` and `execution_service.py` connect the engine to the application runtime.
- `universal_engine.py` is the shared session boundary for exact adapters.
- `source_scope.py` records which routes and evidence the engine accepts; unlisted routes fail closed.
- `execution_factories.py` holds the explicit construction paths.
- `wholemodel_validation/` produces evidence manifests and comparisons against an oracle.
- `k3_execution/` and `v41_execution/` hold the Kimi K3 and DeepSeek V4.1 execution code.
- `platform_certification/` runs platform-specific certification (see [engine-platform-certification.md](../../docs/engine/engine-platform-certification.md)).

## Folder layout

| Folder | Holds |
| --- | --- |
| `accelerators`, `cpu_kernels` | device runtimes and policy; CPU kernel dispatch, autotuning and the AOT cache |
| `distributed`, `speculative`, `serving` | tensor-parallel and distributed sessions; speculative decoding; serving and batching |
| `experts` | packed and quantised expert formats (Q4, Q5, Q8, MXFP4, grouped INT4, FP8, lattice) and expert stores |
| `residency`, `recovery` | memory residency and prefetch; cache and generation recovery |
| `segments`, `native_ops`, `native/` | Segment/Edge ABI and executor; tensor operations; shared C sources and headers |
| `publisher_loading`, `publisher_checkpoint`, `evidence` | publisher-model gateway provider and media inputs; publisher checkpoint mapping and loading; evidence tooling |
| `families/<family>` | `deepseek`, `glm`, `inkling`, `kimi`, `mixtral`, `olmoe`, `qwen35`, `qwen3moe`, `qwen4`: Python decoders, adapters and family C files |
| `k3_execution`, `v41_execution`, `scalable_execution`, `wholemodel_validation`, `platform_certification` | subsystem packages |

Shared lifecycle modules stay at the engine root.

## Naming

Source catalogs, receipts and the engine documents refer to a module or native file by its short name (for example `native_glm_dsa.py`, `tensor_parallel` or `segment_math.c`), not by folder. `openagent.adaptive_engine.engine_paths.locate_engine_module(root, name)` resolves a short name to a path (`locate_engine_file` does the same for `.c` and `.h`), and `import_engine_module` imports it. A short name that matches more than one file is ambiguous and does not resolve, so file names must stay unique across folders.

Receipts bind to hashes of engine source files, so a receipt captured before a file moved or changed no longer matches and must be captured again.

## Admitting a family

Support for a new family is complete only when its configuration, tensor inventory, loader, execution consumer, cache and tensor-parallel ownership, ABI, factory, CLI and gateway wiring, recovery and evidence tooling form one admitted route. A registry entry alone does not establish support.
