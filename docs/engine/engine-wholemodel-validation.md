# Whole-Model Validation

`openagent.adaptive_engine.wholemodel_validation` compares a candidate implementation of one exact, pinned text model with an authoritative (oracle) implementation, on logits and on all persistent cache state, for one fixed input. The result is evidence for that model, revision and input. The implementation is not a certification of a model family or of upstream ABI compatibility. The package does not change registry gates, loaders or CI. Concrete adapters are described in the package [README](../../openagent/adaptive_engine/wholemodel_validation/README.md), and the K3 hybrid continuation view in [HYBRID_CACHE_ALIGNMENT.md](../../openagent/adaptive_engine/wholemodel_validation/HYBRID_CACHE_ALIGNMENT.md).

## Adapters

The oracle and the candidate are each supplied as an importable factory `module:callable`. The factory receives `offline_root` (a resolved `Path`) and `options` (a JSON object) and returns an object implementing the adapter protocol in `wholemodel_validation/contracts.py`. No default or stand-in adapter exists. Factories wrap unchanged authoritative and candidate code; they must not download, build extensions, rewrite vendor sources or use the candidate as the oracle. Importing the package runs no comparison.

Adapter metadata must contain `model_type`, `revision`, `config_sha256`, `weights_sha256`, `tokenizer_sha256`, `vocabulary_size`, `num_layers`, `dtype`, `implementation`, `implementation_revision`, `device`, `dependencies` and `cache_schema`. The oracle must also declare `authoritative=true` and `unchanged=true`. These are declarations a reviewer has to check; hashes alone do not establish authority.

`cache_schema` maps each cache leaf name to a zero-based layer index or `global`, and must cover every layer. It must include occupied KV tensors, recurrent state, convolution or FIR histories, lengths, positions and all continuation state. Canonicalisation may transpose or slice physical buffers to the occupied logical state, but must not round, recompute or hide differences. A forward comparison view that projects observed latent state through the actual execution weights is allowed if the raw state and weights are kept separately and the numerical policy is marked uncertified. Unsupported cache equivalence must raise. Empty and non-finite leaves are rejected.

`new_session(seed=...)` returns independent empty state, seeds every RNG and runs deterministically with dropout disabled. Reusing a session object is rejected; shared internal mutable state cannot be detected in general and is prohibited. `forward(tokens)` appends tokens and returns an `Observation` with detached floating logits of shape `[appended_token_count, vocabulary_size]` and the cache leaves. Sessions are closed on success and on failure.

## Manifest and command line

```text
python -m openagent.adaptive_engine.wholemodel_validation manifest.json --output evidence/run-001
```

```json
{
  "schema": "openagent.wholemodel-validation-input.v1",
  "offline_root": "offline",
  "seed": 914,
  "tokens": [1, 4, 7, 2],
  "generation_steps": 8,
  "chunk_schedules": [[2, 2], [1, 3]],
  "tolerances": {
    "logits": {"atol": 0.000001, "rtol": 0.00001},
    "cache": {"atol": 0.000001, "rtol": 0.00001}
  },
  "oracle": {
    "factory": "your_oracle_adapter:create",
    "options": {},
    "artifacts": [
      {"kind": "source", "path": "vendor/model.py", "sha256": "SOURCE_HASH"},
      {"kind": "config", "path": "config.json", "sha256": "CONFIG_HASH"},
      {"kind": "weights", "path": "model.safetensors", "sha256": "WEIGHTS_HASH"},
      {"kind": "tokenizer", "path": "tokenizer.json", "sha256": "TOKENIZER_HASH"}
    ]
  },
  "candidate": {
    "factory": "your_candidate_adapter:create",
    "options": {},
    "artifacts": [
      {"kind": "source", "path": "candidate/model.py", "sha256": "SOURCE_HASH"},
      {"kind": "config", "path": "config.json", "sha256": "CONFIG_HASH"},
      {"kind": "weights", "path": "model.safetensors", "sha256": "WEIGHTS_HASH"},
      {"kind": "tokenizer", "path": "tokenizer.json", "sha256": "TOKENIZER_HASH"}
    ]
  }
}
```

The `*_HASH` strings are placeholders for real SHA-256 digests. Every artifact path must resolve beneath `offline_root`. Both roles are pinned before either adapter is imported, and the pins are checked again after execution. Transitive sources, adapter sources, native libraries and every weight shard must be pinned; for sharded weights, `weights_sha256` identifies the pinned weight index (also a `weights` artifact). The harness cannot tell whether the artifact list is complete or whether an adapter really loaded those files.

The harness does no network access, but injected code is trusted and not sandboxed, so enforce an offline policy outside the process. Fixed output names are overwritten on a repeated run; use a new output directory each time.

## Comparisons

Both roles run the full prompt, single-token increments, and each optional chunk partition, each in a separate session. At every boundary the logits and cache of the two roles are compared. For each role, the accumulated incremental logits and cache are also compared against an independent fresh full-prefix run, and the final states against the full-prompt baseline. Greedy continuation runs an independent trajectory per role and checks tokens exactly, logits and cache at every step, and full-prefix continuations. Argmax ties pick the lowest token ID. `generation_steps` is exact: there is no EOS stop and no sampling. A further fresh rollout feeds both roles the oracle's generated tokens, so numerical diagnostics continue after the two trajectories diverge; it can never override a failed greedy-token check.

A floating value passes if `abs(actual - reference) <= atol + rtol * abs(reference)`. Integer and boolean state must match exactly, and signed and unsigned integers are not promoted to floating point. There is no broadcasting. A missing leaf or layer, empty or non-finite evidence, an exception, an unavailable oracle or an unsupported model never counts as success, and every check must pass. Declared `cache_layout` values must agree between the roles; equal leaf names do not prove equal state.

## Output

`report.json` records the manifest, pinned hashes, model and runtime provenance, tolerances, per-layer cache discrepancies, first-mismatch coordinates, maximum absolute and relative errors, generated tokens and errors. `observations.npz` keeps the detached raw logits and cache snapshots including the full prefixes, and the report lists file and per-tensor dtype, shape and content hashes. Partial observations survive a failure, and an output I/O error raises instead of reporting success.

| Exit code | Meaning |
| --- | --- |
| 0 | all comparisons passed |
| 1 | a prerequisite, execution or comparison failed |
| 2 | the manifest JSON is unreadable or malformed |

Fresh-prefix work and evidence size grow with prompt length. This is a correctness harness, not a benchmark.

## Kimi K3 support

The K3 candidate factories export compressed MLA rows, rotary coordinates, KDA recurrent matrices and all convolution histories. The oracle factory needs a reader for the state that its pinned implementation really exposes; expanded vendor KV is never inverted into latent state, and missing FLA or hidden cache fields yield an unsupported-contract failure.

`k3_vendor.py` provides `create_k3_expanded_authoritative_adapter` and a reader for the unchanged publisher text source at revision `f831ab66814297da540d832a5235f8e904f29d06` (source SHA-256 `9e3564c70ac21854ce5a090cc946c5dc76b70d1050ef50840449181a20fff44a`). It checks the cache class source hash and exports expanded MLA key and value tensors, raw FLA recurrent matrices and the three convolution buffers; inactive slots must stay `None` and extra instance members fail. The global position comes from the occupied MLA tensor lengths, so a KDA-only schedule, which exposes no length, is rejected. Use explicit `layer_types` (`kda` or `mla`), the result of `vendor_cache_schema`, and `cache_layout` `kimi-k3-publisher-expanded-kv-raw-fla-v1`. The source file must be among the pinned source artifacts, and forward or cache-reader overrides are refused. Wrapper auto-model resolution, FlashAttention and FLA remain prerequisites that the harness does not supply. The native K3 candidate's compressed schema cannot pass this reader's schema and layout gate.

### Forward MLA view

`k3_projection.py` provides `project_mla_cache` and `create_k3_projected_candidate_adapter`, which expose the candidate's compressed state in the oracle's expanded form. The normalised latent `[1, T, R]` is multiplied by the transpose of the executor's `kv_b_proj.weight` to give `[1, T, H*(N+V)]`, reshaped to `[1, T, H, N+V]` and transposed to `[1, H, T, N+V]`. Each head's non-rotary key and value are split, and the observed shared rotary coordinates are appended to the key. The helper never re-normalises, recovers a latent from expanded KV, reruns hidden-state computation or changes the oracle.

The full adapter supports MLA-only schedules, `publisher-none` rotary semantics and the publisher projection RMSNorm epsilon `1e-6`. It uses the publisher's `vendor_cache_schema` and the same layout string, and takes an explicit `projection_tolerance` with `atol` and `rtol` that must equal the manifest's cache tolerance. A hybrid snapshot's individual MLA layers can be projected, but the complete reader rejects hybrid schedules; see HYBRID_CACHE_ALIGNMENT.md for the opt-in hybrid mapping.

`Observation` also carries separate `evidence` tensors, declared by the role's `evidence_schema` and `empty_evidence_shapes`: the raw occupied native cache, per-layer positions and the projection weights. They are stored under `.evidence.` in `observations.npz`, not compared with the oracle's different tensors, but compared with same-role full-prefix, chunk and generation runs, with exact comparison for the weights. The weights repeat in each observation, which raises export size, not cache memory. The report's `cache_projection` entry records the equation order, source hash, NumPy FP32 arithmetic, the tolerance and `certified: false`, and projected checks carry `projected: true` and `numerically_certified: false`. NumPy FP32 matmul can differ from accelerated or lower-precision reductions, and a forward projection can mask latent differences in a weight null space. A pass therefore does not certify reassociated native attention, checkpoint parity or hybrid-model correctness.

### V4.1

The V4.1 incremental reader exports every persistent native layer field: packed local and global rows, pending projection and gate rows, FP32 index entries, and Engram positions and token history. `v41_cache_schema` and `v41_empty_cache_shapes` declare it. The reader rejects stale position or token-history snapshots and foreign owners. No publisher V4.1 cache alignment is provided: the native `openagent.v41.composed-equations.v1` state is not the publisher's, and an adapter against an unchanged, source-pinned publisher continuation contract is still missing.

## Limits

No published-checkpoint parity is claimed. Authority of the oracle, completeness of the pin set, determinism on accelerators and independence of sessions inside an adapter need human review. Process isolation, environment provisioning, aggregation of several cases and CI integration are not implemented. An unavailable oracle is reported as a failure, never as a skip.
