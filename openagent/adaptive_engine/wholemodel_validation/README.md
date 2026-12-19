# Whole-Model Validation: Adapter Reference

This directory contains adapters for the [whole-model validation harness](../../../docs/engine/engine-wholemodel-validation.md). Each adapter exposes an unchanged implementation (a Torch model, native executor, or local Transformers snapshot) through the harness protocol. These adapters do not use stand-in oracles, FLA substitutes, or source rewrites.

## Torch

```python
import copy
from openagent.adaptive_engine.wholemodel_validation.adapters import TorchCausalAdapter

# loaded_model and model_metadata are supplied by the caller.
adapter = TorchCausalAdapter(
    model_factory=lambda seed: copy.deepcopy(loaded_model),
    metadata=model_metadata,
    kv_only=True,
)
```

Every factory call must return a fresh model; `deepcopy` is only an example of independent ownership. The adapter calls `eval` and uses `inference_mode`. Python, NumPy, Torch CPU and CUDA RNG streams are session-local and the caller's state is restored. Deterministic Torch algorithms are required, cuDNN benchmarking and TF32 are disabled during calls and restored after, and an unsupported deterministic kernel fails. Only this adapter's calls share its RNG lock, so unrelated concurrent code must not change global RNG or backend flags during a run.

`model_type` is checked on the outer `model.config`. `metadata.text_model_type` can declare the inner identity separately and must agree between oracle and candidate. Vocabulary and layer geometry come from `text_config` when present. The scope is text-only token-to-logit and cache execution, even for a multimodal wrapper class: no image, audio or video fixtures or preprocessing are provided, and wrapper identity must not be described as multimodal parity.

The forward call uses batch-one `input_ids`, a full `attention_mask`, `past_key_values`, `use_cache` and `return_dict`. `position_ids` is on by default and `cache_position` is opt-in. An optional `forward_call(model, kwargs)` adapts a family's signature and must return all appended logits and the observed `past_key_values`. No generation API is used. bfloat16 is widened exactly to float32 for export.

CLI factory: `openagent.adaptive_engine.wholemodel_validation.adapters:create_torch_adapter`, with options `model_factory` (`module:callable`), `model_options`, `metadata`, and optionally `input_device`, `position_ids`, `cache_position`, `forward_call` and `cache_reader`. The model factory is called with `seed`, `offline_root` and `options`, returns an already loaded model, and must not provision, download or compile.

Standard KV mode needs `kv_only=true` and exactly this schema for each layer: `position` as `global`, `layer.N.key` and `layer.N.value` as layer N. It accepts legacy two-member tuples and standard `DynamicCache` and `DynamicLayer` objects, with canonical tensors `[1, heads, occupied_tokens, dim]`. It rejects sliding, static, offloaded, quantised, hybrid and unknown cache classes, and does not use `to_legacy_cache`, which can lose state. `kv_only` is a reviewed assertion and is not inferred from the model type.

## Family and native state

Use a custom `cache_reader(context)` returning exactly every `cache_schema` key. `CacheContext` carries the cache, model or executor, output, the observed appended-token position and `appended_tokens`. Leaves are detached at once so later calls cannot change earlier observations. Missing, extra, non-finite or empty leaves fail. `MappedCacheReader(schema, readers)` requires one accessor per leaf. For recurrent and MLA families, read the real cache or model state, including convolution and FIR histories, recurrent matrices, compressed latent state, rotary components, lengths and positions. Never fill missing state with zeros, recompute it, drop it or silently expand an incompatible representation.

`NativeExecutorAdapter(executor_factory, metadata, cache_reader=...)` calls `executor.forward(np.int64 tokens)` and uses a matched `snapshot`/`restore` or `snapshot_state`/`restore_state` pair for rollback and default cache observation. Optional `forward_call(executor, tokens)`, `cache_getter(executor)` and `close_call(executor)` adapt existing APIs; a custom `cache_getter` is required when no snapshot pair exists. A shared executor is never reset to stand in for a new session. Python and NumPy RNGs are isolated, but a native RNG must be seeded in the factory from the supplied seed. If the executor has no `close`, `close_call` must release external handles, because the adapter does not guess DLL ownership.

CLI factory: `openagent.adaptive_engine.wholemodel_validation.adapters:create_native_adapter`, with options `executor_factory`, `executor_options`, `metadata`, an explicit `cache_reader` or `cache_reader_factory`, and optionally `forward_call`, `cache_getter` and `close_call`. The executor factory receives `seed`, `offline_root` and `options` and returns a fresh executor that uses existing compiled libraries only.

### Native OLMoE

`wholemodel_validation.olmoe_native:create_olmoe_native_adapter` wraps the native leased OLMoE route. Its metadata uses `cache_schema(num_layers)`, which declares the position and both KV tensors for every layer. Candidate options name runner-pinned, relative `manifest` and prebuilt `library` artifacts and give explicit byte budgets for context, resident weights, expert cache, transfer, staging and snapshots. Both artifact hashes are checked before the owner is built, and nothing is compiled. The reader exports the occupied key and value tensors from the decoder's snapshot and rejects missing layers, bad geometry and non-finite values. Closing a session attempts decoder, edge and engine cleanup independently.

### Snapshot reader

For native snapshots shaped `(position, layer_tuples)`, use the cache reader factory `openagent.adaptive_engine.wholemodel_validation.cache_readers:create_snapshot_reader`. `cache_reader_options` gives `position_name` and `layers`, one list of leaf specs per layer. A Kimi Linear snapshot with one KDA layer and one dense layer is described by:

```json
{
  "position_name": "position",
  "layers": [
    [
      {"name": "layer.0.state", "batch_axis": 0},
      {"name": "layer.0.conv_q", "axes": [1, 2, 0], "batch_axis": 0},
      {"name": "layer.0.conv_k", "axes": [1, 2, 0], "batch_axis": 0},
      {"name": "layer.0.conv_v", "axes": [1, 2, 0], "batch_axis": 0}
    ],
    [
      {"name": "layer.1.key", "token_axis": 0, "axes": [1, 0, 2], "batch_axis": 0},
      {"name": "layer.1.value", "token_axis": 0, "axes": [1, 0, 2], "batch_axis": 0}
    ]
  ]
}
```

This reads all four KDA tuple entries and both dense entries, and applies only to a config with exactly that layer order and a compatible oracle layout. Layer and member counts and the observed position must match. A zero-length history fails the harness's empty-evidence rule. `token_axis` applies only to capacity-backed token buffers, never to recurrent or history state. Nothing is omitted implicitly. `cache_reader` and `cache_reader_factory` are mutually exclusive, and a custom factory receives the schema and the options.

### Observed-path reader

For Torch caches that expose recurrent or MLA state as attributes, use `openagent.adaptive_engine.wholemodel_validation.cache_readers:create_observed_path_reader`. `cache_reader_options.leaves` maps every schema leaf to a selector: `source` is `cache`, `model`, `output` or `context`, and `path` is an ordered list of attribute names, dictionary keys or integer indices, for example `source=cache, path=["layers", 0, "recurrent_state"]` when that family exposes that field. Compressed latent and rotary state each need their own selector. A missing attribute fails. `token_axis` slices occupied capacity, `length` can name a second selector for an integer occupied count (otherwise the appended-token position is used), `axes` transposes and `batch_axis` inserts a batch dimension. Fixed recurrent state must not use `token_axis`. Methods are never called implicitly; a family that needs one uses a callable reader.

## Local Transformers

CLI factory: `openagent.adaptive_engine.wholemodel_validation.local_transformers:create_local_transformers_adapter`. Options are the metadata and cache options above plus:

- `model_path`: snapshot directory beneath `offline_root`;
- `authorize_authoritative_local_files`: must be `true`;
- `implementation_source_pin`: relative path of a source artifact pinned for this role;
- `trust_local_code`: `false` by default; `true` also needs `authorize_local_code=true`;
- `torch_dtype`: `auto`, `float32`, `float64`, `float16` or `bfloat16`;
- `device`: `cpu` by default; `attn_implementation`: `eager` by default.

The runner injects the reserved `_artifact_pins` option from the role's artifact list; users must not set it. Every file in the snapshot must be pinned: indexes, all shards, local code and tokenizer files. All safetensors shards and the index must be classified as weights and `config.json` as config. Pickle weights are never selected. `auto_map` repository references are prohibited and local targets must be pinned source files. The installed Transformers model source must match `implementation_source_pin`, so copy the authoritative source into the offline root for pinning instead of relying on an installed version. The loaded model class's actual source bytes are checked.

Loading uses `local_files_only`, safetensors and temporary offline environment flags; missing dependencies raise. Pin and review transitive implementation sources and dependency versions separately, because the class-source check is not an import sandbox. Authorised local code can still perform arbitrary I/O, so enforce network restrictions outside the process.

## Checkpoint identity

Before either adapter is imported, the runner rejects duplicate resolved artifact paths (including aliases with different classifications) and invalid hashes. The sorted config, weights and tokenizer digest lists must match between the roles, while sources may differ, so choosing one shared shard in metadata cannot hide different shards. Each metadata digest must identify exactly one artifact of its declared kind. The report records both full digest sets, the declared metadata and the observed runtime (Torch parameter dtype, device and class, native executor class, session seed). The local factory also checks that the pins cover the snapshot, whereas generic factories are trusted to use only the declared files. Fresh full-prefix sessions are closed right after export so that no full model is retained for each boundary.

## K3 forward MLA view

`k3_projection:create_k3_projected_candidate_adapter` exports an expanded comparison view from the occupied normalised latent rows and the native `kv_b_proj.weight`. Publisher head-major rows hold the non-rotary key then the value, and the observed shared rotary coordinates are appended to each head's key. There is no inverse, no renormalisation and no source change. This is a declared exception to raw-only export, not a silent expansion of an unknown layout. Use the publisher `vendor_cache_schema`, the expanded `cache_layout`, and a `projection_tolerance` equal to the manifest's cache tolerance. The NumPy FP32 projection is marked numerically uncertified. Raw native state, positions and projection weights are kept as separate evidence and are compared with same-role fresh prefixes, with exact weight comparison. The adapter accepts MLA-only schedules, `publisher-none` rotary semantics and epsilon `1e-6`, and fails on hybrid schedules unless `hybrid_cache_alignment` is set (see [HYBRID_CACHE_ALIGNMENT.md](HYBRID_CACHE_ALIGNMENT.md)). Projection cannot show latent null-space equivalence or certify reassociated attention arithmetic.

## Limits

Family-specific Torch cache readers for further families, review of transitive pins, accelerator environment provisioning and subprocess isolation are not provided.
