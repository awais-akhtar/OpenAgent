# Native Text Checkpoints

`load_native_text_decoder` (`openagent/adaptive_engine/native_ops/native_checkpoint.py`) connects local SafeTensors files to the resident compiled text decoders. It does not download weights, treat a multimodal wrapper as a text model, or fall back to a Python model when a compiled library fails.

```mermaid
flowchart LR
    Config[Exact local config] --> Inventory[Inspect shard headers]
    Inventory --> Index[Validate optional weight map]
    Index --> Budget[Admit weight allocations]
    Budget --> Convert[Convert F32 / F16 / BF16 to FP32]
    Convert --> Validate[Check finite weights]
    Validate --> Decoder[Family-specific shape and config validation]
    Decoder --> Native[Explicit compiled library]
```

## Storage admission

Resident loaders expand whole tensors into ordinary FP32 arrays, which is RAM use whatever disk the files sit on. The loader therefore calls `require_file_backed_inference(model_type)` first (`residency/nvme_storage.py`). The check passes only for families with a reviewed file-backed weight owner. `mixtral` is exempt from it and is routed to `NativeMixtralDecoder.from_nvme_directory`. The allowlist in `nvme_storage.py` itself names only `olmoe`, which this loader does not serve. Any other `model_type`, including `qwen3_5_moe_text`, `qwen4_exp_text`, `glm_moe_dsa`, `glm5_next_text`, `inkling_text`, `kimi_linear` and `deepseek_v4`, therefore raises `NVMeStorageError` ("inference is disabled: no reviewed file-backed weight owner is registered") before any file is read. The decoder classes accept in-memory tensors directly; the restriction is on this directory loader.

The loader still contains branches for the types in `resident_family_inventory.FAMILIES` (`mixtral`, `qwen3_5_moe_text`, `qwen4_exp_text`, `glm_moe_dsa`, `glm5_next_text`, `inkling_text`) and for `kimi_linear`. They are reachable only if the storage allowlist is extended.

The production `UniversalEngine` has a separate, reviewed Mixtral route: native `F32` source, `float32` persistence, fused checkpoint layout, and an explicit local Mixtral C library. It opens `MixtralNvmeOwner`, which calls `NativeMixtralDecoder.from_nvme_directory`; that path maps the fused SafeTensors weights and rejects split, F16, BF16, or packed inventories. The universal opener requires a proven NVMe path, defaults to a 256 GiB mapped-weight cap, 4 GiB runtime/cache cap, and 2048-token context cap. Override those bounds with `max_weight_mib`, `runtime_mib`, and `context_tokens` only when the local checkpoint and available memory require it. Other publisher families remain closed in `UniversalEngine` until they have an equivalent mapped owner.

## Interface

```python
from openagent.adaptive_engine import load_native_text_decoder

decoder = load_native_text_decoder(
    "D:/models/mixtral-text",
    model_type="mixtral",
    library="D:/build/native_mixtral.dll",
    max_weight_bytes=2 * 1024**3,
    max_bytes=512 * 1024**2,
)
result = decoder.forward([2, 7, 4])
```

Other keyword arguments are `context_tokens`, `read_limits`, `cancel`, `expert_provider`, `max_snapshots`, `retain_diagnostics` and `source_backend` (`'native'` or `'public-range'`).

The configuration must already match the decoder's exact contract. The loader does not supply a missing layer schedule or infer model semantics, and each family constructor checks names, shapes and unsupported options before execution. The library must expose the selected family's own ABI; the OLMoE Segment library cannot stand in.

`max_weight_bytes` admits two FP32 copies of the weights plus the largest source conversion, before any payload is read. It does not bound total process memory, since KV state, scratch and metadata are separate. `max_bytes` is passed to the family constructor for its own admission checks.

`context_tokens` (for the families whose branches exist) maps to the family's own capacity option: `max_tokens` for `glm5_next_text`, `max_context` for `deepseek_v4` and `mixtral`, `capacity` for `kimi_linear` and `context_tokens` for `qwen3_5_moe_text` and `inkling_text`. `kimi_linear` requires it. Other families take capacity from the configuration and reject the argument. Decoders differ in input and output types; see the family guides.

## File contract

The directory holds `config.json` and one or more `.safetensors` shards. If `model.safetensors.index.json` exists, its `weight_map` must match every tensor and shard filename exactly. The loader rejects duplicate tensor names, non-local shard paths, symlinks that escape the directory, mismatched identities, quantised source metadata and non-finite weights. Source dtypes are F32, F16 and BF16; DeepSeek V4 also admits exact I64 `tid2eid` routing tables, which are counted at eight bytes per element and cannot pass as floating weights.

Config, index and shard files are read through pinned handles. The shard inventory is collected once and each header parsed once. File identity is checked on open, and size and modification time are checked again before weights are returned. Tests cover substitution during open, a shard added late and in-place modification. These checks are not a filesystem snapshot and cannot detect a hostile writer that restores metadata.

## Capability report

`python -m openagent.adaptive_engine.evidence.family_conformance` lists `resident_text_contracts` and `native_resident_text_decoder_families`. They describe the bounded text paths per family, not full-family certification. Token-history replay is not a native range interface. Kimi Linear is marked experimental; its fused-schema path has checksum-pinned vendor-oracle tests.
