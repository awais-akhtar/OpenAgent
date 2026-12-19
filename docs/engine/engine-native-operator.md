# Native OLMoE operator

The explicit native operator is implemented in `openagent.adaptive_engine.cli.native_olmoe_cli`. The `openagent-native-olmoe` console entry point targets that module. Local serving is implemented in `openagent.adaptive_engine.serving.olmoe_serve`.

The operator requires a local model directory, an OpenAgent expert manifest, and an explicitly selected native library. It accepts raw prompt text or token IDs. The optional oracle file contains `prompt_ids` and `full_ids`; the prompt IDs must be the exact prefix of the full sequence. The operator reports whether generated IDs match the supplied continuation.

Python coordinates tokenizer use, bounded storage, admission, session lifecycle, and output. Native code performs the selected tensor operations. The operator does not download models, build native libraries, choose an unconfigured provider, or certify checkpoint parity. Storage, resident weights, transfer, staging, and snapshots have separate budgets; these limits do not establish a total process RSS cap.

Example:

```powershell
openagent-native-olmoe MODEL MANIFEST `
  --library D:\build\executor.dll `
  --prompt "What is 2 plus 2?" `
  --max-tokens 4 --context-tokens 64 `
  --cache-mib 256 --resident-mib 2048 `
  --transfer-mib 2048 --staging-mib 256
```

The command expects a compatible local tokenizer when using text prompts. Token IDs are checked against the model vocabulary before native loading. The model context bounds the prompt plus continuation. Timing fields describe the current run only; they are not a performance guarantee.

The native Segment bridge is in `openagent.adaptive_engine.segments.native_segment_bridge`. It uses OpenAgent's lifecycle and transfer interfaces and does not claim upstream ABI compatibility. Native execution tests include `tests/engine/test_native_olmoe_cli.py` and `tests/engine/test_native_segment_executor.py`.
