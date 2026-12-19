# Native CED Equation Path

`NativeDeepSeekV41CED` runs a bounded dense FP32, single-head encoder/decoder in C. It is an equation fixture, not a reader for published DeepSeek checkpoints. It excludes RoPE, MoE, mHC, Engram and quantised caches; the [Engram](engine-native-deepseek-v41-engram.md) and [mHC](engine-native-deepseek-v41-mhc.md) components are not composed into it.

```mermaid
flowchart LR
    Tokens --> Encoder
    Encoder --> Final[Encoder final hidden states]
    Final --> KV[Decoder global KV and compression gates]
    KV --> Full[Full selection and candidate blocks]
    Full --> Reindex[Candidate-restricted reindex]
    Reindex --> Reuse[Shared selection reuse]
    Reuse --> Head[Normalization and vocabulary logits]
    Head --> Commit[Atomic history commit]
```

Local attention is causal and windowed. Completed compression groups use per-channel softmax pooling. Decoder global KV is projected from the encoder's final states, not from decoder hidden states. Full, reindex and reuse modes have explicit phase-local owners, and ties break by ascending entry ID.

Build a `DeepSeekV41CEDConfig`, supply the FP32 tensors listed by `ced_tensor_shapes`, and load a compiled `native_deepseek_v41_ced.c`. `forward` returns logits for the given tokens; `snapshot`, `restore` and `reset` manage token history bound to the model identity. Chunked calls replay the committed history, so this is not a persistent-KV implementation.

`ced_fixture_document(config)` and `load_native_ced_fixture` (in `native_deepseek_v41_checkpoint.py`) read FP32 SafeTensors shards for the fixture. The loader checks the native ABI, all tensor metadata and memory admission before reading payloads. Its model marker is `openagent_v41_dense_ced_fixture`, and publisher model identifiers are rejected. Output is staged before commit. Memory admission counts allocations; it is not an RSS limit or sandbox.

`tests/engine/test_native_deepseek_v41_ced.py` compares logits with NumPy equations and checks the decoder KV source, chunk equivalence, snapshots and failure rollback. Publisher checkpoint parity and accelerator speed are not tested.
