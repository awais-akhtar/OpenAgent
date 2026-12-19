# Qwen4 Text Execution

`IndependentQwen4TextDecoder` implements the resident FP32 text equations in
NumPy. `NativeQwen4TextDecoder` runs transformer arithmetic in a caller-built
C library. Python owns buffers, validates configuration and publishes state
only after the full call succeeds.

```mermaid
flowchart TD
    Tokens[Token IDs and mask] --> Embed[Embedding and hyper streams]
    Embed --> Mixer[Hyperconnection mixing]
    Mixer --> Attention{Layer schedule}
    Attention --> Linear[Gated-delta recurrence]
    Attention --> Sparse[QSA compression and sparse indexing]
    Linear --> Experts[Shared and routed experts]
    Sparse --> Experts
    Experts --> PLE[Optional PLE hashed embeddings and convolution]
    PLE --> Residual[Hyper-stream update]
    Residual --> Next[Next layer]
    Next --> Head[Final normalization and vocabulary head]
    Head --> Commit[Commit attention and PLE state]
```

## Supported contract

The exact identity is `qwen4_exp_text`. Mixed linear/QSA schedules and PLE
are supported within the validated resident text configuration. Default 2D
text RoPE is supported; a visual wrapper, non-default rotary scaling,
quantized weights and streamed experts are not covered by this decoder.
Related Qwen3.5 delta and projection primitives are reused where their
equations agree. Model identity, tensor names, hyperconnections, QSA and PLE
remain Qwen4-specific.

Build `openagent/adaptive_engine/families/qwen4/native_qwen4.c` as a shared C library. Keep `native_qwen35.c`, `native_qwen4_hyper.c` and `native_qwen4_composition.c` beside it: the translation unit includes them. Pass that library explicitly to `NativeQwen4TextDecoder`.
Local files can be loaded through [native checkpoint loading](engine-native-checkpoints.md).

## Numerical checks

`tests/engine/test_independent_qwen4.py` (11 tests) compares tiny random-weight models against
the separately installed official Transformers 5.16.1 model. Coverage includes
cached/chunked execution, padding, router values, sparse attention, PLE hashing,
EOS handling, dilated convolution, sigmoid delta gates and greedy selection.
The compiled mixed QSA/PLE test disables NumPy normalization, softmax, delta,
expert and PLE arithmetic to detect a fallback. Late-head failure tests check
that committed state stays unchanged.

These are CPU checks on small test configurations. They are not a large-checkpoint benchmark, a throughput measurement or evidence of multimodal support.
