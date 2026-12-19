# Native DeepSeek V4.1 Engram

A bounded C implementation of the Engram memory module with a ctypes wrapper (`NativeDeepSeekV41Engram`, exported lazily from `openagent.adaptive_engine`). The implementation is not a decoder or checkpoint loader, and it has no V4 alias or automatic compilation.

## Sources

- [V4.1 report, section 2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2): Engram keeps compression, multi-head hashing, contextual gating and multi-branch integration and drops the causal convolution. Orders are 2, 3 and 4 with eight heads and 2048 embedding dimensions per order. Tables use distinct prime sizes around 16M rows, embeddings and projections are FP8, and the modules sit at zero-indexed layers 1 and 14.
- [Engram paper, sections 2.2 to 2.4](https://arxiv.org/html/2601.07372v1#S2): compressed-token suffixes feed multiplicative-XOR hashing, retrieved head vectors are concatenated, query and key RMS normalisation precedes a sigmoid dot-product gate, and branches share the retrieved memory and value projection but have their own key projections and gates.

The code follows these equations. The sources do not fix the hash constants, token compression map, padding convention, table primes, tensor packing or FP8 scales needed for checkpoint parity, and none are assumed.

## Contract

The private ABI is version 1 and needs a 64-bit host. The C source defines `oa_engram_head`, `oa_engram_config` and `oa_engram_state`, which the Python structures mirror. The caller supplies valid, aligned allocations covering the declared counts, since C cannot check a foreign pointer's real size, and must not mutate configuration, weights, state or inputs during a call.

- Orders 2, 3 and 4 must all be present, with 1 to 24 heads in total. A head has an order, width 1 to 256, rows 1 to 33,554,432, a uint64 seed, four uint64 multipliers (only the first `order` are used) and a const row-major FP32 table of exact size. Primality and distinct table sizes are the configuration's responsibility.
- Inputs are uint32 compressed-token IDs, not raw tokenizer IDs. Vocabulary size and a valid padding ID are required, and no compression is assumed. Missing left context uses the padding ID and still performs lookups for every order.
- For suffix IDs `g[0..order-1]` (oldest first) the hash is `seed XOR ((g[0]*m[0]) mod 2^64) XOR ...`, reduced modulo the head's rows. This is a configurable contract, not the publisher's constants.
- Head descriptor order is the concatenation order. Memory width is the sum of head widths, at most 6144 (8 heads of width 256 for each of 3 orders).
- Hidden width is 1 to 256 and branches 1 to 8. Key weights are `[branches, dim, memory]`, shared value weights `[dim, memory]` and query/key RMS scales `[branches, dim]`. Epsilon is positive and finite. There are no projection biases or query projections.
- Outputs are gated deltas `[tokens, branches, dim]` and row indices `[tokens, heads]`. The decoder adds the deltas to its residuals. There is no convolution, SiLU, attention, MoE or CED here.

Per token and branch:

```text
e = concatenate(table[configured_hash(suffix)] for head in descriptor_order)
k[b] = W_key[b] e
v = W_value e
q_norm[b] = hidden[b] / sqrt(mean(hidden[b]^2) + epsilon) * query_scale[b]
k_norm[b] = k[b] / sqrt(mean(k[b]^2) + epsilon) * key_scale[b]
gate[b] = sigmoid(dot(q_norm[b], k_norm[b]) / sqrt(dim))
delta[b] = gate[b] * v
```

All arithmetic, addressing and state transitions are in C; Python validates geometry and packs buffers. Values are FP32, with dot products and RMS sums in double, and projected keys and values rounded to FP32 before gating. The sigmoid uses a sign-stable form. This implementation is not FP8 parity.

## State and admission

`oa_v41_engram_state_init(state, capacity)` initialises a caller-owned state holding up to 4096 IDs (capacity 1 to 4096). `oa_v41_engram_run` appends 0 to 256 IDs per call and keeps the history needed for later suffixes. There is no hidden-state or convolution cache and no silent eviction. `oa_v41_engram_rollback(state, length)` drops everything after an earlier accepted length and clears the dropped IDs. It does not undo returned outputs or other components' state, and growing the length again needs a replay.

Weights must fit an explicit `weight_budget` and the native cap of 2^28 FP32 elements (1 GiB). The binding admits geometry before copying. C never writes the weights; Python keeps private copies so later edits to caller lists cannot change execution.

For `T` tokens, `B` branches, hidden width `D`, memory width `M` and `H` heads, the temporary budget must cover exactly `4 * (T*B*D + M + 2*D + T*H)` bytes (staged deltas, one workspace and staged indices). The state, weights and caller buffers are extra. Empty calls allocate nothing.

Errors: 1 invalid geometry, ID, state, count, capacity or alias; 2 admission or allocation failure; 3 non-finite input, selected weight or intermediate. Outputs and state are unchanged by any rejected run. Dense weights, scales and hidden inputs are checked for finiteness, but table entries only when retrieved. Output spans must not overlap each other, the inputs, weights, configuration or state. Capacities count elements. Reserved fields must be 0. The wrapper serialises calls and close with a lock.

## Tests

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_native_deepseek_v41_engram.py -v
```

The test builds a private library (MSVC x64 `/W4 /WX /O2 /fp:strict /LD`, otherwise C99 `-Wall -Wextra -Werror`) and compares against scalar and NumPy equations: uint64 wraparound, left padding, multiple orders and heads, concatenation, RMS scales, shared values, branch gating, full versus chunked runs, every short-sequence split, rollback and replay, capacity and maximum bounds, read-only weight copies, the exact temporary budget, malformed geometry, overflow and aliasing.

## Limits

Hidden width 256 and the 1 GiB cap rule out publisher-scale tables. Not covered: FP8 decoding and scales, publisher hash, layout and compression metadata, RDMA prefetch, GPU execution, training updates, CED or mHC integration, tokenisation and checkpoint parity.
