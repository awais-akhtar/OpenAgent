# Library-Backed MoE Model Families

`openagent.adaptive_engine.hf_moe.HFMoeAdapter` runs local, unquantised SafeTensors causal-language-model checkpoints for seven Transformers model types. Routed experts may optionally be kept on disk. This adapter integrates Transformers and Accelerate rather than implementing model operations independently: attention, routing, expert execution, cache updates, and generation are provided by those libraries. The natively implemented families are described in [engine-native-decoders.md](engine-native-decoders.md) and [engine-parity.md](engine-parity.md).

## Supported types

`hf_moe.SUPPORTED_MODEL_TYPES` is exactly these seven:

| Model type | Expert owner | Expert width | Sparse layers |
| --- | --- | --- | --- |
| `mixtral` | `model.layers.L.block_sparse_moe.experts.E` | `intermediate_size` | All |
| `qwen2_moe` | `model.layers.L.mlp.experts.E` | `moe_intermediate_size` | Configured sparse step, excluding MLP-only layers |
| `qwen3_moe` | `model.layers.L.mlp.experts.E` | `moe_intermediate_size` | Configured sparse step, excluding MLP-only layers |
| `olmoe` | `model.layers.L.mlp.experts.E` | `intermediate_size` | All |
| `qwen3_next` | `model.layers.L.mlp.experts.E` | `moe_intermediate_size` | Configured sparse step, excluding MLP-only layers |
| `glm4_moe` | `model.layers.L.mlp.experts.E` | `moe_intermediate_size` | After `first_k_dense_replace` |
| `deepseek_v3` | `model.layers.L.mlp.experts.E` | `moe_intermediate_size` | After `first_k_dense_replace` |

The adapter rejects model types outside this list. A Transformers model name alone does not establish compatibility. For example, the registry's `glm` identity maps to the older dense `GlmForCausalLM`, which has no expert modules.

## Loading and placement

The loader requires experts to be individually callable `ModuleList` entries and checks the exact set of configured layer and expert paths. Checkpoint headers must match the library model's full tensor names and shapes, allowing only valid tied-weight aliases. Shard indexes must agree with the shard contents. Installed Transformers versions that fuse expert banks into one tensor are rejected.

Placement applies only to exact expert owners, which may be stored on disk or resident on the CPU or an explicit CUDA device. Dense tensors, shared experts, routing-correction buffers, and recurrent or MLA projections remain resident. After dispatch, disk-placed expert tensors must be on the meta device.

## Family notes

- `qwen3_next` alternates gated full GQA attention with gated-delta linear attention. Linear layers keep convolution and recurrent state, not KV tensors. The loader needs an explicit mixed `layer_types` list. On CPU the library's torch fallback is used.
- `glm4_moe` is ordinary GQA with optional Q/K normalisation, partial RoPE, a dense prefix, shared experts and bias-corrected grouped sigmoid routing. It has no MLA or recurrent attention and is not GLM-5.
- `deepseek_v3` uses low-rank Q and KV projections with separate rotary and non-rotary key dimensions, shared experts and grouped sigmoid routing. The eager path expands keys and values into a `DynamicCache`, so it is not a compressed-latent cache engine. Attention and key/value head counts must be equal.
- `glm4_moe` and `deepseek_v3` do not return router logits, so tests read the real router modules with forward hooks and compare selected experts and weights.

## Tests

Tiny local checkpoints are compared against resident, fully disk-offloaded and mixed-placement adapters on logits, router logits, attention, cached decoding and greedy generation. Tied embeddings, sharded checkpoints, corrupt tensor headers, invalid placement and malformed geometry are also tested. These ran on CPU with Transformers 4.57.6. CUDA behaviour and production-scale memory and speed are not established.

## Families not supported here

GLM-5 (`glm5_next*`, `glm_moe_dsa`, `glm5_moe`), Inkling, Kimi (`kimi_k3`, `kimi_linear`), the Qwen3.5 and Qwen4 hybrids and DeepSeek V4 and V4.1 are not served by this adapter. The installed Transformers 4.57.6 has no configuration class for most of those names. They need independently specified equations, tensor layouts and numerical oracles, and several (FP4 experts, FP8 scales) exceed this adapter's unquantised tensor contract. Resident native decoders for several of them are listed in [engine-native-decoders.md](engine-native-decoders.md).
