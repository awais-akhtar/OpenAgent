# Ultra-Scale CPU Model Engine

`UltraModelEngine` (`openagent/domain/models/ultra_model_engine.py`, id `openagent-tiered-inference-v1`) plans and launches very large sharded GGUF models on CPU through `llama-server`. It does not execute tensors itself. It estimates whether a model fits, predicts a throughput bound, builds a `llama-server` command, manages the process, and checks model output against supplied evidence. The prediction is an estimate; this checkout has not verified real launches of 200B-class models, storage bandwidth or throughput.

## Planning

`POST /api/ultra-model/plan` takes a registered manifest or an inline specification (name, `architecture` `dense` or `moe`, `parameter_count_b`, optional `active_parameter_count_b` for MoE, `quantization_bits`, shard paths, optional draft model), a context length (256 to 1,048,576 tokens) and optional hardware overrides.

- Weight bytes: the larger of the real shard size on disk and 65% of `parameters * bits / 8 * 1.06`. The floor stops a placeholder file from passing as a large model.
- KV cache: `0.5 MiB * sqrt(active_params_B / 7) * type_factor * context_tokens`, with factors such as 1.0 for f16, 0.55 for q8_0 and 0.30 for q4_0. This is a rough scaling rule, not the model's exact KV size.
- Runtime buffer: 1.2% of active weight bytes, between 768 MiB and 4 GiB.
- Usable RAM: `min(0.85 * available, total - max(1.5 GB, 0.15 * total))`.

The mode is `resident-mmap` if weights, KV cache and buffers fit in usable RAM; `out-of-core-mmap` if they do not but all shard files exist; otherwise `planning-only`. `launchable` is true only when the shard files exist and the mode is not `planning-only`. The older `trusted-rpc-sharded` mode is not produced: weights always stay file-backed on local NVMe, remote nodes passed to the planner are ignored with a warning, and `build_command` refuses a plan that contains them.

Throughput is a bandwidth bound. Seconds per token is the resident active bytes over memory bandwidth plus the active bytes that must be read from storage over disk bandwidth. Tokens per second is `efficiency / seconds_per_token` with efficiency 0.58 (resident) or 0.32 (out of core), multiplied by 1.35 with a draft model or 1.12 with n-gram speculation. For MoE models the active bytes scale with active parameters, while capacity uses the whole file set. Defaults are 25 GB/s memory (`OPENAGENT_MEMORY_BANDWIDTH_GBPS`) and 1.5 GB/s disk (`OPENAGENT_DISK_READ_GBPS`). `POST /api/ultra-model/calibrate` measures a memory copy and a buffered file write and read on a 8 to 256 MB sample; the result is directional and the buffered read overstates cold storage reads. `interactive_predicted` requires at least 2 tokens/s and a warm first token within 1.5 s. A 200B model at 2 bits is about 47 GiB of weights and needs a read of all active weights per token for a dense model; the planner reports bandwidth-bound speeds well below interactive for such configurations on typical hardware.

## Launch

`POST /api/ultra-model/launch` requires `approved: true` in the body and shard (and draft) files on NVMe storage (checked by the same admission test as the whisper.cpp model). The command uses `llama-server`, found via the request, `OPENAGENT_LLAMA_SERVER`, or `PATH`. The host must be loopback, ports are 1024 to 65535 (default 8081), and the flags include `--mmap`, `--warmup`, `--cont-batching`, `--cache-prompt`, `--cache-reuse 64`, `--metrics` and `--offline`, with a quantised KV cache (default q8_0) and one parallel slot unless the model is resident (two). Speculation is a draft model if one exists, otherwise llama.cpp's n-gram mode. Memory is mapped, never locked (`mlock` is off). A background monitor waits for the server to become ready (`OPENAGENT_ULTRA_STARTUP_TIMEOUT`, default 900 s, at least 30) and a keep-warm heartbeat runs every `OPENAGENT_ULTRA_KEEPALIVE_SECONDS` (default 300, at least 30). `POST /api/ultra-model/sessions/{id}/stop` terminates the recorded process after checking its image name.

Manifest shards are discovered from the first file when named `<prefix>-00001-of-0000N.gguf`; the rest of the contiguous set is located and validated.

## Request routing

`POST /api/ultra-model/route` scores a prompt as `min(1, words / 180 + 0.12 * complexity-keywords)`, plus 0.18 if it contains braces, brackets, backticks or newlines. A score of 0.28 or more, or `high_assurance: true`, selects the target model; otherwise the small local model handles the request. This is a keyword heuristic.

## Output verification

`POST /api/ultra-model/verify` compares an answer with supplied evidence texts. The answer is split into sentences. Each sentence of three or more content tokens gets a support score from token overlap with the best evidence passage. A claim counts as supported at a score of 0.45 or more, and is flagged contradictory if its negation polarity differs from the best passage at that score. The result status:

| Status | Condition |
|---|---|
| `rejected` | A `[S#]` citation points outside the evidence list, a contradiction was flagged, or expected JSON does not parse. |
| `verified` | At least 80% of claims supported, and, if citations are required, at least 75% of claims carry a valid citation. |
| `review` | At least 50% supported and at least 40% cited. |
| `abstain` | Everything else, including no evidence. |

This is lexical overlap, not entailment. A paraphrase can score low and a claim that reuses the evidence's words can score high. It is a screening check; high-assurance uses need their own acceptance rule.

## Distributed inference

Not supported. llama.cpp's RPC backend is experimental and unauthenticated, and this engine does not use it. `OPENAGENT_ENABLE_LLAMA_RPC` and `allow_distributed` are not honoured for launching.

## Routes

```text
GET  /api/ultra-model/status | /manifests | /plans | /sessions
POST /api/ultra-model/manifests | /plan | /route | /calibrate | /launch | /warmup | /verify
POST /api/ultra-model/sessions/{id}/stop
```

A planning request with no model files:

```json
{
  "project": "default",
  "specification": {"name": "200B Q2 planning profile", "architecture": "dense",
                    "parameter_count_b": 200, "quantization_bits": 2},
  "context_tokens": 2048
}
```

Model paths, prompts, caches and reports stay in the data directory, and each manifest, plan, calibration, launch, warmup, verification and stop is audited. Tests: `python -m unittest tests.model_providers.test_ultra_model_engine -v`.
