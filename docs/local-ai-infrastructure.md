# Local AI Infrastructure

`openagent/domain/models/local_ai.py` keeps a registry of local models, plans which model and settings suit the machine, and manages downloads, benchmarks and quantisation plans. Routes are in `openagent/routes/local_ai_routes.py`. For the heterogeneous CPU/GPU/NPU runtime see [Adaptive Execution Engine](adaptive-execution-engine.md).

## What it does

- Registers models (Ollama, llama.cpp `.gguf`, others) in the project store, with a lifecycle state and a failure-reason taxonomy.
- Detects hardware: RAM, CPU count, GPU presence.
- Produces a runtime profile for a RAM budget (below).
- Downloads or pulls models only with explicit network approval.
- Benchmarks a registered model by sending one prompt through the model gateway and recording latency and a words-per-second figure. Token counts are whitespace-split word counts, not tokeniser tokens.
- Records quantisation plans, cluster plans and fine-tuning or LoRA job records. These are plans and records; no converter, scheduler or trainer is bundled. A cluster plan stores a node count and a shard count (`min(nodes, cpu_count)`) and does nothing else.

## Runtime profiles

`GET /api/local-ai/smooth-runtime?task=chat&target_ram_gb=8` and `GET /api/core/runtime?task=research` choose a profile from RAM (or the supplied `target_ram_gb`). The values come from `smooth_runtime_profile` in `openagent/infrastructure/runtime/core_runtime.py`.

| RAM | Tier | Bits | Context | Max output | Workers | Chat | Code |
|---|---|---|---|---|---|---|---|
| 4 GB or less | survival-cpu | 1 (1.58 effective) | 1024 | 192 | 1 | gemma3:1b | DeepSeek Coder 1.3B |
| over 4 to 6 | micro-cpu | 2 | 1536 | 256 | 1 | Gemma 3 2B | DeepSeek Coder 1.3B |
| over 6 to 8 | ultra-light-8gb | 3 | 2048 | 384 | 1 | Gemma 3 2B | Qwen2.5 Coder 3B |
| over 8 to 12 | light-cpu | 4 | 3072 | 512 | up to 2 | Phi-4 Mini | Qwen2.5 Coder 3B |
| over 12 | standard-cpu | 4 | 4096 | 768 | up to 3 | Phi-4 Mini | Qwen2.5 Coder 3B |
| GPU present and 16 GB or more | balanced-gpu | 4 | 6144 | 768 | up to 4 | Phi-4 Mini | Qwen2.5 Coder 3B |

Research uses Llama 3.2 3B (extraction) at 8 GB, Phi-4 Mini up to 12 GB, and Qwen2.5 7B Q4 from 16 GB. The quantisation mode (`OPENAGENT_QUANTIZATION_MODE`, or `quantization_mode` in the request) can be `auto`, `maximum-compression` (one bit fewer, context at most 2048, output at most 384, one worker) or `below-2bit` (1.58 bits, context at most 1536, output at most 256, one worker). These are planning defaults chosen by RAM; they are not measurements of speed on any machine.

The gateway passes context tokens, output tokens, worker count, temperature and top-p to Ollama and llama.cpp. `OPENAGENT_MODEL_TIMEOUT_SECONDS` sets the request timeout. The default is 35 s, clamped to 5 to 900 s. `OPENAGENT_VISION_TIMEOUT_SECONDS` defaults to 180 s and is never below the model timeout. Voice speech-to-text uses a configured whisper.cpp CPU model; the optional Vosk engine is limited to partial streams and its model is released when the last stream closes.

## Routes

| Route | Purpose |
|---|---|
| `GET /api/local-ai/status`, `/models`, `/hardware`, `/adapters`, `/marketplace`, `/benchmarks` | Inspection. |
| `GET /api/local-ai/setup/status` | Whether `ollama`, `llama-server` or `llama-cli` are present and their loopback servers reachable. Local checks only. |
| `POST /api/local-ai/models/register`, `/models/download` | Register a model; download one. |
| `POST /api/local-ai/models/setup-chat`, `/models/setup/job` | Set up a chat model, directly or as a background job with progress and cancellation. |
| `GET /api/local-ai/jobs`, `/jobs/{id}`; `POST /jobs/cancel` | Job records. Cancelling a CLI pull terminates the process. |
| `POST /api/local-ai/ollama/pull`, `/llamacpp/register` | Pull an Ollama model; register a local `.gguf` and return a `llama-server -m "<file>" --host 127.0.0.1 --port 8080` command. |
| `POST /api/local-ai/models/delete` | Remove a model after a dependency check. |
| `POST /api/local-ai/models/quantize`, `/auto-quantize` | Quantisation plan records. `auto-quantize` estimates memory from parameter count, effective bits, context and CPU strategy; it does not produce a converted file. |
| `POST /api/local-ai/benchmark`, `/cluster-plan` | Benchmark; cluster plan record. |
| `GET /api/local-ai/models/{id}/probe`; `POST /models/{id}/dependencies`, `/models/{id}/tools` | Per-model probe, dependency and tool metadata. |

Setup details. `setup-chat` pulls through Ollama only when `allow_network=true`, using the CLI or, when only the Windows app is running, Ollama's local HTTP pull API. If only llama.cpp is present it asks for a local `.gguf` because llama.cpp has no pull command. Deletion with `delete_file=true` removes an Ollama model through `ollama rm` or its loopback API. A file is deleted only if it is inside OpenAgent's model directory; an imported external model is unregistered and its file left untouched.

## Network boundary

Local file imports need no approval. HTTP and HTTPS downloads and Ollama pulls require `allow_network=true`. Downloads, pulls and GGUF registrations are written to the audit log.

## Accelerator install (Windows)

The OpenVINO path runs in a separate Python 3.12 environment so the main environment never imports model weights during hardware discovery:

```powershell
.\installers\windows\setup-accelerator.ps1
```

`-WithConversionTools` plus `convert-openvino-model.ps1` prepares a local INT4 GenAI checkpoint. GGUF models always run on llama.cpp; NPU placement applies only to formats and operators OpenVINO accepts.
