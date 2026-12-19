# Adaptive Execution Engine

`openagent/adaptive_engine/` inspects a model file and the current machine, plans how to run it on the available CPU, GPU and NPU devices, and (optionally) compiles and measures it through a vendor backend. This page covers the planning compiler and the direct OpenVINO runtime. The package also holds family-specific exact decoders, native kernels, expert stores and evidence tooling for large mixture-of-experts models; those are indexed in the [engine README](../openagent/adaptive_engine/README.md).

Only `runtime.py` touches OpenAgent's SQLite store. Compile, benchmark and tuning records and every action go to the local audit log.

## Source layout

Modules sit in folders by function. Documents and receipts refer to a module by its short name (`native_glm_dsa.py`, `segment_math.c`). `openagent.adaptive_engine.engine_paths.locate_engine_module(root, name)` resolves a name, and `locate_engine_file` does the same for `.c` and `.h` files. A short name that matches more than one file is ambiguous and does not resolve, so file names must stay unique across folders.

| Folder | Holds |
|---|---|
| `accelerators`, `cpu_kernels` | Device runtimes and policy; CPU kernel dispatch, autotuning, AOT cache |
| `distributed`, `speculative`, `serving` | Tensor parallel sessions; speculative decoding; request scheduling and batching |
| `experts` | Packed and quantised expert formats and expert stores |
| `residency`, `recovery` | Memory residency and prefetch; cache and generation recovery |
| `segments`, `native_ops`, `native/` | Segment and edge ABI and executor; tensor ops; shared C sources |
| `publisher_loading`, `evidence` | Checkpoint loading; evidence tooling |
| `families/<family>` | `deepseek`, `glm`, `inkling`, `kimi`, `mixtral`, `olmoe`, `qwen35`, `qwen3moe`, `qwen4` |
| `k3_execution`, `v41_execution`, `scalable_execution`, `wholemodel_validation`, `platform_certification`, `publisher_checkpoint` | Subsystems for specific model families and evidence |

Hardware receipts bind to hashes of engine source files, so a receipt captured before a file changes no longer matches it and must be captured again. The per-component pages in [engine/](engine/) state which receipts each component needs.

## Planning compiler

The planner id is `openagent-coherent-phase-planner-v1` (`compiler.py`). It combines established techniques and makes no claim of novelty or superiority without cross-engine benchmarks.

1. Inspection. GGUF v2 and v3 headers (including split shards), SafeTensors headers (with offset and size validation) and OpenVINO XML IR are parsed without reading weights. ONNX is parsed locally, or in the isolated accelerator environment when the main Python lacks ONNX, returning bounded graph metadata. The result is a model IR of graph, tensor and kernel nodes that records quantisation, layout, alignment, sensitivity, attention state, MoE experts, context and placement.
2. Precision. Each node gets a precision under a memory budget and a quality-loss limit (for example `memory_budget_gb`, `quality_loss_limit`).
3. Placement. Prompt prefill is solved first, then token decode. Each phase is a dynamic program over nodes and devices that prices compute, memory traffic, dispatch, synchronisation and device transfer, and adds a hysteresis term (1.25 times the transfer time) when a placement changes device, so a move must pay for itself. Decode receives a soft preference for the prefill residency but may move when the model shows a benefit.
4. Kernel candidates. The compiler emits bounded kernel candidates for vendor lowering. OpenVINO or llama.cpp produces the machine code; OpenAgent does not mark an unverified kernel as executable.
5. Autotuning. A tuning result is saved only after the candidate matches a NumPy FP32 reference.
6. KV cache and scheduling. `kv/session`, `kv/append` and `kv/release` manage paged KV metadata with shared prefixes, copy-on-write, priorities and deterministic eviction. `scheduler/queue` and `scheduler/next` order compatible micro-batches by deadline with fairness aging, decode priority and power-mode limits. These manage metadata and ordering; they do not run a model.

Costs come from an analytic model with per-device efficiency factors, so a plan is an estimate until measured.

## Plan states

- `planned`: analytic placement only; it may include a conversion step.
- `compiled`: the vendor backend accepted the model, at the planned precision, on the selected device.
- `verified`: full-model output passed a numerical reference check. The default absolute tolerance is 0.03 and can be set per request.

A synthetic device benchmark can be `verified` while a model remains `planned`; the API reports these scopes separately.

## Formats and backends

| Input | Inspection | Execution path |
|---|---|---|
| GGUF | Native parser | llama.cpp (CPU, SYCL, Vulkan, CUDA, HIP or Metal, depending on how it was built locally) |
| SafeTensors | Native parser | Needs conversion to GGUF, ONNX or OpenVINO IR |
| ONNX | Local or isolated parser | OpenVINO CPU, GPU or NPU; ONNX Runtime CPU |
| OpenVINO XML and BIN | Native XML parser | OpenVINO CPU, GPU or NPU |

The planner never places a GGUF model on an NPU because no such path has been validated. An NPU benefits only from a model exported for it with OpenVINO GenAI; models served by Ollama or plain llama.cpp do not become NPU workloads because an NPU is present.

## Installing the accelerator runtime (Windows)

OpenVINO and ONNX run in a separate Python 3.12 environment so the main environment stays small.

```powershell
.\installers\windows\setup-accelerator.ps1
```

This creates `.accelerator-venv`, installs pinned packages and prints the CPU, GPU and NPU devices OpenVINO reports. Set `OPENAGENT_ACCELERATOR_PYTHON` to use a different interpreter. The interpreter is validated by launching it; a stale Microsoft Store alias is not accepted. To use a standalone interpreter:

```powershell
.\installers\windows\setup-accelerator.ps1 -PythonVersion 3.12 -BasePython C:\Python312\python.exe
```

To convert a Transformers checkpoint to an INT4 OpenVINO GenAI model:

```powershell
.\installers\windows\setup-accelerator.ps1 -WithConversionTools
.\installers\windows\convert-openvino-model.ps1 `
  -Model "D:\models\Phi-4-mini-instruct" `
  -OutputDirectory "D:\models\Phi-4-mini-int4-ov" `
  -WeightFormat int4
```

Conversion is offline for a local directory. A remote model id is refused without `-AllowNetwork`, and repositories with custom model code additionally need `-TrustRemoteCode`.

## Direct runtime

`accelerators/device_runtime.py` starts one long-lived worker in the accelerator environment. The worker owns the OpenVINO core, compiled models, infer requests and GenAI pipelines, and keeps them resident between requests. It talks over inherited stdin and stdout pipes, listens on no port, and serialises requests; a failed generation is not retried automatically. Its import environment is isolated from the host (`PYTHONHOME`, user site packages and the desktop virtual environment are excluded) so that mixed binary wheels cannot make a provider appear available while real requests fail.

Calibration (`direct/calibrate`) runs deterministic inputs on each target and compares outputs with the CPU result. A device that fails to compile is recorded as a failed candidate and the others are still evaluated. Only numerically valid candidates can win, and the winner feeds later compiler plans. Evidence, winner and model fingerprint are stored locally.

For chat through a converted model:

```powershell
$env:OPENAGENT_OPENVINO_MODEL_DIR = "D:\models\Phi-4-mini-int4-ov"
$env:OPENAGENT_OPENVINO_DEVICE = "GPU"          # default CPU
$env:OPENAGENT_OPENVINO_MODEL_ID = "phi4-mini-direct"
```

This exposes a network-free `openvino-direct` provider. Tokens stream from the worker, and time to first token is recorded separately from total latency. Completion, streaming and embedding calls from the desktop launcher pass through the adaptive gateway. Identical repeated embeddings are served from an in-process cache that returns copies.

## Model roles

Role profiles are stored per project: provider, model, hardware target, optional GenAI directory, enabled flag and a visible system prompt, for the roles chat, code, reasoning, research, supervisor, draft, vision and voice. Provider and model options come from the live model gateway.

`supervised-code` runs the reasoning role (plan and acceptance checks), the code role (implementation), then the supervisor, whose reply starts with `APPROVED` or `REVISE`. On `REVISE` the code role receives the feedback and retries, up to `max_rounds` (default 2, at most 6). A custom sequence runs any enabled roles in order, each seeing the previous visible outputs. Every role call is stored as an orchestration turn and audited. Only visible plans and reviews are stored. A provider marked external is called only if the request sets `allow_external=true`, and that is audited.

## API

```text
GET  /api/adaptive-engine/status | /hardware | /plans | /benchmarks | /tuning
GET  /api/adaptive-engine/direct/status | /direct/calibrations
GET  /api/adaptive-engine/role-options | /roles | /orchestrations
POST /api/adaptive-engine/inspect | /compile | /benchmark | /autotune
POST /api/adaptive-engine/kv/session | /kv/append | /kv/release
POST /api/adaptive-engine/scheduler/queue | /scheduler/next
POST /api/adaptive-engine/direct/load | /load-llm | /infer | /generate
POST /api/adaptive-engine/direct/benchmark | /calibrate | /unload | /stop
POST /api/adaptive-engine/roles | /orchestrate
```

```powershell
$body = @{
  project = "default"; path = "D:\models\model.onnx"
  prompt_tokens = 512; context_tokens = 4096; memory_budget_gb = 12
  quality_loss_limit = 0.08; power_mode = "balanced"; backend_compile = $true
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/api/adaptive-engine/compile `
  -ContentType application/json -Body $body
```

## Measurements

One workstation (Intel Core Ultra 7 255H, Arc 140T GPU, Intel AI Boost NPU), OpenVINO 2026.2.1, measured 2026-07-11:

| Device | Target | Result | Max absolute error |
|---|---|---|---|
| CPU | CPU | verified | 0.00024360 |
| Arc 140T GPU | GPU.0 | verified | 0.00034451 |
| AI Boost NPU | NPU | enumerated; compiler fails (`ZE_RESULT_ERROR_UNKNOWN`) | not run |

The CPU and GPU rows come from a small FP16 matrix and Tanh probe against a NumPy FP32 reference, not from a language model. An ONNX model also compiled to `GPU.0` through the API. The NPU is listed by OpenVINO but its current vendor compiler fails before execution, so it is not used for generation.

On 2026-07-15 the managed Qwen 2.5 1.5B INT4 OpenVINO GenAI model (`models/openvino/qwen2.5-1.5b-instruct-int4-ov`) ran through the gateway and worker. The first request, including worker start and GPU compile, took 12.4 s; the next distinct request on the resident model took 0.85 s. The same model on the NPU failed with the same vendor error, so the verified GPU route is kept. These are single observations on one machine and are not throughput benchmarks.

## Limits

- A dense 200B model cannot be made interactive on a laptop whose memory cannot hold, or whose bandwidth cannot stream, its active weights. Paging from storage can make a model launch, not run fast. MoE models fare better because only selected experts are active. See [Ultra CPU Model Engine](ultra-cpu-model-engine.md) for planning such cases.
- GPU and NPU use depends on operator support, drivers, precision and context shape. A device is reported usable only after the runtime launches it, and a benchmark is `verified` only when its error is within tolerance.
- No distributed or external execution is enabled here.

## Privacy

Model paths and headers stay local. Compiler caches, benchmarks and tuning records are kept under the data directory and in SQLite. No telemetry is sent. The inspection probe is a local subprocess; the native worker opens no socket.

## Upstream references

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and its [SYCL backend](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md)
- [OpenVINO device query](https://docs.openvino.ai/2024/openvino-workflow/running-inference/inference-devices-and-modes/query-device-properties.html) and [GenAI on NPU](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html)
- [ONNX Runtime OpenVINO provider](https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html)
- [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) and [SafeTensors](https://github.com/huggingface/safetensors)
