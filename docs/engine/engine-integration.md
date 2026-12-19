# Adaptive Engine Runtime Integration

The adaptive compiler and local execution engine are implemented in `openagent/adaptive_engine`. The application accesses them through its existing gateway and storage interfaces (`OpenAgentStore` and the current route contracts). This integration keeps engine state within the established application storage model.

## Resident OpenVINO sessions

`worker.py` retains loaded OpenVINO models in resident sessions. A session is reused only when the signature over the model path, device, device properties, and scheduler options matches (`_session_signature`, `_scheduler_signature`). Changing a CPU tuning property or batching setting therefore triggers a model reload. Worker status reports the first 16 characters of the signature as `configuration_fingerprint`.

Before compilation, optional CPU tuning properties are filtered against the installed OpenVINO build (`_filter_cpu_properties` queries `SUPPORTED_PROPERTIES`). A hint unsupported by an older runtime is dropped rather than causing model loading to fail. The ordering of GPU, NPU, and CPU for `auto` device targets was not re-verified for this document; consult `worker.py` and `probe.py` for the implementation.

Hardware discovery, compilation caches, model weights, and benchmark records remain on the local machine. The adaptive runtime sends no telemetry.

See [engine-model-families.md](engine-model-families.md) and [engine-execution-service.md](engine-execution-service.md) for the native families and session layer.
