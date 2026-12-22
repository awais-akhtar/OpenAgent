# OpenAgent documentation

An index of the documents in this directory. The root [README](../README.md) covers installation and scope; this page tells you where each topic is written up. The pages describe the current source. A page that is only a historical snapshot says so at the top.

## Start here

- [Architecture](ARCHITECTURE.md): layers, data flow and the trust boundary.
- [Repository structure](repository-structure.md): who owns which directory, and the package layout.
- [Where new files go](CONTRIBUTING-STRUCTURE.md): placement, naming and moving files.
- [Architecture decisions](DECISIONS/): [0001, local-first bootstrap](DECISIONS/0001-local-first-bootstrap.md).
- [Feature status](feature-status.md), [production readiness](production-readiness.md), [releases](RELEASES.md).
- [Windows desktop](windows-desktop.md) and the [installer notes](../installers/windows/README.md).
- [Deployment](deployment.md): the legacy container and Kubernetes reference. It is not a supported setup.

## Models and engine

- [Model gateway](model-gateway.md), [provider configuration](provider-configuration.md), [provider certification](provider-certification.md).
- [Local AI infrastructure](local-ai-infrastructure.md): the model registry, memory-fit planning and benchmarks.
- [Adaptive execution engine](adaptive-execution-engine.md): an overview of the engine, its folder groups and the short-name lookup rule.
- [Ultra-scale CPU model engine](ultra-cpu-model-engine.md) and [advanced RAG and CPU engine](advanced-rag-and-cpu-engine.md).
- [Unified runtime and capability routing](unified-runtime-and-capability-routing.md).

### Engine references (`engine/`)

Each file covers one component: how it works, how it is tested and what it does not do.

- Execution and integration: `engine-integration`, `engine-execution-service`, `engine-execution-implementation`, `engine-scalable-execution`, `engine-parity`, `engine-model-families`, `expert-streaming`, `engine-publisher-loading`, `engine-wholemodel-validation`.
- Quantised formats: `engine-packed-quantization`, `engine-grouped-int4`, `engine-fp8-block`, `engine-q4-0`, `engine-q4-1`, `engine-q5-0`, `engine-q5-1`, `engine-q8-0`, `engine-q8-0-native`, `engine-e8-caller`, `engine-native-mxfp4`.
- Native C execution: `engine-segment-abi`, `engine-native-segment-execution`, `engine-native-operator`, `engine-native-tensor-ops`, `engine-native-checkpoints`, `engine-native-decoders`, `engine-native-families`.
- Model families: `engine-native-mixtral`, `engine-native-qwen4`, `engine-native-qwen35-vision`, `engine-native-qwen35-multimodal`, `engine-native-glm-dsa`, `engine-native-glm5-next`, `engine-native-inkling`, `engine-native-kimi`, the `engine-native-kimi-k3*` series with `engine-k3-execution`, and `engine-native-deepseek-v4`, the `engine-native-deepseek-v41*` series and `engine-v41-execution`.
- Platform validation: `engine-platform-certification`, `engine-linux-validation`, `engine-cuda-hip-validation`, `engine-metal-validation`.

## Application subsystems

- [Multi-agent runtime](multi-agent-runtime.md).
- [Autonomous software engineering (CodeQ)](autonomous-software-engineering.md) and the [project identity contract](project-identity-contract.md).
- [Chat, memory and research](chat-memory-and-research.md), [knowledge engine](knowledge-engine.md), [knowledge archive contracts](knowledge-archive-decision.md), [local intelligence services](local-intelligence-services.md).
- [Workflows](WORKFLOWS.md), [workspace and assistant](workspace-assistant.md), [communication hub](communication-hub.md), [browser automation](browser-automation.md).
- [Semantic memory, media and voice](semantic-media-voice.md), [dashboard control surface](dashboard-control-surface.md), [operational modules](operational-modules.md), [lifecycle surfaces](lifecycle-completion.md).
- [Developer platform](developer-platform.md), [production runtime](production-runtime.md), [enterprise and team deployment](enterprise-deployment.md).
- The frontend source is described in [frontend/README.md](../frontend/README.md).

## Privacy and security

[Local-first data model](local-first.md), [privacy and security model](privacy-security.md), [security and privacy hardening](security-privacy-hardening.md), and the repository [security policy](../SECURITY.md).

## Science (`science/`)

Start with [Scientific AI](scientific-ai.md), then the [instrument control framework](science-instrument-framework.md). The detail pages are [agents](science/scientific-agents.md), [computing](science/scientific-computing.md), [engineering optimisation](science/engineering-optimisation.md), [multimodal science](science/multimodal-science.md), [verification](science/scientific-verification.md) and [materials discovery](science/materials-discovery.md).

## Policy and reference

[Research legacy attribution policy](research-legacy-attribution-policy.md) and [documentation assets](assets/README.md).

## Not published

`.gitignore` keeps audit logs, design working files, archived reports and the test suites out of the repository. The images these pages use are in `assets/`.
