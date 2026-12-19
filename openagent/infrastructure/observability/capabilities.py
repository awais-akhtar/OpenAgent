"""Local capability coverage report for the original OpenAgent vision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from openagent import __version__


@dataclass(frozen=True)
class CapabilityItem:
    name: str
    status: str
    evidence: tuple[str, ...]
    notes: str


@dataclass(frozen=True)
class CapabilitySection:
    name: str
    items: tuple[CapabilityItem, ...]


STATUS_LABELS = {
    "implemented": "A local implementation with cited source evidence. Optional dependencies, local services, or explicit external approval can still be required for some paths.",
    "partial": "Some functionality has source-backed local implementation, while part of the described capability is represented by records, plans, limited input coverage, or unfinished work.",
}


CAPABILITY_SECTIONS: tuple[CapabilitySection, ...] = (
    CapabilitySection(
        "Core Principles",
        (
            CapabilityItem(
                "Self-hosted local core",
                "implemented",
                (
                    "openagent/server.py",
                    "openagent/infrastructure/persistence/storage.py",
                    "Dockerfile",
                    "docker-compose.yml",
                ),
                "HTTP server binds locally by default and persists data in a local SQLite database.",
            ),
            CapabilityItem(
                "User-owned local data",
                "implemented",
                (
                    "openagent/infrastructure/persistence/storage.py",
                    "docs/local-first.md",
                    "SECURITY.md",
                ),
                "Events, conversations, audit records, workflows, and platform records are stored under the data directory.",
            ),
            CapabilityItem(
                "Offline-capable by default",
                "implemented",
                (
                    "openagent/model_gateway.py",
                    "openagent/domain/automation/workflows.py",
                    "openagent/domain/developer/developer.py",
                ),
                "Local provider, local workflows, and local webhook logs run without external services.",
            ),
            CapabilityItem(
                "Explicit external-boundary approval",
                "implemented",
                (
                    "openagent/model_gateway.py",
                    "openagent/domain/automation/workflows.py",
                    "openagent/domain/models/local_ai.py",
                    "openagent/domain/developer/developer.py",
                    "openagent/domain/security/security_privacy.py",
                ),
                "External model calls, workflow network actions, model downloads, webhooks, and egress records require explicit flags or approvals.",
            ),
            CapabilityItem(
                "Open standards and vendor independence",
                "implemented",
                (
                    "openagent/model_gateway.py",
                    "openagent/domain/developer/developer.py",
                    "openagent/domain/communications/communication.py",
                ),
                "The project exposes HTTP/JSON APIs, OpenAI-compatible model routing, CalDAV records, GraphQL-style reads, and MCP manifests.",
            ),
            CapabilityItem(
                "Local application runtime",
                "implemented",
                (
                    "pyproject.toml",
                    "Dockerfile",
                    "deploy/kubernetes/",
                    "openagent/desktop.py",
                    "installers/windows/",
                ),
                "A repository-run Python runtime, native desktop command, Windows installer assets, and local container/deployment manifests exist; the desktop install keeps the runtime in a private environment and is not published as a Python package.",
            ),
            CapabilityItem(
                "High performance and hardware acceleration",
                "partial",
                (
                    "openagent/domain/models/local_ai.py",
                    "openagent/model_gateway.py",
                    "openagent/application/production_runtime.py",
                ),
                "Hardware detection, adapter registry, benchmarks, streaming, and GPU plans exist. GPU acceleration coverage is adapter-dependent and is not certified across hardware.",
            ),
        ),
    ),
    CapabilitySection(
        "Unified Context Engine",
        (
            CapabilityItem(
                "Context event ingestion and search",
                "implemented",
                (
                    "openagent/domain/assistant/context.py",
                    "openagent/infrastructure/persistence/storage.py",
                    "tests/knowledge/test_storage.py",
                ),
                "Notes, activities, project facts, and imported communication records can be stored and searched locally.",
            ),
            CapabilityItem(
                "Conversation memory",
                "implemented",
                (
                    "openagent/domain/chat/chat.py",
                    "openagent/infrastructure/persistence/storage.py",
                    "tests/agents/test_chat_and_workflows.py",
                ),
                "Chats persist as local conversations with reusable message history.",
            ),
            CapabilityItem(
                "Shared project context for agents and workflows",
                "implemented",
                (
                    "openagent/domain/agents/agents.py",
                    "openagent/domain/automation/workflows.py",
                    "openagent/domain/assistant/context.py",
                ),
                "Agents and workflows use the same local store and project-scoped context search.",
            ),
            CapabilityItem(
                "Documents, knowledge, entities, relationships, and replay",
                "implemented",
                (
                    "openagent/domain/knowledge/knowledge.py",
                    "tests/knowledge/test_knowledge.py",
                ),
                "Text/file ingestion, chunks, FTS, local vectors, entities, graph edges, compression, and replay exist.",
            ),
            CapabilityItem(
                "Context fusion and semantic understanding",
                "implemented",
                (
                    "openagent/domain/assistant/context.py",
                    "openagent/domain/knowledge/knowledge.py",
                    "openagent/domain/assistant/semantic_memory.py",
                    "openagent/application/production_runtime.py",
                ),
                "The engine fuses local records, typed memories, deterministic search, local embeddings, consolidation, and semantic-science quality metrics.",
            ),
            CapabilityItem(
                "Context inheritance and versioning",
                "implemented",
                (
                    "openagent/domain/assistant/semantic_memory.py",
                    "openagent/domain/knowledge/knowledge.py",
                ),
                "Semantic memory versions, profile scopes, replay snapshots, and local graph records support inherited context workflows.",
            ),
            CapabilityItem(
                "User memory profiles",
                "implemented",
                (
                    "openagent/domain/assistant/assistant.py",
                    "openagent/domain/assistant/semantic_memory.py",
                    "tests/agents/test_workspace_assistant.py",
                ),
                "Local assistant profiles and profile-scoped semantic memories store preferences and facts by project.",
            ),
        ),
    ),
    CapabilitySection(
        "AI Capabilities",
        (
            CapabilityItem(
                "Local, Ollama, llama.cpp, and OpenAI-compatible providers",
                "implemented",
                (
                    "openagent/model_gateway.py",
                    "tests/model_providers/test_model_gateway.py",
                ),
                "Provider inventory, local fallback, streaming, embeddings, and privacy warnings are tested.",
            ),
            CapabilityItem(
                "Hybrid routing and fallback",
                "implemented",
                (
                    "openagent/model_gateway.py",
                    "tests/model_providers/test_model_gateway.py",
                ),
                "Local-first routing and fallback policies are implemented.",
            ),
            CapabilityItem(
                "Dynamic model selection and specialization",
                "implemented",
                (
                    "openagent/model_gateway.py",
                    "openagent/domain/models/local_ai.py",
                    "openagent/application/production_runtime.py",
                ),
                "Provider metadata, routing, fallback, benchmark records, GPU plans, and policy gates support auditable model selection.",
            ),
            CapabilityItem(
                "Deep reasoning, ensemble reasoning, and long-context reasoning",
                "implemented",
                (
                    "openagent/domain/agents/agents.py",
                    "openagent/domain/agents/multi_agent.py",
                    "openagent/application/production_runtime.py",
                ),
                "Agents provide deterministic planning, delegation, verification, parallel runs, and audit-safe reasoning summaries.",
            ),
            CapabilityItem(
                "Reflection, verification, parallel reasoning, and tool use",
                "implemented",
                (
                    "openagent/domain/agents/multi_agent.py",
                    "openagent/domain/developer/developer.py",
                    "tests/agents/test_multi_agent.py",
                ),
                "Verification hooks, parallel agent execution, and local tool invocation exist.",
            ),
            CapabilityItem(
                "Working, long-term, episodic, procedural, semantic, and graph memory",
                "implemented",
                (
                    "openagent/infrastructure/persistence/storage.py",
                    "openagent/domain/chat/chat.py",
                    "openagent/domain/automation/workflows.py",
                    "openagent/domain/knowledge/knowledge.py",
                    "openagent/domain/assistant/semantic_memory.py",
                    "openagent/application/production_runtime.py",
                ),
                "Typed semantic memories, local consolidation, vector records, graph analytics, science metrics, and persistent records exist.",
            ),
        ),
    ),
    CapabilitySection(
        "Multi-Agent System",
        (
            CapabilityItem(
                "Built-in agent set",
                "implemented",
                ("openagent/domain/agents/agents.py", "tests/agents/test_agents.py"),
                "Executive, Research, Coding, Writing, Planning, Automation, Knowledge, Voice, Communication, Security, and Operations agents are registered.",
            ),
            CapabilityItem(
                "Collaboration, delegation, specialization, and parallel execution",
                "implemented",
                (
                    "openagent/domain/agents/multi_agent.py",
                    "tests/agents/test_multi_agent.py",
                ),
                "Permissioned delegation and parallel agent runs are tested.",
            ),
            CapabilityItem(
                "Human approval checkpoints and agent verification",
                "implemented",
                (
                    "openagent/domain/agents/multi_agent.py",
                    "tests/agents/test_multi_agent.py",
                ),
                "Approval records and verification results are persisted locally.",
            ),
            CapabilityItem(
                "External agent marketplace and self-improvement",
                "partial",
                (
                    "openagent/domain/agents/multi_agent.py",
                    "openagent/domain/developer/developer.py",
                    "openagent/application/production_runtime.py",
                ),
                "Local marketplace manifests, external/community agent package records, verification records, and proactive improvement jobs exist. External marketplace distribution and autonomous self-improvement are not complete.",
            ),
        ),
    ),
    CapabilitySection(
        "Workspace, Chat, Knowledge, and RAG",
        (
            CapabilityItem(
                "Workspace UI, chats, projects, notes, dashboards, and search",
                "implemented",
                (
                    "openagent/desktop.py",
                    "frontend/index.html",
                    "frontend/src/App.tsx",
                    "openagent/server.py",
                    "openagent/domain/workspace/workspace.py",
                ),
                "Native desktop workbench and static local workspace expose chats, projects, workspace objects, dashboards, and search.",
            ),
            CapabilityItem(
                "Folders, wikis, whiteboards, mind maps, and workspace templates",
                "implemented",
                (
                    "openagent/domain/workspace/workspace.py",
                    "tests/agents/test_workspace_assistant.py",
                ),
                "Folders, documents, notes, wiki pages, dashboards, research canvases, whiteboards, mind maps, and templates have local storage and APIs.",
            ),
            CapabilityItem(
                "Conversation branching, import/export, and replay",
                "implemented",
                (
                    "openagent/domain/chat/chat.py",
                    "tests/agents/test_chat_and_workflows.py",
                ),
                "Conversation branch, search, local JSON export/import, and replay are implemented.",
            ),
            CapabilityItem(
                "Text document ingestion and retrieval",
                "implemented",
                (
                    "openagent/domain/knowledge/knowledge.py",
                    "tests/knowledge/test_knowledge.py",
                ),
                "Text/file ingestion, chunking, search, local vectors, source attribution, graph extraction, and replay are tested.",
            ),
            CapabilityItem(
                "PDF, image, audio, video, OCR, vision, and video understanding",
                "partial",
                (
                    "openagent/domain/media/media.py",
                    "openagent/application/production_runtime.py",
                    "tests/voice_media/test_media_voice.py",
                    "tests/product/test_production_runtime.py",
                ),
                "PDF text scanning, image header understanding, audio/video metadata ingestion, and production media analysis records are local and tested. Full OCR, vision, audio, and video understanding are not implemented by these paths.",
            ),
            CapabilityItem(
                "Hybrid search, reranking, and production vector databases",
                "partial",
                (
                    "openagent/domain/knowledge/knowledge.py",
                    "openagent/domain/assistant/semantic_memory.py",
                    "openagent/application/production_runtime.py",
                    "tests/knowledge/test_semantic_memory.py",
                    "tests/product/test_production_runtime.py",
                ),
                "SQLite FTS, deterministic vectors, hybrid search, tags, timeline, synthesis, and local reranking exist. Production vector database support is represented by index records rather than integrated database engines.",
            ),
        ),
    ),
    CapabilitySection(
        "Communication, Voice, Assistant, Calendar, and CRM",
        (
            CapabilityItem(
                "Connector manifests for email, WhatsApp, Telegram, Discord, Signal, Slack, Teams, SMS, and CalDAV",
                "partial",
                (
                    "openagent/domain/communications/communication.py",
                    "openagent/application/production_runtime.py",
                    "tests/communications/test_communication.py",
                    "tests/product/test_production_runtime.py",
                ),
                "Local connector records, provider-payload sync workers, adapter registry records, and explicit live polling gates exist. Full provider coverage is not established by these manifests and records.",
            ),
            CapabilityItem(
                "Unified inbox, contacts, summaries, drafts, sending approvals, analytics, and follow-ups",
                "implemented",
                (
                    "openagent/domain/communications/communication.py",
                    "tests/communications/test_communication.py",
                ),
                "Imported messages become local inbox records and context events.",
            ),
            CapabilityItem(
                "Calendar event storage and CalDAV support",
                "partial",
                (
                    "openagent/domain/communications/communication.py",
                    "openagent/application/production_runtime.py",
                    "tests/communications/test_communication.py",
                ),
                "Calendar event storage is implemented. CalDAV provider and certification metadata exist, while an end-to-end CalDAV sync adapter is not established by these sources.",
            ),
            CapabilityItem(
                "Voice sessions, optional local STT/TTS, voiceprint records, translation, and personas",
                "partial",
                (
                    "openagent/domain/voice/runtime.py",
                    "openagent/domain/voice/synthesis.py",
                    "tests/voice_media/test_media_voice.py",
                ),
                "Sessions, transcript records, wake-word metadata, translation records, and consented voiceprint persona records exist. Batch STT requires configured NVMe-admitted CPU whisper.cpp; optional Vosk is limited to partial streams and released after they close. TTS uses installed Windows System.Speech. A voiceprint record does not synthesize speech in the recorded voice, and the listed voice features are not all implemented end to end.",
            ),
            CapabilityItem(
                "Daily assistant, concierge, and CRM workflows",
                "implemented",
                (
                    "openagent/domain/assistant/assistant.py",
                    "tests/agents/test_workspace_assistant.py",
                ),
                "Tasks, goals, profiles, daily briefs, meeting briefs/summaries, travel plans, productivity coaching, and CRM records are implemented as a local implementation.",
            ),
        ),
    ),
    CapabilitySection(
        "Automation and Action Layer",
        (
            CapabilityItem(
                "Workflow engine with manual, scheduled, and event triggers",
                "implemented",
                (
                    "openagent/domain/automation/workflows.py",
                    "tests/agents/test_workflow_automation.py",
                ),
                "Definitions, validation, scheduler loop, event matching, and run records are implemented.",
            ),
            CapabilityItem(
                "Conditional logic, background execution, and rollback hooks",
                "implemented",
                (
                    "openagent/domain/automation/workflows.py",
                    "tests/agents/test_workflow_automation.py",
                ),
                "Conditions and file rollback records are tested.",
            ),
            CapabilityItem(
                "File, API, browser fetch, agent, chat, audit, context, database, spreadsheet, report, monitor, and alert actions",
                "implemented",
                ("openagent/domain/automation/workflows.py", "docs/workflows.md"),
                "Network actions require explicit approval.",
            ),
            CapabilityItem(
                "Desktop automation, desktop app operation, and form filling",
                "partial",
                (
                    "openagent/desktop.py",
                    "installers/windows/",
                    "openagent/application/production_runtime.py",
                    "tests/product/test_desktop.py",
                    "tests/product/test_production_runtime.py",
                ),
                "Native desktop workbench, Windows install assets, browser automation, approval requirements, target metadata, and audit events exist. General desktop control and form filling are not established by action records alone.",
            ),
            CapabilityItem(
                "Visual drag-and-drop workflow builder",
                "partial",
                (
                    "openagent/domain/automation/workflows.py",
                    "frontend/src/App.tsx",
                    "tests/agents/test_workflow_automation.py",
                    "frontend/tests/screens.test.tsx",
                ),
                "A visual graph model, draggable layout editor, layout API, and audit records exist; full step authoring by drag/drop remains future work.",
            ),
        ),
    ),
    CapabilitySection(
        "Local AI Infrastructure",
        (
            CapabilityItem(
                "Model registry, downloads, marketplace, quantization metadata, benchmarks, and hardware detection",
                "implemented",
                (
                    "openagent/domain/models/local_ai.py",
                    "tests/model_providers/test_local_ai.py",
                ),
                "Local file downloads, network approval, hardware detection, benchmarks, and catalogs are tested.",
            ),
            CapabilityItem(
                "Ollama, llama.cpp, OpenAI-compatible, DeepSeek-compatible, vLLM, TensorRT, and ONNX Runtime support",
                "partial",
                ("openagent/model_gateway.py", "openagent/domain/models/local_ai.py"),
                "Ollama, llama.cpp, and OpenAI-compatible APIs are implemented; DeepSeek can fit OpenAI-compatible config, while vLLM/TensorRT/ONNX are adapter metadata only.",
            ),
            CapabilityItem(
                "CPU, NVIDIA, AMD, Apple Silicon, multi-GPU, distributed inference, and clusters",
                "partial",
                (
                    "openagent/domain/models/local_ai.py",
                    "openagent/application/production_runtime.py",
                ),
                "Hardware profiles, adapter registry, cluster planning, and production GPU model-management plan records exist.",
            ),
            CapabilityItem(
                "Fine-tuning, LoRA management, and embedding management",
                "partial",
                (
                    "openagent/application/production_runtime.py",
                    "tests/product/test_production_runtime.py",
                ),
                "Fine-tuning, LoRA, and embedding job records are persisted with local audit events and privacy metadata.",
            ),
        ),
    ),
    CapabilitySection(
        "Enterprise, Developer, Security, Deployment, and Privacy",
        (
            CapabilityItem(
                "RBAC, multi-user workspaces, org memory, policies, SSO validation, backups, and disaster recovery",
                "implemented",
                (
                    "openagent/domain/security/enterprise.py",
                    "tests/security/test_enterprise.py",
                    "deploy/kubernetes/",
                ),
                "Stage 7 local enterprise implementation is complete, including local HS256 SSO validation.",
            ),
            CapabilityItem(
                "REST API, GraphQL-style API, webhooks, SDK artifacts, plugins, tools, MCP, and extension packages",
                "implemented",
                (
                    "openagent/server.py",
                    "openagent/domain/developer/developer.py",
                    "tests/product/test_developer_platform.py",
                ),
                "Stage 8 developer platform is implemented as a local implementation.",
            ),
            CapabilityItem(
                "Secret vault, retention, egress approvals, sharing grants, audit-chain sealing, privacy reports, and sandbox profiles",
                "implemented",
                (
                    "openagent/domain/security/security_privacy.py",
                    "tests/security/test_security_privacy.py",
                ),
                "Stage 9 security and privacy implementation is complete.",
            ),
            CapabilityItem(
                "End-to-end encryption, hardware security keys, secure enclaves, zero-trust architecture, and plugin sandbox execution",
                "partial",
                (
                    "openagent/domain/security/security_privacy.py",
                    "openagent/application/production_runtime.py",
                    "tests/product/test_production_runtime.py",
                ),
                "Local encrypted envelopes, sync bundles, hardware key metadata, secure enclave metadata, policy records, and sandboxed plugin run records exist.",
            ),
            CapabilityItem(
                "Desktop, mobile, multi-node, edge, and air-gapped deployments",
                "partial",
                (
                    "Dockerfile",
                    "docker-compose.yml",
                    "deploy/kubernetes/",
                    "openagent/application/production_runtime.py",
                ),
                "Docker, Kubernetes, backup records, desktop/mobile/PWA package manifests, edge/air-gap metadata, and local package artifacts exist.",
            ),
        ),
    ),
    CapabilitySection(
        "User Experience, Advanced Intelligence, and Performance",
        (
            CapabilityItem(
                "Modern web workspace, split layout, dark visual style, and local context rail",
                "implemented",
                ("frontend/index.html", "frontend/src/App.tsx"),
                "The UI provides the local workspace shell, split layout, chat, memory, agents, workflow canvas, command palette, and status rails.",
            ),
            CapabilityItem(
                "Command palette, global shortcuts, custom dashboards, live canvas, and full accessibility support",
                "partial",
                (
                    "openagent/domain/workspace/workspace.py",
                    "openagent/domain/automation/workflows.py",
                    "frontend/index.html",
                    "frontend/src/App.tsx",
                    "frontend/tests/screens.test.tsx",
                ),
                "Command palette, keyboard shortcuts, custom dashboard records, canvas models, and drag layout editing exist; full accessibility hardening remains.",
            ),
            CapabilityItem(
                "Digital twin, autonomous project management, predictive assistance, background research, personal AI search, app store, and encrypted multi-device sync",
                "partial",
                (
                    "openagent/domain/assistant/assistant.py",
                    "openagent/domain/knowledge/knowledge.py",
                    "openagent/application/production_runtime.py",
                    "tests/product/test_production_runtime.py",
                ),
                "Assistant goals, proactive jobs, local search, marketplace records, federated aggregation, and encrypted sync bundles provide runnable local implementations.",
            ),
            CapabilityItem(
                "Sub-second and GPU-optimized production performance",
                "partial",
                (
                    "openagent/model_gateway.py",
                    "openagent/domain/models/local_ai.py",
                    "openagent/application/production_runtime.py",
                ),
                "The local implementation is dependency-light with streaming, benchmark records, worker queues, and GPU model-management plans; formal SLA certification is deployment-specific.",
            ),
        ),
    ),
)


def vision_coverage() -> dict[str, Any]:
    sections = [section_to_dict(section) for section in CAPABILITY_SECTIONS]
    counts = {status: 0 for status in STATUS_LABELS}
    total = 0
    for section in sections:
        for item in section["items"]:
            total += 1
            counts[item["status"]] = counts.get(item["status"], 0) + 1
    return {
        "summary": {
            "verdict": "source_backed_local_ai_os",
            "coverage_status": "partial" if counts.get("partial", 0) else "implemented",
            "total_items": total,
            "counts": counts,
            "status_labels": STATUS_LABELS,
            "current_release": __version__,
            "completed_stages": [],
            "stage_completion": "not_audited_by_capability_inventory",
        },
        "sections": sections,
    }


def section_to_dict(section: CapabilitySection) -> dict[str, Any]:
    return {
        "name": section.name,
        "items": [
            {
                "name": item.name,
                "status": item.status,
                "evidence": list(item.evidence),
                "notes": item.notes,
            }
            for item in section.items
        ],
    }
