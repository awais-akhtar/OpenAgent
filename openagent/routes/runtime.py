"""Local HTTP API and static workspace server."""

from __future__ import annotations

import base64
import binascii
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from math import isfinite
import mimetypes
import os
from pathlib import Path
import socket
import threading
import time
from urllib.parse import parse_qs, quote, unquote, urlparse
from uuid import uuid4

from .. import __version__
from ..domain.knowledge.advanced_rag import AdvancedRAGEngine
from ..adaptive_engine.runtime import AdaptiveExecutionEngine
from ..adaptive_engine.execution_service import ExecutionCancelled
from ..domain.agents.agent_bridge import AgentBridge
from ..domain.agents.agents import AgentRegistry
from ..domain.assistant.assistant import AssistantManager
from ..domain.security.auth import (
    AuthError,
    AuthManager,
    acceptable_scopes_for_path,
    personal_remote_public_route,
    requires_installation_owner,
    required_scope_for_path,
)
from ..infrastructure.persistence.backup_restore import BackupRestoreManager
from ..infrastructure.util.limits import (
    SERVER_LISTEN_BACKLOG,
    SERVER_MAX_CONNECTIONS,
    SERVER_REFUSED_LINGER_SECONDS,
    SERVER_REFUSED_PARKED_MAX,
    UNREAD_BODY_DISCARD_BYTES,
    UNREAD_BODY_DISCARD_TIMEOUT_SECONDS,
)
from ..infrastructure.util.network import is_loopback_host, client_address
from ..domain.calendar.calendar_sync import CalendarSyncManager
from ..domain.calendar.calendar_system import CalendarSystem
from ..infrastructure.observability.capabilities import vision_coverage
from ..domain.chat.chat import ChatService
from ..domain.chat.chat_artifacts import ChatArtifactService
from ..codebase import CodebaseService
from ..domain.communications.communication import CommunicationHub
from ..domain.models.compute_router import ComputeRouter
from ..domain.chat.conversation_organization import ConversationOrganization
from ..config import (
    StartupConfigurationError,
    auth_enforcement_enabled,
    startup_settings,
    web_root as default_web_root,
)
from ..domain.communications.contacts import ContactsManager
from ..domain.assistant.context import ContextEngine
from ..domain.developer.developer import DeveloperPlatform
from ..domain.documents.document_processing import DocumentProcessing
from ..domain.assistant.digital_twin import DigitalTwin
from ..domain.documents.documents import DocumentManager
from .document_routes import (
    DocumentRouteDependencies,
    handle_get as handle_document_get,
    handle_post as handle_document_post,
    handle_put as handle_document_put,
    handle_patch as handle_document_patch,
    handle_delete as handle_document_delete,
)
from ._multipart import parse_multipart_boundary, parse_multipart_parts
from ..domain.security.enterprise import EnterpriseManager
from ..domain.security.enterprise_identity import EnterpriseIdentity
from ..domain.assistant.fact_provenance import FactProvenanceService
from ..domain.training.fine_tuning import FineTuningManager
from ..domain.security.legacy_attribution import LegacyAttributionPolicy
from ..application.hard_audit import run_hard_audit
from ..domain.security.http_security import (
    RateLimit,
    SlidingWindowRateLimiter,
    request_rate_class,
)
from ..domain.media.image_studio import ImageStudio
from ..domain.developer.integration_hub import IntegrationHub
from ..domain.knowledge.knowledge import KnowledgeEngine
from ..domain.models.local_ai import LocalAIInfrastructure, ModelDownloadError
from ..domain.media.media import MediaManager
from ..domain.developer.mcp_runtime import MCPRuntime
from ..application.mission_control import MissionControl
from ..domain.models.model_cookbook import ModelCookbook
from ..model_gateway import (
    ModelGateway,
    ProviderConfigurationError,
    runtime_settings_snapshot,
)
from ..infrastructure.persistence.models import AuditEvent, utc_now
from ..domain.agents.multi_agent import MultiAgentRuntime
from ..domain.assistant.personal_os import PersonalOS
from ..application.production_runtime import ProductionRuntime
from ..domain.research.research import ResearchEngine
from ..domain.research.research_lifecycle import ResearchLifecycle
from ..science.agent import ScientificAgent
from ..science.service import ScientificService
from ..application.safe_terminal import SafeTerminal
from ..domain.automation.scheduler import Scheduler
from ..domain.developer.skill_ecosystem import SkillEcosystem
from ..tools.runtime import ToolRuntime, register_safe_terminal
from . import (
    BinaryRouteResult,
    JsonRouteResult,
    ServerSentEvent,
    StreamRouteResult,
    as_int as parse_int,
    optional_query_value as first,
    parse_bool,
)
from ..infrastructure.util.text import scrub_payload_paths as _scrub_paths
from .request_parsing import (
    MAX_PROJECT_NAME,
    RequestBody,
    client_error,
    finite_float,
    public_error_text,
)
from .agent_bridge_routes import (
    AgentBridgeRouteDependencies,
    handle_get as handle_agent_bridge_get,
    handle_post as handle_agent_bridge_post,
)
from .agents_routes import (
    AgentRouteDependencies,
    handle_get as handle_agents_get,
    handle_post as handle_agents_post,
)
from .assistant_routes import (
    AssistantRouteDependencies,
    handle_delete as handle_assistant_delete,
    handle_get as handle_assistant_get,
    handle_patch as handle_assistant_patch,
    handle_post as handle_assistant_post,
)
from .advanced_rag_routes import (
    AdvancedRAGRouteDependencies,
    handle_get as handle_advanced_rag_get,
    handle_post as handle_advanced_rag_post,
)
from .adaptive_engine_routes import (
    AdaptiveEngineRouteDependencies,
    handle_get as handle_adaptive_engine_get,
    handle_post as handle_adaptive_engine_post,
)
from .auth_routes import (
    AuthRouteDependencies,
    handle_delete as handle_auth_delete,
    handle_get as handle_auth_get,
    handle_post as handle_auth_post,
)
from .backup_routes import (
    BackupRouteDependencies,
    handle_get as handle_backup_get,
    handle_post as handle_backup_post,
)
from .integrations_routes import (
    IntegrationsRouteDependencies,
    handle_get as handle_integrations_get,
    handle_post as handle_integrations_post,
)
from ..infrastructure.persistence.owner_space import current_account, set_acting_account
from ..tools.browser import register_own_port, release_own_port
from ._account_space import (
    SPACE_SEPARATOR,
    account_space,
    names_account_space,
    public_payload,
)
from .calendar_routes import (
    CalendarRouteDependencies,
    handle_delete as handle_calendar_delete,
    handle_get as handle_calendar_get,
    handle_patch as handle_calendar_patch,
    handle_post as handle_calendar_post,
)
from .production_routes import (
    ProductionRouteDependencies,
    handle_get as handle_production_get,
    handle_post as handle_production_post,
)
from .enterprise_routes import (
    EnterpriseRouteDependencies,
    handle_get as handle_enterprise_get,
    handle_post as handle_enterprise_post,
    workspace_refusal,
)
from .chat_routes import (
    ChatRouteDependencies,
    handle_get as handle_chat_get,
    handle_post as handle_chat_post,
)
from .codebase_routes import (
    CodebaseRouteDependencies,
    handle_get as handle_codebase_get,
    handle_post as handle_codebase_post,
)
from .communication_routes import (
    CommunicationRouteDependencies,
    handle_delete as handle_communication_delete,
    handle_get as handle_communication_get,
    handle_post as handle_communication_post,
)
from .conversation_routes import (
    ConversationRouteDependencies,
    handle_delete as handle_conversation_delete,
    handle_get as handle_conversation_get,
    handle_patch as handle_conversation_patch,
    handle_post as handle_conversation_post,
)
from .contacts_routes import (
    ContactsRouteDependencies,
    handle_delete as handle_contacts_delete,
    handle_get as handle_contacts_get,
    handle_patch as handle_contacts_patch,
    handle_post as handle_contacts_post,
)
from .compute_routes import (
    ComputeRouteDependencies,
    handle_get as handle_compute_get,
    handle_post as handle_compute_post,
)
from .core_routes import (
    CoreRouteDependencies,
    handle_get as handle_core_get,
    handle_post as handle_core_post,
)
from .document_processing_routes import (
    DocumentProcessingGetDependencies,
    DocumentProcessingRouteDependencies,
    handle_get as handle_document_processing_get,
    handle_post as handle_document_processing_post,
)
from .developer_routes import (
    DeveloperRouteDependencies,
    handle_get as handle_developer_get,
    handle_post as handle_developer_post,
    handle_put as handle_developer_put,
    handle_delete as handle_developer_delete,
)
from .draft_routes import (
    DraftRouteDependencies,
    handle_delete as handle_draft_delete,
    handle_get as handle_draft_get,
    handle_post as handle_draft_post,
    handle_put as handle_draft_put,
)
from .fact_provenance_routes import (
    FactProvenanceRouteDependencies,
    handle_get as handle_fact_provenance_get,
    handle_post as handle_fact_provenance_post,
)
from .legacy_attribution_routes import (
    LegacyAttributionRouteDependencies,
    handle_get as handle_legacy_attribution_get,
    handle_post as handle_legacy_attribution_post,
)
from .finetune_routes import (
    FineTuneRouteDependencies,
    handle_get as handle_finetune_get,
    handle_post as handle_finetune_post,
)
from .local_ai_routes import LocalAiRouteDependencies, handle_get as handle_local_ai_get
from .handlers import handler_specs
from .health_routes import HealthRouteDependencies, handle_get as handle_health_get
from .image_studio_routes import (
    ImageStudioRouteDependencies,
    handle_get as handle_image_studio_get,
    handle_post as handle_image_studio_post,
)
from .identity_routes import (
    IdentityRouteDependencies,
    handle_delete as handle_identity_delete,
    handle_get as handle_identity_get,
    handle_post as handle_identity_post,
)
from .inference_routes import (
    InferenceRouteDependencies,
    handle_get as handle_inference_get,
    handle_post as handle_inference_post,
)
from .knowledge_routes import (
    KnowledgeRouteDependencies,
    handle_delete as handle_knowledge_delete,
    handle_get as handle_knowledge_get,
    handle_post as handle_knowledge_post,
    handle_put as handle_knowledge_put,
)
from .mcp_runtime_routes import (
    MCPRuntimeRouteDependencies,
    handle_get as handle_mcp_runtime_get,
    handle_patch as handle_mcp_runtime_patch,
    handle_post as handle_mcp_runtime_post,
)
from .media_routes import (
    MediaContentRouteResult,
    MediaRouteDependencies,
    ResponseAlreadySent,
    handle_delete as handle_media_delete,
    handle_get as handle_media_get,
    handle_post as handle_media_post,
    handle_put as handle_media_put,
)
from .model_cookbook_routes import (
    ModelCookbookRouteDependencies,
    handle_get as handle_model_cookbook_get,
    handle_post as handle_model_cookbook_post,
)
from .model_serve_routes import (
    ModelServeRouteDependencies,
    handle_get as handle_model_serve_get,
    handle_post as handle_model_serve_post,
)
from .voice_conversation_routes import (
    VoiceConversationRouteDependencies,
    handle_get as handle_voice_conversation_get,
    handle_post as handle_voice_conversation_post,
)
from .advanced_routes import (
    AdvancedRouteDependencies,
    handle_get as handle_advanced_get,
    handle_post as handle_advanced_post,
)
from .personal_os_routes import (
    PersonalOSRouteDependencies,
    handle_get as handle_personal_os_get,
    handle_post as handle_personal_os_post,
    handle_put as handle_personal_os_put,
    handle_delete as handle_personal_os_delete,
)
from .scheduler_routes import (
    SchedulerRouteDependencies,
    handle_get as handle_scheduler_get,
    handle_patch as handle_scheduler_patch,
    handle_post as handle_scheduler_post,
)
from .science_routes import (
    ScienceRouteDependencies,
    handle_get as handle_science_get,
    handle_post as handle_science_post,
)
from .research_routes import (
    ResearchRouteDependencies,
    handle_get as handle_research_get,
)
from .scraper_routes import (
    ScraperRouteDependencies,
    handle_get as handle_scraper_get,
    handle_post as handle_scraper_post,
)
from .security_routes import (
    SecurityRouteDependencies,
    handle_get as handle_security_get,
    handle_post as handle_security_post,
)
from .semantic_routes import (
    SemanticRouteDependencies,
    handle_delete as handle_semantic_delete,
    handle_get as handle_semantic_get,
    handle_post as handle_semantic_post,
)
from .skill_routes import (
    SkillRouteDependencies,
    handle_get as handle_skill_get,
    handle_post as handle_skill_post,
)
from .terminal_routes import (
    TerminalRouteDependencies,
    handle_delete as handle_terminal_delete,
    handle_get as handle_terminal_get,
    handle_post as handle_terminal_post,
)
from .tool_runtime_routes import (
    ToolRuntimeRouteDependencies,
    handle_get as handle_tool_runtime_get,
    handle_post as handle_tool_runtime_post,
)
from .twin_routes import (
    TwinRouteDependencies,
    handle_get as handle_twin_get,
    handle_post as handle_twin_post,
)
from .voice_routes import (
    MAX_AUDIO_BYTES,
    VoiceRouteDependencies,
    handle_get as handle_voice_get,
    handle_post as handle_voice_post,
)
from .ultra_model_routes import (
    UltraModelRouteDependencies,
    handle_get as handle_ultra_model_get,
    handle_post as handle_ultra_model_post,
)
from .vault_routes import (
    VaultRouteDependencies,
    handle_get as handle_vault_get,
    handle_post as handle_vault_post,
    handle_patch as handle_vault_patch,
)
from .vector_routes import (
    VectorRouteDependencies,
    handle_get as handle_vector_get,
    handle_post as handle_vector_post,
)
from .worker_routes import (
    WorkerRouteDependencies,
    handle_get as handle_worker_get,
    handle_post as handle_worker_post,
)
from .workspace_routes import (
    WorkspaceRouteDependencies,
    handle_delete as handle_workspace_delete,
    handle_get as handle_workspace_get,
    handle_post as handle_workspace_post,
)
from .workflows_routes import (
    WorkflowRouteDependencies,
    handle_delete as handle_workflows_delete,
    handle_get as handle_workflows_get,
    handle_post as handle_workflows_post,
    handle_put as handle_workflows_put,
)
from ..domain.research.scraper import WebScraper
from ..domain.security.security_privacy import (
    SecurityPrivacyError,
    SecurityPrivacyManager,
)
from ..domain.assistant.semantic_memory import SemanticMemoryManager
from ..infrastructure.persistence.storage import OpenAgentStore
from ..infrastructure.observability.system_metrics import system_metrics
from ..domain.models.ultra_model_engine import UltraModelEngine
from ..domain.automation.autonomous_scheduler import AutonomousSchedulerManager
from ..domain.security.vault import EncryptedVault
from ..domain.voice.runtime import VoiceRuntime
from ..domain.voice.websocket import VoiceWebSocketStreamManager
from ..domain.knowledge.vector_store import VectorStore
from ..application.worker import WorkerRuntime
from ..domain.workspace.workspace import WorkspaceManager
from ..domain.automation.workflows import BackgroundWorkflowWorker, WorkflowEngine
from .pwa_icons import _generated_icon_png
from .request_lifecycle import RequestRejected, _RequestDisconnectWatcher
from .shutdown_resources import BoundedClosers


mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("text/html; charset=utf-8", ".html")
HTTP_LOG = logging.getLogger("openagent.http")
# Responses built from ModelGateway.specs()/discover_models(), which carry model file paths
# (/api/local-ai/* does too and is matched by prefix).
MODEL_LOCATION_ROUTES = frozenset(
    {
        "/api/models",
        "/api/models/discover",
        "/api/compute/status",
        "/api/compute/plan",
        "/api/adaptive-engine/role-options",
        "/api/adaptive-engine/roles",
        "/api/modules/health",
    }
)


# Seconds a client may take to deliver a request body before the read is abandoned (408).
BODY_READ_TIMEOUT_SECONDS = 30.0
# Seconds a new connection may stay silent before its request line and headers
# arrive. Without it every idle socket holds its own thread indefinitely.
HEADER_READ_TIMEOUT_SECONDS = 30.0

_BUSY_BODY = b'{"error": "The server is busy. Try again shortly."}'
SERVER_BUSY_RESPONSE = (
    b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 1\r\n"
    b"Connection: close\r\nContent-Length: "
    + str(len(_BUSY_BODY)).encode()
    + b"\r\n\r\n"
    + _BUSY_BODY
)


def build_http_server(
    host: str,
    port: int,
    store: OpenAgentStore,
    web_root: Path | None = None,
    *,
    warm_openvino: bool = False,
) -> ThreadingHTTPServer:
    settings = startup_settings(host, port)
    auth = AuthManager(store)
    if settings.deployment_mode == "personal_remote":
        try:
            auth.validate_personal_remote_accounts()
        except AuthError as exc:
            raise StartupConfigurationError(str(exc)) from exc
    context = ContextEngine(store)
    adaptive_engine = AdaptiveExecutionEngine(store)
    gateway = ModelGateway(direct_hardware=adaptive_engine.direct)
    adaptive_engine.bind_gateway(gateway)
    agents = AgentRegistry(store, gateway)
    chat_artifacts = ChatArtifactService(store)
    openvino_warm_event = threading.Event()
    openvino_warm_thread: threading.Thread | None = None
    if warm_openvino:

        def warm_managed_openvino() -> None:
            audit_event: AuditEvent
            try:
                result = gateway.warmup(provider_id="openvino-direct")
                audit_event = AuditEvent(
                    actor="model-gateway",
                    action="openvino.warmup",
                    resource="model:openvino-direct",
                    project="default",
                    metadata=result,
                )
            except Exception as exc:
                audit_event = AuditEvent(
                    actor="model-gateway",
                    action="openvino.warmup",
                    resource="model:openvino-direct",
                    project="default",
                    status="failed",
                    metadata={"error": str(exc)},
                )
            finally:
                try:
                    store.add_audit_event(audit_event)
                except Exception:
                    # A short-lived test or desktop shutdown may remove the data
                    # directory before an optional background warmup finishes.
                    pass
                openvino_warm_event.set()

        openvino_warm_thread = threading.Thread(
            target=warm_managed_openvino, name="openagent-openvino-warmup", daemon=True
        )
        openvino_warm_thread.start()
    else:
        openvino_warm_event.set()
    vector_store = VectorStore(store)
    try:
        vector_store.accelerator.warm_faiss()
    except Exception:
        # Vector search remains available through the durable SQLite vectors;
        # an optional accelerator must not prevent the local app from starting.
        pass
    chat = ChatService(store, gateway)
    codebase = CodebaseService(store, gateway)
    # A preview the previous application instance left running is stopped now.
    codebase.previews.reconcile_startup()
    workspace = WorkspaceManager(store)
    assistant = AssistantManager(store)
    workflows = WorkflowEngine(store, gateway)
    workflow_worker = BackgroundWorkflowWorker(
        workflows, poll_seconds=5.0, allow_network=False
    )
    knowledge = KnowledgeEngine(store, vector_store=vector_store)
    advanced_rag = AdvancedRAGEngine(
        store,
        knowledge=knowledge,
        vector_store=vector_store,
        gateway=gateway,
    )
    semantic_memory = SemanticMemoryManager(store)
    media = MediaManager(store)
    voice = VoiceRuntime(store)
    voice_websocket = VoiceWebSocketStreamManager(voice)
    production = ProductionRuntime(store, gateway)
    multi_agent = MultiAgentRuntime(store, gateway)
    communication = CommunicationHub(store)
    contacts_manager = ContactsManager(store)
    local_ai = LocalAIInfrastructure(store, gateway)
    ultra_model = UltraModelEngine(store)
    enterprise = EnterpriseManager(store)
    enterprise_identity = EnterpriseIdentity(store, auth)
    documents = DocumentManager(store)

    def search_context_resolver(
        query: str, *, project: str = "default", limit: int = 10
    ) -> list[dict[str, object]]:
        return context.search(query, project=project, limit=limit)

    def public_health() -> object:
        """The database health as any response may show it: file name, no folder."""
        return _scrub_paths(store.health())

    developer = DeveloperPlatform(
        store,
        resolvers={
            "health": lambda args: public_health(),
            "context": lambda args: context.snapshot(
                project=str(args.get("project", "")).strip() or None
            ),
            "agents": lambda args: {"agents": agents.specs()},
            "models": lambda args: {"providers": gateway.specs()},
            "workflows": lambda args: {
                "workflows": store.list_workflows(
                    project=str(args.get("project", "")).strip() or None,
                    limit=parse_int(str(args.get("limit", "100")), default=100),
                )
            },
            "workspace": lambda args: workspace.dashboard(
                project=str(args.get("project", "default")).strip() or "default"
            ),
            "assistant": lambda args: assistant.daily_brief(
                project=str(args.get("project", "default")).strip() or "default"
            ),
            "semantic": lambda args: semantic_memory.status(
                project=str(args.get("project", "default")).strip() or "default"
            ),
            "media": lambda args: media.status(
                project=str(args.get("project", "default")).strip() or "default"
            ),
            "voice": lambda args: voice.status(
                project=str(args.get("project", "default")).strip() or "default",
                owner=current_account(),
            ),
            "production": lambda args: production.status(
                project=str(args.get("project", "default")).strip() or "default"
            ),
            "search_context": search_context_resolver,
        },
    )
    security_privacy = SecurityPrivacyManager(store)
    research_engine = ResearchEngine(store, gateway)
    research_lifecycle = ResearchLifecycle(store)
    calendar_system = CalendarSystem(store)
    calendar_sync = CalendarSyncManager(store, calendar_system)
    digital_twin = DigitalTwin(store)
    vault = EncryptedVault(store)
    fact_provenance = FactProvenanceService(store)
    legacy_attribution = LegacyAttributionPolicy(store)
    backup_restore = BackupRestoreManager(store)
    scraper = WebScraper(store)
    scraper.recover_interrupted_schedules()
    scientific_agent = ScientificAgent(context, gateway=gateway)
    scientific_service = ScientificService(store)
    fine_tuning = FineTuningManager(store)
    mission_control = MissionControl(store, gateway)
    personal_os = PersonalOS(store)
    worker_runtime = WorkerRuntime(
        store, worker_id="openagent-http-worker", gateway=gateway
    )
    model_cookbook = ModelCookbook(store, gateway, local_ai=local_ai)
    # A model server left over from an instance that could not stop it is stopped now.
    try:
        model_cookbook.stop_owned_sessions()
    except Exception:
        HTTP_LOG.exception("leftover model server cleanup failed")
    # G20, G22: Model serve and ultra model services
    from ..domain.models.model_serve_manager import ModelServeManager
    from ..domain.models.ultra_model_service import UltraModelService

    serve_manager = ModelServeManager(models_dir=store.data_dir / "models")
    ultra_model_service = UltraModelService(
        models_dir=str(store.data_dir / "models"), serve_manager=serve_manager
    )
    # G05-G06: Voice conversation services
    from ..domain.voice.conversation import VoiceConversationManager
    from ..domain.documents.document_processor_service import DocumentProcessorService
    from ..domain.knowledge.knowledge_graph_service import KnowledgeGraphService
    from ..domain.knowledge.rag_service import RAGService
    from ..domain.assistant.advanced_reasoning import AdvancedReasoningService
    from ..domain.assistant.semantic_memory_service import SemanticMemoryService
    from ..domain.knowledge.vector_embeddings_service import VectorEmbeddingsService

    voice_conversation_manager = VoiceConversationManager(state_dir=store.data_dir)
    doc_processor_service = DocumentProcessorService(store)
    knowledge_graph_service = KnowledgeGraphService(store)
    embeddings_service = VectorEmbeddingsService()
    reasoning_service = AdvancedReasoningService(store)
    memory_service = SemanticMemoryService(state_dir=store.data_dir)
    rag_service = RAGService(
        embeddings_service, doc_processor_service, knowledge_graph_service, store=store
    )
    document_processing = DocumentProcessing(store, knowledge=knowledge)
    image_studio = ImageStudio(store)
    scheduler = Scheduler(store)
    autonomous_scheduler = AutonomousSchedulerManager()
    # Note: integrations is created later, so we'll start the worker after integrations
    # is instantiated (see below)
    skills = SkillEcosystem(store)
    conversation_organization = ConversationOrganization(store)
    safe_terminal = SafeTerminal(store, workspace_root=Path.cwd())
    # A shell opened before a preview would run what the preview changes.
    codebase.sandboxes.on_untrusted.append(safe_terminal.shell_sessions.close_under)
    tool_runtime = ToolRuntime(
        store, consume_approval=multi_agent.consume_bound_approval
    )
    register_safe_terminal(tool_runtime, safe_terminal)
    compute_router = ComputeRouter(gateway, adaptive_engine)
    mcp_runtime = MCPRuntime(store, consume_approval=multi_agent.consume_bound_approval)
    agent_bridge = AgentBridge(store)
    root = (web_root or default_web_root()).resolve()
    module_health_cache: dict[tuple[str, str], tuple[float, dict[str, object]]] = {}
    module_health_cache_lock = threading.Lock()
    module_health_probe_lock = threading.Lock()
    request_limiter = SlidingWindowRateLimiter()
    # OpenAI-compatible gateway (/v1/*): per-client sliding window, generous so
    # normal local use never trips it (OPENAGENT_GATEWAY_RATE_PER_MINUTE).
    gateway_limiter = SlidingWindowRateLimiter(
        {
            "gateway": RateLimit(
                max(
                    1,
                    parse_int(
                        os.environ.get("OPENAGENT_GATEWAY_RATE_PER_MINUTE"), 1200
                    ),
                ),
                60.0,
            )
        }
    )

    def ui_build_info() -> dict[str, object]:
        assets: dict[str, object] = {}
        for name in ("index.html", "app.js", "styles.css", "sw.js", "manifest.json"):
            path = root / name
            if path.is_file():
                stat = path.stat()
                assets[name] = {
                    "path": str(path),
                    "size_bytes": stat.st_size,
                    "mtime": stat.st_mtime,
                }
            else:
                assets[name] = {"path": path.name, "missing": True}
        return {
            "project": "OpenAgent",
            "version": __version__,
            "web_root": root.name,
            "assets": assets,
            "cache_policy": "Static shell assets are served with no-store headers in local workbench mode.",
            "privacy_boundary": "UI build status reads local web asset metadata only.",
        }

    def _module_health_scan(project: str = "default") -> tuple[dict[str, object], bool]:
        account = current_account()
        cache_key = (project, account)
        now = time.monotonic()
        with module_health_cache_lock:
            cached = module_health_cache.get(cache_key)
            if cached and now - cached[0] < 5.0:
                return cached[1], False
        modules: list[dict[str, object]] = []

        def check_module(
            module_id: str,
            label: str,
            fn: object,
            *,
            degraded: bool = False,
            reason: str = "",
        ) -> dict[str, object]:
            started = time.perf_counter()
            try:
                evidence = fn()  # type: ignore[operator]
                status = "degraded" if degraded else "ready"
                return {
                    "id": module_id,
                    "label": label,
                    "status": status,
                    "probe_status": "responding",
                    "capability_status": (
                        "available"
                        if evidence.get("local_model_ready")
                        else "setup_needed"
                    )
                    if module_id == "chat" and isinstance(evidence, dict)
                    else "not_evaluated",
                    "reason": reason,
                    "evidence": evidence,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                }
            except Exception as exc:
                return {
                    "id": module_id,
                    "label": label,
                    "status": "error",
                    "probe_status": "error",
                    "capability_status": "not_evaluated",
                    "reason": public_error_text(exc, "The module probe failed."),
                    "evidence": {},
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                }

        futures: list[tuple[str, str, object]] = []
        executor = ThreadPoolExecutor(
            max_workers=16, thread_name_prefix="openagent-health"
        )

        def add_module(
            module_id: str,
            label: str,
            fn: object,
            *,
            degraded: bool = False,
            reason: str = "",
        ) -> None:
            future = executor.submit(
                check_module,
                module_id,
                label,
                fn,
                degraded=degraded,
                reason=reason,
            )
            futures.append((module_id, label, future))

        def chat_health() -> dict[str, object]:
            provider_specs = gateway.specs()
            return {
                "providers": provider_specs,
                "tool_status": local_ai.model_tool_status(),
                "recent_jobs": local_ai.model_jobs(project=project, limit=3),
                "local_model_ready": any(
                    bool(provider.get("available"))
                    for provider in provider_specs
                    if provider.get("id") in {"openvino-direct", "ollama", "llamacpp"}
                ),
            }

        add_module(
            "chat",
            "Chat and model gateway",
            chat_health,
        )
        add_module(
            "dashboard",
            "Dashboard telemetry",
            lambda: {
                "health": public_health(),
                "metrics": system_metrics(store.data_dir),
            },
        )
        add_module(
            "voice",
            "Voice runtime",
            lambda: voice.status(project=project, owner=account),
        )
        add_module(
            "research",
            "Research engine",
            lambda: research_engine.status(project=project),
        )
        add_module(
            "science",
            "Scientific AI",
            lambda: {
                "status": "ready",
                "privacy_boundary": "Local scientific computation only.",
            },
        )
        add_module(
            "codebase",
            "Autonomous software engineering",
            lambda: {
                "projects": len(codebase.list_projects(project=project)),
                "runs": len(codebase.list_runs(project=project, limit=20)),
                "sandbox_root": Path(str(codebase.sandboxes.root)).name,
            },
        )
        add_module(
            "agents",
            "Multi-agent system",
            lambda: {
                "agents": agents.specs(),
                "marketplace": multi_agent.marketplace(),
            },
        )
        add_module(
            "knowledge", "Knowledge and RAG", lambda: knowledge.status(project=project)
        )
        add_module(
            "memory", "Semantic memory", lambda: semantic_memory.status(project=project)
        )
        add_module(
            "workspace", "Workspace", lambda: workspace.dashboard(project=project)
        )
        add_module(
            "automation",
            "Workflow automation",
            lambda: {"workflows": store.list_workflows(project=project, limit=5)},
        )
        add_module(
            "assistant",
            "Personal assistant",
            lambda: assistant.daily_brief(project=project),
        )
        add_module(
            "communications",
            "Communication hub",
            lambda: {
                "connector_count": len(communication.connectors()),
                "inbox_count": len(communication.inbox(project=project, limit=5)),
            },
        )
        add_module("models", "Local AI infrastructure", lambda: local_ai.status())
        add_module(
            "ultra_models",
            "Ultra-scale CPU model engine",
            lambda: ultra_model.status(project=project),
        )
        add_module(
            "adaptive_engine",
            "Adaptive CPU, GPU, and NPU compiler",
            lambda: adaptive_engine.readiness(project=project),
        )
        add_module(
            "security", "Security and privacy", lambda: security_privacy.status()
        )
        add_module(
            "enterprise_identity",
            "Passkeys and device trust",
            lambda: enterprise_identity.status(),
        )
        add_module("developer", "Developer platform", lambda: developer.status())
        add_module(
            "calendar", "Calendar", lambda: calendar_system.status(project=project)
        )
        add_module("twin", "Digital twin", lambda: digital_twin.status(project=project))
        add_module("vault", "Encrypted vault", lambda: vault.status(project=project))
        add_module("scraper", "Web scraper", lambda: scraper.status(project=project))
        add_module(
            "finetune", "Fine-tuning", lambda: fine_tuning.status(project=project)
        )
        add_module(
            "production",
            "Production runtime",
            lambda: production.status(project=project),
        )
        add_module(
            "image_studio",
            "Image Studio",
            lambda: image_studio.library(project=project, limit=3),
        )
        add_module(
            "scheduler",
            "Scheduler and notifications",
            lambda: {
                "tasks": scheduler.list_tasks(project=project, limit=3),
                "notifications": scheduler.notifications(project=project, limit=3),
            },
        )
        add_module(
            "conversation_organization",
            "Conversation organization",
            lambda: {
                "status": "ready",
                "privacy_boundary": "Conversation storage capability only; health probes never enumerate conversation data.",
            },
        )
        add_module(
            "mcp_runtime",
            "MCP runtime",
            lambda: {
                "servers": mcp_runtime.list_servers(project=project, limit=3),
                "tools": mcp_runtime.tools(project=project),
            },
        )
        add_module(
            "tool_runtime", "Unified tool runtime", lambda: tool_runtime.describe()
        )
        add_module(
            "compute_router",
            "Compute capability router",
            lambda: compute_router.readiness(project=project),
        )
        add_module("agent_bridge", "Agent bridge", lambda: agent_bridge.capabilities())
        done, _ = wait([future for _, _, future in futures], timeout=3.0)
        still_running = []
        for module_id, label, future in futures:
            if future in done:
                modules.append(future.result())
            else:
                if not future.cancel():
                    still_running.append(future)
                modules.append(
                    {
                        "id": module_id,
                        "label": label,
                        "status": "degraded",
                        "probe_status": "timeout",
                        "capability_status": "not_evaluated",
                        "reason": "Health probe exceeded the 3 second status deadline.",
                        "evidence": {},
                        "duration_ms": 3000.0,
                    }
                )
        executor.shutdown(wait=False, cancel_futures=True)
        counts = {
            "ready": sum(1 for item in modules if item["status"] == "ready"),
            "degraded": sum(1 for item in modules if item["status"] == "degraded"),
            "error": sum(1 for item in modules if item["status"] == "error"),
            "responding": sum(
                1 for item in modules if item["probe_status"] == "responding"
            ),
            "timeout": sum(1 for item in modules if item["probe_status"] == "timeout"),
        }
        payload = {
            "project": project,
            "status": "ok" if counts["error"] == 0 else "needs_attention",
            "counts": counts,
            "modules": modules,
            "privacy_boundary": "Module health calls local status/read-only APIs only. It does not download models, sync connectors, or call external providers.",
        }
        with module_health_cache_lock:
            module_health_cache[cache_key] = (time.monotonic(), payload)
        if not still_running:
            return payload, False

        # A timed-out worker cannot be killed. Keep the single-flight gate held
        # until every such task exits, so successive 3-second requests cannot
        # accumulate another abandoned 16-thread pool each time.
        remaining = len(still_running)
        completion_lock = threading.Lock()

        def release_after_probe(_future: object) -> None:
            nonlocal remaining
            with completion_lock:
                remaining -= 1
                if remaining == 0:
                    module_health_probe_lock.release()

        for future in still_running:
            future.add_done_callback(release_after_probe)
        return payload, True

    def module_health(project: str = "default") -> dict[str, object]:
        # The per-project cache alone does not prevent simultaneous misses for
        # different projects from each starting a 16-worker probe pool. Timed
        # out probes can keep running, so that pattern can grow without bound.
        if not module_health_probe_lock.acquire(blocking=False):
            return {
                "project": project,
                "status": "degraded",
                "counts": {
                    "ready": 0,
                    "degraded": 1,
                    "error": 0,
                    "responding": 0,
                    "timeout": 0,
                },
                "modules": [
                    {
                        "id": "health_scan",
                        "label": "Module health scan",
                        "status": "degraded",
                        "probe_status": "in_progress",
                        "capability_status": "not_evaluated",
                        "reason": "Another module health scan is still running.",
                        "evidence": {},
                        "duration_ms": 0.0,
                    }
                ],
                "privacy_boundary": "Module health calls local status/read-only APIs only. It does not download models, sync connectors, or call external providers.",
            }
        deferred_release = False
        try:
            payload, deferred_release = _module_health_scan(project)
            return payload
        finally:
            if not deferred_release:
                module_health_probe_lock.release()

    integrations = IntegrationHub(
        store,
        health_provider=public_health,
        module_health_provider=module_health,
        metrics_provider=lambda: _scrub_paths(system_metrics(store.data_dir)),
        model_provider=local_ai.status,
        voice_provider=lambda project: voice.status(
            project=project, owner=current_account()
        ),
        developer_provider=developer.status,
        tool_provider=developer.tools,
        backup_provider=enterprise.create_backup,
        backups_provider=enterprise.backups,
    )
    # Start the autonomous scheduler worker for reminder delivery
    # Notifications are owner-filtered. In local mode they belong to the
    # installation; when auth is enforced, only a single active installation
    # owner can receive autonomous reminders. Ambiguous ownership fails closed.
    scheduler_notification_owner = "local"
    if auth_enforcement_enabled():
        active_owners = [
            user
            for user in auth.list_users()
            if user.get("role") == "owner" and user.get("status") == "active"
        ]
        scheduler_notification_owner = (
            str(active_owners[0].get("user_id", "")).strip()
            if len(active_owners) == 1
            else ""
        )
    autonomous_scheduler.create_worker(
        scheduler,
        calendar_system=calendar_system,
        integration_hub=integrations,
        interval_seconds=60,  # Run every 60 seconds
        worker_name="default",
        notification_owner=scheduler_notification_owner,
        # Where several accounts can exist, the owner's calendar has its own
        # storage space; personal_remote keeps the plain project (see _account_owner).
        calendar_project=account_space(
            "default",
            scheduler_notification_owner
            if auth_enforcement_enabled()
            and settings.deployment_mode != "personal_remote"
            else "",
        ),
    )
    autonomous_scheduler.start_worker("default")
    health_routes = HealthRouteDependencies(
        health=public_health,
        system_metrics=lambda: _scrub_paths(system_metrics(store.data_dir)),
        ui_build_info=lambda: _scrub_paths(ui_build_info()),
        module_health=lambda project="default": _scrub_paths(module_health(project)),
        handler_specs=handler_specs,
    )

    def diagnose_chat(project: str) -> dict[str, object]:
        started = time.perf_counter()
        direct_status = adaptive_engine.direct.status()
        resident = (
            next(
                (
                    item
                    for item in direct_status.get("models", [])
                    if item.get("kind") == "llm"
                ),
                None,
            )
            if direct_status.get("running")
            else None
        )
        if resident:
            result = gateway.complete(
                [{"role": "user", "content": "Reply briefly: OpenAgent model online."}],
                provider_id="openvino-direct",
                model=str(resident.get("model_id", "")) or None,
                allow_external=False,
            )
        else:
            result = gateway.complete(
                [{"role": "user", "content": "Reply briefly: OpenAgent model online."}],
                provider_id="local",
                allow_external=False,
            )
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        fallback = bool(
            result.metadata.get("deterministic_fallback")
            or result.metadata.get("fallback_from")
        )
        store.add_audit_event(
            AuditEvent(
                actor="chat",
                action="chat.model_diagnose",
                resource=f"model:{result.provider}:{result.model}",
                project=project,
                metadata={
                    "provider": result.provider,
                    "model": result.model,
                    "fallback": fallback,
                    "duration_ms": duration_ms,
                },
            )
        )
        return {
            "status": "fallback" if fallback else "online",
            "provider": result.provider,
            "model": result.model,
            "duration_ms": duration_ms,
            "content": result.content,
            "metadata": result.metadata,
            "privacy_boundary": "Diagnosis uses Auto routing with local providers only and does not allow external provider calls.",
        }

    def core_route_dependencies(read_json, account: str = "") -> CoreRouteDependencies:
        visible = enterprise.event_visibility(account)

        def ingest_own(*, type: str, project: str, metadata: dict, **event) -> dict:
            if type.strip() == "organization_memory":
                raise PermissionError(
                    "organization memory is added through its workspace"
                )
            return context.ingest(
                type=type,
                project=project,
                metadata={**metadata, "owner": account},
                **event,
            )

        return CoreRouteDependencies(
            capabilities=vision_coverage,
            runtime_plan=local_ai.smooth_runtime_plan,
            mission_features=lambda project: mission_control.feature_matrix(
                project=project
            ),
            context_snapshot=lambda project: context.snapshot(
                project=project, visible=visible
            ),
            search_events=lambda query, project, limit: context.search(
                query, project=project, limit=limit, visible=visible
            ),
            diagnose_chat=diagnose_chat,
            ingest_event=context.ingest if visible is None else ingest_own,
            hard_audit=lambda project: run_hard_audit(store, project=project),
            mission_run_check=lambda project: mission_control.run_full_check(
                project=project
            ),
            read_json=read_json,
        )

    def agent_route_dependencies(read_json, handler) -> AgentRouteDependencies:
        return AgentRouteDependencies(
            agents=agents,
            multi_agent=multi_agent,
            store=store,
            owner=handler._account_owner() or "local",
            auth_enforced=auth_enforcement_enabled(),
            first=first,
            parse_bool=parse_bool,
            read_json=read_json,
        )

    def workspace_route_dependencies(read_json, handler) -> WorkspaceRouteDependencies:
        return WorkspaceRouteDependencies(
            workspace=workspace,
            first=first,
            parse_int=parse_int,
            read_json=read_json,
            scope_owner=handler._account_owner,
        )

    def assistant_route_dependencies(read_json, handler) -> AssistantRouteDependencies:
        return AssistantRouteDependencies(
            assistant=assistant,
            first=first,
            parse_int=parse_int,
            read_json=read_json,
            scope_owner=handler._account_owner,
        )

    def twin_route_dependencies(read_json, handler) -> TwinRouteDependencies:
        return TwinRouteDependencies(
            twin=digital_twin,
            first=first,
            read_json=read_json,
            scope_owner=handler._account_owner,
        )

    def semantic_route_dependencies(read_json, handler) -> SemanticRouteDependencies:
        return SemanticRouteDependencies(
            semantic_memory=semantic_memory,
            read_json=read_json,
            scope_owner=handler._account_owner,
        )

    def vault_route_dependencies(read_json, handler) -> VaultRouteDependencies:
        return VaultRouteDependencies(
            vault=vault,
            first=first,
            parse_int=parse_int,
            read_json=read_json,
            scope_owner=handler._account_owner,
        )

    def knowledge_route_dependencies(handler) -> KnowledgeRouteDependencies:
        return KnowledgeRouteDependencies(
            knowledge=knowledge,
            gateway=gateway,
            media=media,
            read_json=handler.read_json,
            headers=handler.headers,
            read_body=handler.read_body,
            upload_limit_bytes=settings.upload_limit_bytes,
            auth_scope_owner=handler._auth_scope_owner,
        )

    def finetune_route_dependencies(read_json, handler) -> FineTuneRouteDependencies:
        return FineTuneRouteDependencies(
            fine_tuning=fine_tuning,
            read_json=read_json,
            scope_owner=handler._account_owner,
        )

    def scraper_route_dependencies(read_json, handler) -> ScraperRouteDependencies:
        return ScraperRouteDependencies(
            scraper=scraper,
            first=first,
            parse_bool=parse_bool,
            read_json=read_json,
            scope_owner=handler._account_owner,
        )

    def draft_route_dependencies(handler) -> DraftRouteDependencies:
        return DraftRouteDependencies(
            documents=documents,
            read_json=handler.read_json,
            auth_scope_owner=handler._auth_scope_owner,
            document_write_owner=handler._document_write_owner,
        )

    def document_route_dependencies(handler) -> DocumentRouteDependencies:
        return DocumentRouteDependencies(
            documents=documents,
            read_json=handler.read_json,
            auth_scope_owner=handler._auth_scope_owner,
            document_write_owner=handler._document_write_owner,
            first=first,
            parse_int=parse_int,
            parse_bool=parse_bool,
        )

    def media_route_dependencies(handler) -> MediaRouteDependencies:
        return MediaRouteDependencies(
            media=media,
            voice=voice,
            read_json=handler.read_json,
            handle_voice_upload=handler._handle_voice_upload,
            personal_remote=settings.deployment_mode == "personal_remote",
            auth_scope_owner=handler._auth_scope_owner,
        )

    def workflow_route_dependencies(handler) -> WorkflowRouteDependencies:
        return WorkflowRouteDependencies(
            store=store,
            workflows=workflows,
            read_json=handler.read_json,
            first=first,
            parse_int=parse_int,
            parse_bool=parse_bool,
            scope_owner=handler._account_owner,
        )

    def auth_route_dependencies(handler) -> AuthRouteDependencies:
        return AuthRouteDependencies(
            auth=auth,
            read_json=handler.read_json,
            bearer_token=handler._bearer_token,
            bootstrap_token=lambda: handler.headers.get(
                "X-OpenAgent-Bootstrap-Token", ""
            ),
            request_ip=handler._client_ip,
            user_agent=lambda: handler.headers.get("User-Agent", ""),
            request_origin=lambda: handler.headers.get("Origin", ""),
        )

    def worker_route_dependencies(read_json) -> WorkerRouteDependencies:
        return WorkerRouteDependencies(
            status=lambda project: store.worker_status(project=project),
            list_jobs=lambda project, state, limit: store.list_jobs(
                project=project, state=state, limit=limit
            ),
            get_job=store.get_job,
            dead_letters=lambda project, limit: store.list_dead_letter_jobs(
                project=project, limit=limit
            ),
            enqueue=lambda job_type,
            payload,
            project,
            priority,
            max_attempts: worker_runtime.enqueue(
                job_type,
                payload,
                project=project,
                priority=priority,
                max_attempts=max_attempts,
            ),
            run_once=worker_runtime.run_once,
            cancel=lambda job_id, reason: store.cancel_job(job_id, reason=reason),
            retry=store.retry_job,
            read_json=read_json,
        )

    def vector_route_dependencies(
        read_json, auth_scope_owner
    ) -> VectorRouteDependencies:
        return VectorRouteDependencies(
            vector_store=vector_store,
            read_json=read_json,
            auth_scope_owner=auth_scope_owner,
        )

    def advanced_rag_route_dependencies(
        read_json, auth_scope_owner
    ) -> AdvancedRAGRouteDependencies:
        return AdvancedRAGRouteDependencies(
            rag=advanced_rag, read_json=read_json, auth_scope_owner=auth_scope_owner
        )

    def inference_route_dependencies(
        read_json, cancelled=None, anthropic_version=None, disconnect_watcher=None
    ) -> InferenceRouteDependencies:
        if disconnect_watcher is not None:

            def read_json_after_body():
                payload = read_json()
                # Do not peek at the shared keep-alive socket until the HTTP
                # parser has consumed this request body. Starting earlier can
                # race the handler's read and leave a blocking MSG_PEEK on an
                # empty socket while the connection is still open.
                disconnect_watcher.start()
                return payload
        else:
            read_json_after_body = read_json
        return InferenceRouteDependencies(
            gateway=gateway,
            store=store,
            read_json=read_json_after_body,
            cancelled=cancelled,
            anthropic_version=anthropic_version,
        )

    def ultra_model_route_dependencies(
        read_json, scope_owner=lambda: ""
    ) -> UltraModelRouteDependencies:
        return UltraModelRouteDependencies(
            engine=ultra_model, read_json=read_json, scope_owner=scope_owner
        )

    def adaptive_engine_route_dependencies(
        read_json, scope_owner=lambda: ""
    ) -> AdaptiveEngineRouteDependencies:
        return AdaptiveEngineRouteDependencies(
            engine=adaptive_engine, read_json=read_json, scope_owner=scope_owner
        )

    def contacts_route_dependencies(
        read_json, query_owner, payload_owner
    ) -> ContactsRouteDependencies:
        return ContactsRouteDependencies(
            contacts=contacts_manager,
            query_owner=query_owner,
            payload_owner=payload_owner,
            read_json=read_json,
        )

    def backup_route_dependencies(read_json) -> BackupRouteDependencies:
        return BackupRouteDependencies(backups=backup_restore, read_json=read_json)

    def model_cookbook_route_dependencies(
        read_json, handler
    ) -> ModelCookbookRouteDependencies:
        return ModelCookbookRouteDependencies(
            cookbook=model_cookbook,
            read_json=read_json,
            scope_owner=handler._account_owner,
        )

    def model_serve_route_dependencies(
        read_json, query_owner, payload_owner
    ) -> ModelServeRouteDependencies:
        return ModelServeRouteDependencies(
            serve_manager=serve_manager,
            ultra_model_service=ultra_model_service,
            read_json=read_json,
            query_owner=query_owner,
            auth_scope_owner=payload_owner,
        )

    def voice_conversation_route_dependencies(
        read_json, query_owner, payload_owner
    ) -> VoiceConversationRouteDependencies:
        return VoiceConversationRouteDependencies(
            manager=voice_conversation_manager,
            read_json=read_json,
            query_owner=query_owner,
            auth_scope_owner=payload_owner,
        )

    def advanced_route_dependencies(
        read_json, query_owner, payload_owner
    ) -> AdvancedRouteDependencies:
        return AdvancedRouteDependencies(
            doc_processor=doc_processor_service,
            knowledge_graph=knowledge_graph_service,
            rag_service=rag_service,
            reasoning_service=reasoning_service,
            memory_service=memory_service,
            embeddings=embeddings_service,
            read_json=read_json,
            query_owner=query_owner,
            auth_scope_owner=payload_owner,
        )

    def document_processing_route_dependencies(
        read_json, payload_owner
    ) -> DocumentProcessingRouteDependencies:
        return DocumentProcessingRouteDependencies(
            processing=document_processing,
            payload_owner=payload_owner,
            read_json=read_json,
            gateway=gateway,
        )

    def image_studio_route_dependencies(
        read_json, query_owner, payload_owner
    ) -> ImageStudioRouteDependencies:
        return ImageStudioRouteDependencies(
            studio=image_studio,
            first=first,
            parse_int=parse_int,
            query_owner=query_owner,
            payload_owner=payload_owner,
            read_json=read_json,
        )

    def scheduler_route_dependencies(
        read_json, query_owner, payload_owner
    ) -> SchedulerRouteDependencies:
        return SchedulerRouteDependencies(
            scheduler=scheduler,
            autonomous_scheduler=autonomous_scheduler,
            first=first,
            parse_bool=parse_bool,
            parse_int=parse_int,
            query_owner=query_owner,
            payload_owner=payload_owner,
            read_json=read_json,
        )

    def science_route_dependencies(read_json, handler) -> ScienceRouteDependencies:
        return ScienceRouteDependencies(
            agent=scientific_agent,
            run_agent=lambda goal, project="default": agents.run(
                "scientific",
                goal,
                project=project,
                owner=handler._auth_scope_owner() or "local",
            ),
            read_json=read_json,
            service=scientific_service,
            gateway=gateway,
            auth_scope_owner=handler._auth_scope_owner,
            scope_owner=handler._account_owner,
        )

    def codebase_route_dependencies(
        read_json, query_owner, payload_owner
    ) -> CodebaseRouteDependencies:
        return CodebaseRouteDependencies(
            codebase=codebase,
            first=first,
            parse_bool=parse_bool,
            parse_int=parse_int,
            query_owner=query_owner,
            payload_owner=payload_owner,
            read_json=read_json,
        )

    def chat_route_dependencies(
        read_json, cancelled=None, disconnect_watcher=None, auth_scope_owner=None
    ) -> ChatRouteDependencies:
        def read_chat_json():
            payload = read_json()
            # Start only after the body is consumed: the watcher peeks at the
            # socket and must not mistake unread request bytes for a disconnect.
            if disconnect_watcher is not None:
                disconnect_watcher.start()
            return payload

        return ChatRouteDependencies(
            store=store,
            chat=chat,
            artifacts=chat_artifacts,
            first=first,
            parse_bool=parse_bool,
            parse_int=parse_int,
            read_json=read_chat_json if disconnect_watcher is not None else read_json,
            cancelled=cancelled,
            auth_scope_owner=auth_scope_owner,
        )

    def conversation_route_dependencies(
        read_json, query_owner, payload_owner, owner_scope=None
    ) -> ConversationRouteDependencies:
        return ConversationRouteDependencies(
            organization=conversation_organization,
            first=first,
            parse_bool=parse_bool,
            parse_int=parse_int,
            query_owner=query_owner,
            payload_owner=payload_owner,
            read_json=read_json,
            owner_scope=owner_scope,
        )

    def identity_route_dependencies(handler) -> IdentityRouteDependencies:
        return IdentityRouteDependencies(
            identity=enterprise_identity,
            auth=auth,
            read_json=handler.read_json,
            resolve_user=lambda: auth.resolve_bearer(handler._bearer_token()),
            request_origin=lambda: handler.headers.get("Origin", "").strip()
            or f"http://{handler.headers.get('Host', f'{host}:{port}')}",
            request_ip=handler._client_ip,
            user_agent=lambda: handler.headers.get("User-Agent", ""),
        )

    def terminal_route_dependencies(
        read_json, query_owner, payload_owner
    ) -> TerminalRouteDependencies:
        return TerminalRouteDependencies(
            terminal=safe_terminal,
            first=first,
            parse_bool=parse_bool,
            parse_int=parse_int,
            query_owner=query_owner,
            payload_owner=payload_owner,
            read_json=read_json,
            codeq_project_workspace=lambda project_id, owner: _codeq_project_workspace(
                project_id, owner
            ),
            codeq_accept_workspace=codebase.accept_workspace_for_owner,
            codeq_project_shell=lambda project_id, owner: _codeq_project_shell_factory(
                project_id, owner
            ),
        )

    def _codeq_project_workspace(codebase_project_id: str, owner: str) -> Path:
        """Resolve a terminal root from an owner-scoped CodeQ project record."""
        project = codebase.get_project(codebase_project_id, owner=owner)
        workspace = project.get("workspace") or {}
        workspace_path = Path(str(workspace.get("workspace_path", ""))).resolve()
        if not workspace_path.is_dir():
            raise KeyError("CodeQ project workspace not found")
        return workspace_path

    def _codeq_project_shell_factory(codebase_project_id: str, owner: str):
        from ..codebase.sandbox.preview_sandbox import PreviewSandbox

        project = codebase.get_project(codebase_project_id, owner=owner)
        workspace = project.get("workspace") or {}
        if str(workspace.get("sandbox_backend", "")) != "restricted":
            raise PermissionError(
                "this CodeQ workspace is not using the restricted sandbox"
            )
        sandbox = PreviewSandbox(store.data_dir)
        root = Path(str(workspace.get("workspace_path", ""))).resolve()

        def launch(argv, cwd, cols, rows):
            return sandbox.launch_workspace_shell(
                argv, cwd=cwd, workspace=root, cols=cols, rows=rows
            )

        return launch

    def mcp_runtime_route_dependencies(
        read_json, query_owner, payload_owner
    ) -> MCPRuntimeRouteDependencies:
        return MCPRuntimeRouteDependencies(
            runtime=mcp_runtime,
            first=first,
            parse_bool=parse_bool,
            parse_int=parse_int,
            query_owner=query_owner,
            payload_owner=payload_owner,
            read_json=read_json,
        )

    def tool_runtime_route_dependencies(
        read_json, payload_owner
    ) -> ToolRuntimeRouteDependencies:
        return ToolRuntimeRouteDependencies(
            runtime=tool_runtime,
            payload_owner=payload_owner,
            read_json=read_json,
        )

    def compute_route_dependencies(read_json) -> ComputeRouteDependencies:
        return ComputeRouteDependencies(router=compute_router, read_json=read_json)

    def agent_bridge_route_dependencies(
        read_json, handler
    ) -> AgentBridgeRouteDependencies:
        def bridge_query_owner(params):
            owner = handler._account_owner()
            if owner:
                return owner
            if auth_enforcement_enabled():
                return "local"
            return handler._query_owner(params)

        def bridge_payload_owner(payload):
            owner = handler._account_owner()
            if owner:
                return owner
            if auth_enforcement_enabled():
                return "local"
            return handler._payload_owner(payload)

        return AgentBridgeRouteDependencies(
            bridge=agent_bridge,
            first=first,
            parse_int=parse_int,
            query_owner=bridge_query_owner,
            payload_owner=bridge_payload_owner,
            read_json=read_json,
        )

    def developer_route_dependencies(read_json) -> DeveloperRouteDependencies:
        return DeveloperRouteDependencies(
            developer=developer,
            parse_bool=parse_bool,
            read_json=read_json,
        )

    def fact_provenance_route_dependencies(
        read_json, handler
    ) -> FactProvenanceRouteDependencies:
        return FactProvenanceRouteDependencies(
            fact_provenance=fact_provenance,
            first=first,
            parse_int=parse_int,
            read_json=read_json,
            scope_owner=handler._account_owner,
        )

    def legacy_attribution_route_dependencies(
        read_json, handler
    ) -> LegacyAttributionRouteDependencies:
        return LegacyAttributionRouteDependencies(
            legacy_attribution=legacy_attribution,
            first=first,
            read_json=read_json,
            auth_scope_owner=handler._auth_scope_owner,
        )

    def security_route_dependencies(
        read_json, approver=None
    ) -> SecurityRouteDependencies:
        return SecurityRouteDependencies(
            security=security_privacy,
            security_error=SecurityPrivacyError,
            store=store,
            first=first,
            parse_bool=parse_bool,
            parse_int=parse_int,
            read_json=read_json,
            approver=approver,
        )

    class OpenAgentHandler(BaseHTTPRequestHandler):
        server_version = "OpenAgent/0.1"
        timeout = HEADER_READ_TIMEOUT_SECONDS

        def parse_request(self) -> bool:
            parsed = super().parse_request()
            # Only the request head is bounded here; a slow download or a
            # long-running stream must not inherit this limit.
            self.connection.settimeout(None)
            return parsed

        def _client_ip(self) -> str:
            """The caller's address, looking past OPENAGENT_TRUSTED_PROXIES."""
            peer = str(self.client_address[0]) if self.client_address else ""
            headers = getattr(
                self, "headers", None
            )  # unset when the request line was unreadable
            if headers is None:
                return peer
            return client_address(
                peer,
                headers.get_all("X-Forwarded-For", []),
                headers.get_all("Forwarded", []),
                settings.trusted_proxies,
            )

        def _enforce_personal_remote_transport(self) -> bool:
            """Reject requests outside the configured private HTTPS proxy boundary."""
            if settings.deployment_mode != "personal_remote":
                return True

            def allowed_host(value: str) -> bool:
                raw = value.strip().lower()
                if not raw or any(char in raw for char in "\r\n @"):
                    return False
                try:
                    parsed = urlparse("//" + raw)
                    actual_host = (parsed.hostname or "").rstrip(".")
                    actual_port = parsed.port
                except ValueError:
                    return False
                if not actual_host:
                    return False
                for configured in settings.trusted_hosts:
                    try:
                        expected = urlparse("//" + configured)
                        expected_host = (expected.hostname or "").rstrip(".")
                        expected_port = expected.port
                    except ValueError:
                        continue
                    if actual_host != expected_host:
                        continue
                    if expected_port is not None:
                        if actual_port == expected_port:
                            return True
                    elif actual_port in {None, 443}:
                        return True
                return False

            request_host = self.headers.get("Host", "")
            if not allowed_host(request_host):
                self.send_json(
                    {"error": "request host is not allowed"},
                    status=HTTPStatus.MISDIRECTED_REQUEST,
                )
                return False
            forwarded_proto = self.headers.get("X-Forwarded-Proto", "").strip().lower()
            if forwarded_proto != "https":
                self.send_json(
                    {"error": "personal remote requires the configured HTTPS proxy"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return False
            origin = self.headers.get("Origin", "").strip()
            if origin:
                try:
                    parsed_origin = urlparse(origin)
                except ValueError:
                    self.send_json(
                        {"error": "request origin is not allowed"},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return False
                if parsed_origin.scheme.lower() != "https" or not allowed_host(
                    parsed_origin.netloc
                ):
                    self.send_json(
                        {"error": "request origin is not allowed"},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return False
            return True

        def handle_one_request(self) -> None:
            self.request_id = uuid4().hex
            self._json_body_cache = None
            self._response_flushed = False
            self._body_consumed = False
            self._auth_user = (
                None  # a kept-alive connection authenticates every request
            )
            started = time.monotonic()
            try:
                super().handle_one_request()
            except RequestRejected as exc:
                self.send_json({"error": str(exc)}, status=exc.status)
            except (ConnectionError, TimeoutError):
                raise  # a dropped or timed-out client is the server loop's business
            except Exception as exc:
                known = client_error(exc)
                if known is not None and not self._response_flushed:
                    self._headers_buffer = []
                    self.send_json({"error": known[1]}, status=known[0])
                    return
                # A route bug must reach the client as a generic 500, never as a
                # silently dropped connection and never with its message or paths.
                HTTP_LOG.exception("unhandled route error")
                self.close_connection = True
                if not self._response_flushed:
                    self._headers_buffer = []  # discard any half-built header block
                    self.send_json(
                        {"error": "Internal server error."},
                        status=HTTPStatus.INTERNAL_SERVER_ERROR,
                    )
            finally:
                set_acting_account("")
                self._discard_unread_body()
                path = getattr(self, "path", "")
                if path:
                    HTTP_LOG.info(
                        json.dumps(
                            {
                                "event": "http.request",
                                "request_id": self.request_id,
                                "method": getattr(self, "command", ""),
                                "path": urlparse(path).path,
                                "duration_ms": round(
                                    (time.monotonic() - started) * 1000, 3
                                ),
                                "client": self._client_ip(),
                            },
                            sort_keys=True,
                        )
                    )

        def end_headers(self) -> None:
            self.send_header("X-Request-ID", getattr(self, "request_id", uuid4().hex))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Permissions-Policy", "camera=(), geolocation=(), microphone=(self)"
            )
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
                "connect-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'",
            )
            origin = self.headers.get("Origin", "").strip()
            if settings.deployment_mode == "personal_remote" and urlparse(
                getattr(self, "path", "/")
            ).path.startswith(("/api/", "/v1/")):
                self.send_header("Cache-Control", "no-store, private")
            if origin and origin in settings.trusted_origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            retry_after = getattr(self, "_retry_after", 0)
            if retry_after:
                self.send_header("Retry-After", str(retry_after))
            super().end_headers()
            self._response_flushed = True

        def do_OPTIONS(self) -> None:
            if not self._enforce_personal_remote_transport():
                return
            origin = self.headers.get("Origin", "").strip()
            if not origin or origin not in settings.trusted_origins:
                self.send_json(
                    {"error": "origin is not trusted"}, status=HTTPStatus.FORBIDDEN
                )
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header(
                "Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS"
            )
            allowed_headers = "Authorization, Content-Type, X-Response-Envelope"
            if urlparse(self.path).path == "/v1/messages":
                # Anthropic browser clients use x-api-key and must send the
                # required protocol-version header. Keep these credentials
                # scoped to the one endpoint whose auth gate accepts them.
                allowed_headers += ", x-api-key, anthropic-version"
            self.send_header("Access-Control-Allow-Headers", allowed_headers)
            self.send_header("Access-Control-Max-Age", "600")
            self.end_headers()

        def _enforce_same_origin_write(self, method: str) -> bool:
            """Refuse a browser write that another site's page started.

            A page on any origin can POST text/plain JSON to this loopback API
            without a CORS preflight, so the side effect would run even though
            the page cannot read the answer. Browsers always attach Origin to
            such requests; clients that send none (curl, SDKs, tests) pass.
            personal_remote validates Origin against its own host list above.
            """
            if method == "GET" or settings.deployment_mode == "personal_remote":
                return True
            origin = self.headers.get("Origin", "").strip()
            if not origin or origin in settings.trusted_origins:
                return True
            try:
                parsed_origin = urlparse(origin)
            except ValueError:
                parsed_origin = None
            host = self.headers.get("Host", "").strip().lower()
            if (
                parsed_origin is not None
                and host
                and parsed_origin.scheme in {"http", "https"}
                and parsed_origin.netloc.lower() == host
            ):
                return True
            self.send_json(
                {"error": "cross-origin request refused"}, status=HTTPStatus.FORBIDDEN
            )
            return False

        def _enforce_loopback_host(self) -> bool:
            """Refuse a request whose Host is not a local name (DNS rebinding).

            A hostile page can make its own domain resolve to 127.0.0.1 and then
            read this API as "same origin". Only applies when the server is bound
            to loopback; LAN binds and personal_remote have their own checks.
            """
            if (
                not settings.loopback_only
                or settings.deployment_mode == "personal_remote"
            ):
                return True
            host = self.headers.get("Host", "").strip().lower()
            # No Host at all (HTTP/1.0 tools) cannot come from a browser, so it is no rebinding vector.
            if not host or is_loopback_host(host, strip_port=True):
                return True
            bare = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
            if (
                bare.rstrip(".") in settings.trusted_request_hosts
                or host.rstrip(".") in settings.trusted_request_hosts
            ):
                return True
            self.send_json(
                {"error": "request host is not allowed"}, status=HTTPStatus.FORBIDDEN
            )
            return False

        def _admit_request(self, method: str):
            """Parse the request URL and run the transport, rate-limit and auth gates in order.

            Returns the parsed URL, or None when a gate already answered the request.
            """
            parsed = urlparse(self.path)
            if not self._enforce_personal_remote_transport():
                return None
            if not self._enforce_loopback_host():
                return None
            if not self._enforce_same_origin_write(method):
                return None
            if not self._enforce_rate_limit(parsed.path):
                return None
            if not self._enforce_auth_gate(parsed.path, method):
                return None
            set_acting_account(self._account_owner())
            # JSON bodies are checked where they are read; this covers the path and query.
            if SPACE_SEPARATOR in unquote(parsed.path) or names_account_space(
                parse_qs(parsed.query)
            ):
                raise RequestRejected(
                    "Project names may not contain the account separator."
                )
            return parsed

        def do_GET(self) -> None:
            parsed = self._admit_request("GET")
            if parsed is None:
                return
            if parsed.path == "/metrics":
                metrics_route = handle_inference_get(
                    parsed.path,
                    parsed.query,
                    inference_route_dependencies(self.read_json),
                )
                if (
                    metrics_route is None
                    or not isinstance(metrics_route.payload, dict)
                    or "_prometheus" not in metrics_route.payload
                ):
                    self.send_json(
                        {"error": "metrics unavailable"},
                        status=HTTPStatus.SERVICE_UNAVAILABLE,
                    )
                    return
                body = str(metrics_route.payload["_prometheus"]).encode("utf-8")
                self.send_response(metrics_route.status)
                self.send_header(
                    "Content-Type", "text/plain; version=0.0.4; charset=utf-8"
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            core_route = handle_core_get(
                parsed.path,
                parsed.query,
                core_route_dependencies(self.read_json, self._auth_scope_owner()),
            )
            if self.send_route_result(core_route):
                return
            agent_route = handle_agents_get(
                parsed.path,
                parsed.query,
                agent_route_dependencies(self.read_json, self),
            )
            if isinstance(agent_route, StreamRouteResult):
                self.send_event_stream(agent_route.events, headers=agent_route.headers)
                return
            if self.send_route_result(agent_route):
                return
            workspace_route = handle_workspace_get(
                parsed.path,
                parsed.query,
                workspace_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(workspace_route):
                return
            assistant_route = handle_assistant_get(
                parsed.path,
                parsed.query,
                assistant_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(assistant_route):
                return
            twin_route = handle_twin_get(
                parsed.path, parsed.query, twin_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(twin_route):
                return
            semantic_route = handle_semantic_get(
                parsed.path,
                parsed.query,
                semantic_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(semantic_route):
                return
            vault_route = handle_vault_get(
                parsed.path,
                parsed.query,
                vault_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(vault_route):
                return
            knowledge_route = handle_knowledge_get(
                parsed.path, parsed.query, knowledge_route_dependencies(self)
            )
            if self.send_route_result(knowledge_route):
                return
            finetune_route = handle_finetune_get(
                parsed.path,
                parsed.query,
                finetune_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(finetune_route):
                return
            local_ai_route = handle_local_ai_get(
                parsed.path,
                parsed.query,
                LocalAiRouteDependencies(local_ai=local_ai, read_json=self.read_json),
            )
            if self.send_route_result(local_ai_route):
                return
            scraper_route = handle_scraper_get(
                parsed.path,
                parsed.query,
                scraper_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(scraper_route):
                return
            draft_route = handle_draft_get(
                parsed.path, parsed.query, draft_route_dependencies(self)
            )
            if self.send_route_result(draft_route):
                return
            media_route = handle_media_get(
                parsed.path, parsed.query, media_route_dependencies(self)
            )
            if isinstance(media_route, MediaContentRouteResult):
                self.send_media_content(
                    media_route.body,
                    content_type=media_route.content_type,
                    cache_control=media_route.cache_control,
                )
                return
            if self.send_route_result(media_route):
                return
            voice_route = handle_voice_get(
                parsed.path,
                VoiceRouteDependencies(
                    voice=voice,
                    voice_websocket=voice_websocket,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    read_json=self.read_json,
                    read_query_string=lambda: parse_qs(parsed.query),
                ),
            )
            if isinstance(voice_route, StreamRouteResult):
                self.send_event_stream(voice_route.events, headers=voice_route.headers)
                return
            if self.send_route_result(voice_route):
                return
            workflow_route = handle_workflows_get(
                parsed.path, parsed.query, workflow_route_dependencies(self)
            )
            if isinstance(workflow_route, StreamRouteResult):
                self.send_event_stream(
                    workflow_route.events, headers=workflow_route.headers
                )
                return
            if self.send_route_result(workflow_route):
                return
            auth_route = handle_auth_get(
                parsed.path, parsed.query, auth_route_dependencies(self)
            )
            if self.send_route_result(auth_route):
                return
            developer_route = handle_developer_get(
                parsed.path,
                parsed.query,
                developer_route_dependencies(self.read_json),
            )
            if self.send_route_result(developer_route):
                return
            fact_provenance_route = handle_fact_provenance_get(
                parsed.path,
                parsed.query,
                fact_provenance_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(fact_provenance_route):
                return
            legacy_attribution_route = handle_legacy_attribution_get(
                parsed.path,
                parsed.query,
                legacy_attribution_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(legacy_attribution_route):
                return
            security_route = handle_security_get(
                parsed.path,
                parsed.query,
                security_route_dependencies(
                    self.read_json, approver=self._account_owner
                ),
            )
            if self.send_route_result(security_route):
                return
            chat_route = handle_chat_get(
                parsed.path,
                parsed.query,
                chat_route_dependencies(
                    self.read_json, auth_scope_owner=self._account_owner
                ),
            )
            if self.send_route_result(chat_route):
                return
            if parsed.path.startswith("/api/codebase/runs/") and parsed.path.endswith(
                "/events/stream"
            ):
                params = parse_qs(parsed.query)
                run_id = unquote(
                    parsed.path.removeprefix("/api/codebase/runs/").removesuffix(
                        "/events/stream"
                    )
                ).strip("/")
                try:
                    owner = self._query_owner(params) or "local"
                    # Validate existence and ownership before committing the
                    # response as text/event-stream.  event_stream is lazy, so
                    # its first authorization check otherwise happens only
                    # after send_event_stream has sent HTTP 200 headers.
                    codebase.get_run(run_id, owner=owner)
                    stream = codebase.event_stream(
                        run_id,
                        owner=owner,
                        after=parse_int(first(params, "after"), default=0),
                        timeout_seconds=parse_int(
                            first(params, "timeout_seconds"), default=120
                        ),
                    )
                    self.send_event_stream(stream)
                except KeyError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            identity_route = handle_identity_get(
                parsed.path, identity_route_dependencies(self)
            )
            if self.send_route_result(identity_route):
                return
            health_route = handle_health_get(
                parsed.path,
                parsed.query,
                replace(health_routes, scope_owner=self._account_owner),
            )
            if self.send_route_result(health_route):
                return
            worker_route = handle_worker_get(
                parsed.path, parsed.query, worker_route_dependencies(self.read_json)
            )
            if self.send_route_result(worker_route):
                return
            vector_route = handle_vector_get(
                parsed.path,
                parsed.query,
                vector_route_dependencies(self.read_json, self._auth_scope_owner),
            )
            if self.send_route_result(vector_route):
                return
            advanced_rag_route = handle_advanced_rag_get(
                parsed.path,
                parsed.query,
                advanced_rag_route_dependencies(self.read_json, self._auth_scope_owner),
            )
            if self.send_route_result(advanced_rag_route):
                return
            inference_route = handle_inference_get(
                parsed.path,
                parsed.query,
                inference_route_dependencies(self.read_json),
            )
            if self.send_route_result(inference_route):
                return
            ultra_model_route = handle_ultra_model_get(
                parsed.path,
                parsed.query,
                ultra_model_route_dependencies(self.read_json, self._account_owner),
            )
            if self.send_route_result(ultra_model_route):
                return
            adaptive_engine_route = handle_adaptive_engine_get(
                parsed.path,
                parsed.query,
                adaptive_engine_route_dependencies(self.read_json, self._account_owner),
            )
            if self.send_route_result(adaptive_engine_route):
                return
            contacts_route = handle_contacts_get(
                parsed.path,
                parsed.query,
                contacts_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(contacts_route):
                return
            backup_route = handle_backup_get(
                parsed.path, backup_route_dependencies(self.read_json)
            )
            if self.send_route_result(backup_route):
                return
            model_cookbook_route = handle_model_cookbook_get(
                parsed.path,
                parsed.query,
                model_cookbook_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(model_cookbook_route):
                return
            model_serve_route = handle_model_serve_get(
                parsed.path,
                parsed.query,
                model_serve_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(model_serve_route):
                return
            voice_conversation_route = handle_voice_conversation_get(
                parsed.path,
                parsed.query,
                voice_conversation_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(voice_conversation_route):
                return

            advanced_route = handle_advanced_get(
                parsed.path,
                parsed.query,
                advanced_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(advanced_route):
                return

            image_studio_route = handle_image_studio_get(
                parsed.path,
                parsed.query,
                image_studio_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if isinstance(image_studio_route, MediaContentRouteResult):
                self.send_media_content(
                    image_studio_route.body,
                    content_type=image_studio_route.content_type,
                    cache_control=image_studio_route.cache_control,
                )
                return
            if self.send_route_result(image_studio_route):
                return
            scheduler_route = handle_scheduler_get(
                parsed.path,
                parsed.query,
                scheduler_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(scheduler_route):
                return
            science_route = handle_science_get(
                parsed.path,
                parsed.query,
                science_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(science_route):
                return
            codebase_route = handle_codebase_get(
                parsed.path,
                parsed.query,
                codebase_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(codebase_route):
                return
            conversation_route = handle_conversation_get(
                parsed.path,
                parsed.query,
                conversation_route_dependencies(
                    self.read_json,
                    self._query_owner,
                    self._payload_owner,
                    self._account_owner,
                ),
            )
            if self.send_route_result(conversation_route):
                return
            skill_route = handle_skill_get(
                parsed.path,
                parsed.query,
                SkillRouteDependencies(
                    skills=skills,
                    read_json=self.read_json,
                    scope_owner=self._account_owner,
                ),
            )
            if self.send_route_result(skill_route):
                return
            terminal_route = handle_terminal_get(
                parsed.path,
                parsed.query,
                terminal_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(terminal_route):
                return
            mcp_runtime_route = handle_mcp_runtime_get(
                parsed.path,
                parsed.query,
                mcp_runtime_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(mcp_runtime_route):
                return
            tool_runtime_route = handle_tool_runtime_get(
                parsed.path,
                tool_runtime_route_dependencies(self.read_json, self._payload_owner),
            )
            if self.send_route_result(tool_runtime_route):
                return
            compute_route = handle_compute_get(
                parsed.path, compute_route_dependencies(self.read_json)
            )
            if self.send_route_result(compute_route):
                return
            agent_bridge_route = handle_agent_bridge_get(
                parsed.path,
                parsed.query,
                agent_bridge_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(agent_bridge_route):
                return
            communication_route = handle_communication_get(
                parsed.path,
                parsed.query,
                CommunicationRouteDependencies(
                    communication=communication,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    read_json=self.read_json,
                ),
            )
            if self.send_route_result(communication_route):
                return
            enterprise_route = handle_enterprise_get(
                parsed.path,
                parsed.query,
                EnterpriseRouteDependencies(
                    enterprise=enterprise,
                    enterprise_identity=enterprise_identity,
                    auth=auth,
                    read_json=self.read_json,
                    auth_scope_owner=self._auth_scope_owner,
                    bearer_token=lambda: "",
                    first=first,
                    parse_qs_param=first,
                ),
            )
            if self.send_route_result(enterprise_route):
                return
            calendar_route = handle_calendar_get(
                parsed.path,
                parsed.query,
                CalendarRouteDependencies(
                    calendar_system=calendar_system,
                    scope_owner=self._account_owner,
                    calendar_sync=calendar_sync,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    auth_scope_owner=self._auth_scope_owner,
                    read_json=self.read_json,
                ),
            )
            if self.send_route_result(calendar_route):
                return
            production_route = handle_production_get(
                parsed.path,
                parsed.query,
                ProductionRouteDependencies(
                    production=production,
                    crypto=None,
                    vector_store=vector_store,
                    read_json=self.read_json,
                    auth_scope_owner=self._auth_scope_owner,
                    scope_owner=self._account_owner,
                    first=first,
                    parse_qs_param=first,
                    parse_int=parse_int,
                ),
            )
            if self.send_route_result(production_route):
                return
            research_route = handle_research_get(
                parsed.path,
                parsed.query,
                ResearchRouteDependencies(
                    research_engine=research_engine,
                    research_lifecycle=research_lifecycle,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    auth_scope_owner=self._auth_scope_owner,
                ),
            )
            if self.send_route_result(research_route):
                return
            integrations_route = handle_integrations_get(
                parsed.path,
                parsed.query,
                IntegrationsRouteDependencies(
                    integrations=integrations,
                    scope_owner=self._auth_scope_owner,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    read_json=self.read_json,
                ),
            )
            if self.send_route_result(integrations_route):
                return
            personal_os_route = handle_personal_os_get(
                parsed.path,
                parsed.query,
                PersonalOSRouteDependencies(
                    personal_os=personal_os,
                    read_json=self.read_json,
                    auth_scope_owner=self._auth_scope_owner,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    first=first,
                    parse_int=parse_int,
                ),
            )
            if self.send_route_result(personal_os_route):
                return
            if parsed.path == "/api/models":
                self.send_json({"providers": gateway.specs()})
                return
            if parsed.path == "/api/model-policy":
                self.send_json(gateway.policies())
                return
            if parsed.path == "/api/settings/runtime":
                self.send_json(runtime_settings_snapshot())
                return
            if parsed.path == "/api/agent-runs":
                params = parse_qs(parsed.query, keep_blank_values=True)
                project = first(params, "project")
                if not project or not project.strip():
                    self.send_json(
                        {"error": "project is required."}, status=HTTPStatus.BAD_REQUEST
                    )
                    return
                project = project.strip()
                limit = max(1, min(parse_int(first(params, "limit"), default=20), 100))
                offset = max(0, parse_int(first(params, "offset"), default=0))
                enforced = auth_enforcement_enabled()
                owner = self._auth_scope_owner() if enforced else None
                if enforced and (
                    not owner or not store.agent_run_project_is_owned(project, owner)
                ):
                    self.send_json(
                        {"error": "Project not found."}, status=HTTPStatus.NOT_FOUND
                    )
                    return
                runs = store.list_agent_runs(
                    limit=limit,
                    project=project,
                    owner=owner,
                    offset=offset,
                )
                self.send_json(
                    {
                        "runs": runs,
                        "pagination": {
                            "limit": limit,
                            "offset": offset,
                            "total": store.count_agent_runs(project, owner=owner),
                        },
                    }
                )
                return
            if parsed.path.startswith("/api/research/sessions/"):
                research_owner = (
                    self._auth_scope_owner() if auth_enforcement_enabled() else None
                )
                suffix = unquote(
                    parsed.path.removeprefix("/api/research/sessions/")
                ).strip("/")
                if suffix.endswith("/report"):
                    session_id = suffix.removesuffix("/report").strip("/")
                    session = research_lifecycle.get(session_id, owner=research_owner)
                    if session is None:
                        self.send_json(
                            {"error": "Research session not found."},
                            status=HTTPStatus.NOT_FOUND,
                        )
                    else:
                        self.send_json(
                            {
                                "session_id": session_id,
                                "project": session["project"],
                                "query": session["query"],
                                "status": session["status"],
                                "title": f"Research report: {session['query']}",
                                "report": session.get("report", ""),
                                "sources": session.get("sources", []),
                                "result": session.get("result", {}),
                                "created_at": session["created_at"],
                                "completed_at": session["completed_at"],
                            }
                        )
                    return
                if suffix.endswith("/stream"):
                    session_id = suffix.removesuffix("/stream").strip("/")
                    params = parse_qs(parsed.query)
                    # ``stream_events`` is a generator: its initial session
                    # lookup does not run until iteration. Check here so an
                    # unknown id receives a normal HTTP 404 before SSE headers
                    # are committed. A session can still be deleted after
                    # this check, so translate that race into a terminal SSE
                    # error rather than logging it as an unhandled producer
                    # failure.
                    if research_lifecycle.get(session_id, owner=research_owner) is None:
                        self.send_json(
                            {"error": "Research session not found."},
                            status=HTTPStatus.NOT_FOUND,
                        )
                        return

                    def stream_events():
                        try:
                            yield from research_lifecycle.stream_events(
                                session_id,
                                after_id=parse_int(
                                    first(params, "after_id"), default=0
                                ),
                                timeout_seconds=parse_int(
                                    first(params, "timeout"), default=120
                                ),
                            )
                        except KeyError:
                            yield {
                                "type": "error",
                                "error": "Research session not found.",
                                "done": True,
                            }

                    try:
                        self.send_event_stream(stream_events())
                    except KeyError:
                        self.send_json(
                            {"error": "Research session not found."},
                            status=HTTPStatus.NOT_FOUND,
                        )
                    return
                if suffix.endswith("/source-graph"):
                    session_id = suffix.removesuffix("/source-graph").strip("/")
                    try:
                        if (
                            research_lifecycle.get(session_id, owner=research_owner)
                            is None
                        ):
                            raise KeyError(session_id)
                        self.send_json(research_lifecycle.source_graph(session_id))
                    except KeyError:
                        self.send_json(
                            {"error": "Research session not found."},
                            status=HTTPStatus.NOT_FOUND,
                        )
                    return
                if suffix.endswith("/source-notes"):
                    session_id = suffix.removesuffix("/source-notes").strip("/")
                    params = parse_qs(parsed.query)
                    project = first(params, "project") or "default"
                    try:
                        if (
                            research_lifecycle.get(session_id, owner=research_owner)
                            is None
                        ):
                            raise KeyError(session_id)
                        self.send_json(
                            {
                                "notes": research_lifecycle.source_notes(
                                    session_id, project=project
                                )
                            }
                        )
                    except KeyError:
                        self.send_json(
                            {"error": "Research session not found."},
                            status=HTTPStatus.NOT_FOUND,
                        )
                    return
                if suffix.endswith("/checkpoints"):
                    session_id = suffix.removesuffix("/checkpoints").strip("/")
                    params = parse_qs(parsed.query)
                    if research_lifecycle.get(session_id, owner=research_owner) is None:
                        self.send_json(
                            {"error": "Research session not found."},
                            status=HTTPStatus.NOT_FOUND,
                        )
                        return
                    self.send_json(
                        {
                            "checkpoints": research_lifecycle.checkpoints(
                                session_id,
                                after_id=parse_int(
                                    first(params, "after_id"), default=0
                                ),
                            )
                        }
                    )
                    return
                session = research_lifecycle.get(suffix, owner=research_owner)
                if session is None:
                    self.send_json(
                        {"error": "Research session not found."},
                        status=HTTPStatus.NOT_FOUND,
                    )
                else:
                    self.send_json({"session": session})
                return
            if parsed.path == "/api/local-ai/jobs":
                params = parse_qs(parsed.query)
                public_project = first(params, "project") or "default"
                project = account_space(public_project, self._account_owner())
                status = first(params, "status") or ""
                limit = parse_int(first(params, "limit"), default=25)
                jobs = local_ai.model_jobs(project=project, status=status, limit=limit)
                self.send_json({"jobs": public_payload(jobs, project, public_project)})
                return
            if parsed.path.startswith("/api/local-ai/jobs/"):
                job_id = unquote(
                    parsed.path.removeprefix("/api/local-ai/jobs/")
                ).strip()
                params = parse_qs(parsed.query)
                public_project = first(params, "project") or "default"
                project = account_space(public_project, self._account_owner())
                job = local_ai.model_job(job_id, project=project)
                if job is None:
                    self.send_json(
                        {"error": "Model job not found."}, status=HTTPStatus.NOT_FOUND
                    )
                    return
                self.send_json({"job": public_payload(job, project, public_project)})
                return
            if parsed.path == "/api/local-ai/status":
                self.send_json(local_ai.status())
                return
            if parsed.path == "/api/local-ai/smooth-runtime":
                params = parse_qs(parsed.query)
                task = first(params, "task") or "chat"
                target_ram = first(params, "target_ram_gb")
                quantization_mode = first(params, "quantization_mode") or "auto"
                try:
                    target_ram_gb = float(target_ram) if target_ram else None
                except (TypeError, ValueError):
                    self.send_json(
                        {"error": "target_ram_gb must be a number."},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                if target_ram_gb is not None and (
                    not isfinite(target_ram_gb) or target_ram_gb <= 0
                ):
                    self.send_json(
                        {"error": "target_ram_gb must be a finite positive number."},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                self.send_json(
                    local_ai.smooth_runtime_plan(
                        task=task,
                        target_ram_gb=target_ram_gb,
                        quantization_mode=quantization_mode,
                    )
                )
                return
            if parsed.path == "/api/local-ai/models":
                self.send_json({"models": local_ai.models()})
                return
            if parsed.path == "/api/local-ai/benchmarks":
                params = parse_qs(parsed.query)
                model_id = first(params, "model_id") or ""
                limit = parse_int(first(params, "limit"), default=50)
                try:
                    benchmarks = local_ai.benchmark_history(
                        model_id=model_id, limit=limit
                    )
                except (TypeError, ValueError) as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"benchmarks": benchmarks})
                return
            if parsed.path == "/api/local-ai/hardware":
                self.send_json(local_ai.detect_hardware())
                return
            if parsed.path == "/api/local-ai/adapters":
                self.send_json({"adapters": local_ai.adapters()})
                return
            if parsed.path == "/api/local-ai/marketplace":
                self.send_json({"models": local_ai.marketplace()})
                return

            # ---- Editor document + draft GET routes ----
            document_processing_route = handle_document_processing_get(
                parsed.path,
                DocumentProcessingGetDependencies(
                    processing=document_processing,
                    auth_scope_owner=self._auth_scope_owner,
                ),
                parsed.query,
            )
            if self.send_route_result(document_processing_route):
                return
            document_route = handle_document_get(
                parsed.path, parsed.query, document_route_dependencies(self)
            )
            if self.send_route_result(document_route):
                return

            # ---- Model-ops lifecycle/diagnostics GET routes ----
            if parsed.path.startswith("/api/local-ai/models/") and parsed.path.endswith(
                "/diagnostics"
            ):
                model_id = unquote(
                    parsed.path.removeprefix("/api/local-ai/models/").removesuffix(
                        "/diagnostics"
                    )
                ).strip()
                try:
                    self.send_json(
                        {"diagnostics": local_ai.get_model_diagnostics(model_id)}
                    )
                except KeyError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            if parsed.path.startswith("/api/local-ai/models/") and parsed.path.endswith(
                "/hardware-fit"
            ):
                model_id = unquote(
                    parsed.path.removeprefix("/api/local-ai/models/").removesuffix(
                        "/hardware-fit"
                    )
                ).strip()
                try:
                    self.send_json(local_ai.hardware_fit_for_model(model_id))
                except KeyError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            if parsed.path.startswith("/api/local-ai/models/") and parsed.path.endswith(
                "/probe"
            ):
                model_id = unquote(
                    parsed.path.removeprefix("/api/local-ai/models/").removesuffix(
                        "/probe"
                    )
                ).strip()
                try:
                    self.send_json(local_ai.probe_model(model_id))
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return

            self.serve_static(parsed.path)

        def do_POST(self) -> None:
            parsed = self._admit_request("POST")
            if parsed is None:
                return
            core_route = handle_core_post(
                parsed.path,
                core_route_dependencies(self.read_json, self._auth_scope_owner()),
            )
            if self.send_route_result(core_route):
                return
            agent_route = handle_agents_post(
                parsed.path, agent_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(agent_route):
                return
            workspace_route = handle_workspace_post(
                parsed.path, workspace_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(workspace_route):
                return
            assistant_route = handle_assistant_post(
                parsed.path, assistant_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(assistant_route):
                return
            twin_route = handle_twin_post(
                parsed.path, twin_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(twin_route):
                return
            semantic_route = handle_semantic_post(
                parsed.path, semantic_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(semantic_route):
                return
            vault_route = handle_vault_post(
                parsed.path, vault_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(vault_route):
                return
            knowledge_route = handle_knowledge_post(
                parsed.path, knowledge_route_dependencies(self)
            )
            if self.send_route_result(knowledge_route):
                return
            finetune_route = handle_finetune_post(
                parsed.path, finetune_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(finetune_route):
                return
            scraper_route = handle_scraper_post(
                parsed.path, scraper_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(scraper_route):
                return
            draft_route = handle_draft_post(parsed.path, draft_route_dependencies(self))
            if self.send_route_result(draft_route):
                return
            media_route = handle_media_post(parsed.path, media_route_dependencies(self))
            if isinstance(media_route, ResponseAlreadySent):
                return
            if self.send_route_result(media_route):
                return
            workflow_route = handle_workflows_post(
                parsed.path, workflow_route_dependencies(self)
            )
            if self.send_route_result(workflow_route):
                return
            auth_route = handle_auth_post(parsed.path, auth_route_dependencies(self))
            if self.send_route_result(auth_route):
                return
            developer_route = handle_developer_post(
                parsed.path,
                developer_route_dependencies(self.read_json),
            )
            if self.send_route_result(developer_route):
                return
            fact_provenance_route = handle_fact_provenance_post(
                parsed.path,
                fact_provenance_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(fact_provenance_route):
                return
            legacy_attribution_route = handle_legacy_attribution_post(
                parsed.path,
                legacy_attribution_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(legacy_attribution_route):
                return
            security_route = handle_security_post(
                parsed.path,
                security_route_dependencies(
                    self.read_json, approver=self._account_owner
                ),
            )
            if self.send_route_result(security_route):
                return
            if parsed.path in {"/api/chat", "/api/chat/stream"}:
                disconnect = _RequestDisconnectWatcher(self.connection)
                try:
                    chat_route = handle_chat_post(
                        parsed.path,
                        chat_route_dependencies(
                            self.read_json,
                            disconnect.cancellation_signal,
                            disconnect,
                            self._account_owner,
                        ),
                    )
                    if isinstance(chat_route, StreamRouteResult):
                        self.send_event_stream(chat_route.events)
                        return
                    if self.send_route_result(chat_route):
                        return
                except (InterruptedError, ExecutionCancelled):
                    if not disconnect.cancelled():
                        raise
                    return  # the client left; there is no one to answer
                finally:
                    disconnect.close()
            else:
                chat_route = handle_chat_post(
                    parsed.path,
                    chat_route_dependencies(
                        self.read_json, auth_scope_owner=self._account_owner
                    ),
                )
                if isinstance(chat_route, StreamRouteResult):
                    self.send_event_stream(chat_route.events)
                    return
                if self.send_route_result(chat_route):
                    return
            identity_route = handle_identity_post(
                parsed.path, identity_route_dependencies(self)
            )
            if self.send_route_result(identity_route):
                return
            worker_route = handle_worker_post(
                parsed.path, worker_route_dependencies(self.read_json)
            )
            if self.send_route_result(worker_route):
                return
            vector_route = handle_vector_post(
                parsed.path,
                vector_route_dependencies(self.read_json, self._auth_scope_owner),
            )
            if self.send_route_result(vector_route):
                return
            advanced_rag_route = handle_advanced_rag_post(
                parsed.path,
                advanced_rag_route_dependencies(self.read_json, self._auth_scope_owner),
            )
            if self.send_route_result(advanced_rag_route):
                return
            if parsed.path in {
                "/v1/brio",
                "/v1/systemone",
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/messages",
            }:
                disconnect = _RequestDisconnectWatcher(self.connection)
                try:
                    inference_route = handle_inference_post(
                        parsed.path,
                        inference_route_dependencies(
                            self.read_json,
                            disconnect.cancellation_signal,
                            self.headers.get("anthropic-version"),
                            disconnect,
                        ),
                    )
                    if inference_route is not None:
                        if isinstance(inference_route, StreamRouteResult):
                            self.send_event_stream(
                                inference_route.events, headers=inference_route.headers
                            )
                        else:
                            self.send_json(
                                inference_route.payload,
                                status=inference_route.status,
                                headers=inference_route.headers,
                            )
                        return
                finally:
                    disconnect.close()
            else:
                inference_route = handle_inference_post(
                    parsed.path,
                    inference_route_dependencies(self.read_json),
                )
                if inference_route is not None:
                    self.send_json(
                        inference_route.payload,
                        status=inference_route.status,
                        headers=inference_route.headers,
                    )
                    return
            ultra_model_route = handle_ultra_model_post(
                parsed.path,
                ultra_model_route_dependencies(self.read_json, self._account_owner),
            )
            if self.send_route_result(ultra_model_route):
                return
            adaptive_engine_route = handle_adaptive_engine_post(
                parsed.path,
                adaptive_engine_route_dependencies(self.read_json, self._account_owner),
            )
            if self.send_route_result(adaptive_engine_route):
                return
            contacts_route = handle_contacts_post(
                parsed.path,
                contacts_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(contacts_route):
                return
            backup_route = handle_backup_post(
                parsed.path, backup_route_dependencies(self.read_json)
            )
            if self.send_route_result(backup_route):
                return
            model_cookbook_route = handle_model_cookbook_post(
                parsed.path, model_cookbook_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(model_cookbook_route):
                return
            model_serve_route = handle_model_serve_post(
                parsed.path,
                model_serve_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(model_serve_route):
                return
            voice_conversation_route = handle_voice_conversation_post(
                parsed.path,
                voice_conversation_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(voice_conversation_route):
                return

            advanced_route = handle_advanced_post(
                parsed.path,
                advanced_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(advanced_route):
                return

            document_processing_route = handle_document_processing_post(
                parsed.path,
                document_processing_route_dependencies(
                    self.read_json, self._payload_owner
                ),
            )
            if self.send_route_result(document_processing_route):
                return
            if parsed.path == "/api/runtime-tools/browser-test":
                from ..tools.browser import BrowserRuntime, BrowserRuntimeError

                payload = self.read_json()
                url = str(payload.get("url", "")).strip()
                approved = parse_bool(payload.get("approved_external"), default=False)
                try:
                    result = BrowserRuntime(store.data_dir).run(url, approved=approved)
                except (BrowserRuntimeError, PermissionError) as exc:
                    self.send_json(
                        {
                            "error": public_error_text(
                                exc,
                                "The browser test could not be completed.",
                                keep=(BrowserRuntimeError, PermissionError),
                            )
                        },
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                store.add_audit_event(
                    AuditEvent(
                        actor="web-workbench",
                        action="runtime_tools.browser_test",
                        resource="browser:playwright",
                        project=str(payload.get("project", "default")).strip()
                        or "default",
                        metadata={
                            "url": url,
                            "approved_external": approved,
                            "artifact": result.get("artifact", ""),
                        },
                    )
                )
                self.send_json(result, status=HTTPStatus.CREATED)
                return
            image_studio_route = handle_image_studio_post(
                parsed.path,
                image_studio_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(image_studio_route):
                return
            scheduler_route = handle_scheduler_post(
                parsed.path,
                scheduler_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(scheduler_route):
                return
            science_route = handle_science_post(
                parsed.path, science_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(science_route):
                return
            codebase_route = handle_codebase_post(
                parsed.path,
                codebase_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(codebase_route):
                return
            conversation_route = handle_conversation_post(
                parsed.path,
                conversation_route_dependencies(
                    self.read_json,
                    self._query_owner,
                    self._payload_owner,
                    self._account_owner,
                ),
            )
            if self.send_route_result(conversation_route):
                return
            skill_route = handle_skill_post(
                parsed.path,
                SkillRouteDependencies(
                    skills=skills,
                    read_json=self.read_json,
                    scope_owner=self._account_owner,
                ),
            )
            if self.send_route_result(skill_route):
                return
            terminal_route = handle_terminal_post(
                parsed.path,
                terminal_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(terminal_route):
                return
            mcp_runtime_route = handle_mcp_runtime_post(
                parsed.path,
                mcp_runtime_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(mcp_runtime_route):
                return
            tool_runtime_route = handle_tool_runtime_post(
                parsed.path,
                tool_runtime_route_dependencies(self.read_json, self._payload_owner),
            )
            if self.send_route_result(tool_runtime_route):
                return
            compute_route = handle_compute_post(
                parsed.path, compute_route_dependencies(self.read_json)
            )
            if self.send_route_result(compute_route):
                return
            agent_bridge_route = handle_agent_bridge_post(
                parsed.path,
                agent_bridge_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(agent_bridge_route):
                return
            communication_route = handle_communication_post(
                parsed.path,
                CommunicationRouteDependencies(
                    communication=communication,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    read_json=self.read_json,
                ),
            )
            if self.send_route_result(communication_route):
                return
            enterprise_route = handle_enterprise_post(
                parsed.path,
                EnterpriseRouteDependencies(
                    enterprise=enterprise,
                    enterprise_identity=enterprise_identity,
                    auth=auth,
                    read_json=self.read_json,
                    auth_scope_owner=self._auth_scope_owner,
                    bearer_token=lambda: "",
                    first=first,
                    parse_qs_param=first,
                ),
            )
            if self.send_route_result(enterprise_route):
                return
            calendar_route = handle_calendar_post(
                parsed.path,
                CalendarRouteDependencies(
                    calendar_system=calendar_system,
                    scope_owner=self._account_owner,
                    calendar_sync=calendar_sync,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    auth_scope_owner=self._auth_scope_owner,
                    read_json=self.read_json,
                    integration_hub=integrations,
                    scheduler=scheduler,
                ),
            )
            if self.send_route_result(calendar_route):
                return
            production_route = handle_production_post(
                parsed.path,
                ProductionRouteDependencies(
                    production=production,
                    crypto=None,
                    vector_store=vector_store,
                    read_json=self.read_json,
                    auth_scope_owner=self._auth_scope_owner,
                    scope_owner=self._account_owner,
                    first=first,
                    parse_qs_param=first,
                    parse_int=parse_int,
                ),
            )
            if self.send_route_result(production_route):
                return
            integrations_post_route = handle_integrations_post(
                parsed.path,
                IntegrationsRouteDependencies(
                    integrations=integrations,
                    scope_owner=self._auth_scope_owner,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    read_json=self.read_json,
                ),
            )
            if self.send_route_result(integrations_post_route):
                return
            personal_os_post_route = handle_personal_os_post(
                parsed.path,
                PersonalOSRouteDependencies(
                    personal_os=personal_os,
                    read_json=self.read_json,
                    auth_scope_owner=self._auth_scope_owner,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    first=first,
                    parse_int=parse_int,
                ),
            )
            if self.send_route_result(personal_os_post_route):
                return
            if parsed.path == "/api/settings/runtime":
                payload = self.read_json()
                try:
                    settings = gateway.apply_runtime_settings(
                        payload.get("settings")
                        if isinstance(payload.get("settings"), dict)
                        else payload
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"settings": settings})
                return
            if parsed.path == "/api/research/run":
                payload = self.read_json()
                query = str(payload.get("query", "")).strip()
                if not query:
                    self.send_json(
                        {"error": "query is required."}, status=HTTPStatus.BAD_REQUEST
                    )
                    return
                project = str(payload.get("project", "default")).strip() or "default"
                if self._refuse_foreign_workspace(project):
                    return
                try:
                    result = research_engine.run(
                        query,
                        project=project,
                        max_iterations=parse_int(
                            str(payload.get("max_iterations", "3")), default=3
                        ),
                        provider=str(payload.get("provider", "auto")).strip() or "auto",
                        model=str(payload.get("model", "")).strip() or None,
                        allow_external=parse_bool(
                            payload.get("allow_external"), default=False
                        ),
                    )
                except (ProviderConfigurationError, ValueError) as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json(result)
                return
            if parsed.path == "/api/research/sessions":
                payload = self.read_json()
                project = str(payload.get("project", "default")).strip() or "default"
                research_owner = (
                    self._auth_scope_owner() if auth_enforcement_enabled() else "local"
                )
                if self._refuse_foreign_workspace(project):
                    return
                try:
                    session = research_lifecycle.create(
                        str(payload.get("query", "")),
                        project=project,
                        max_iterations=parse_int(
                            str(payload.get("max_iterations", "3")), default=3
                        ),
                        allow_external=parse_bool(
                            payload.get("allow_external"), default=False
                        ),
                        provider=str(payload.get("provider", "auto")).strip() or "auto",
                        model=str(payload.get("model", "")).strip(),
                        max_attempts=parse_int(
                            str(payload.get("max_attempts", "3")), default=3
                        ),
                        owner=research_owner,
                    )
                    job = worker_runtime.enqueue(
                        "research.run",
                        {
                            "session_id": session["id"],
                            "query": session["query"],
                            "max_iterations": session["max_iterations"],
                            "allow_external": session["allow_external"],
                            "provider": session["provider"],
                            "model": session["model"],
                        },
                        project=project,
                        priority=80,
                        max_attempts=session["max_attempts"],
                    )
                    session = research_lifecycle.attach_job(session["id"], job["id"])

                except (KeyError, ValueError) as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json(
                    {"session": session, "job": job}, status=HTTPStatus.ACCEPTED
                )
                return
            if parsed.path.startswith("/api/research/sessions/"):
                payload = self.read_json()
                suffix = unquote(
                    parsed.path.removeprefix("/api/research/sessions/")
                ).strip("/")
                note_parts = suffix.split("/")
                if len(note_parts) >= 3 and note_parts[1] == "source-notes":
                    session_id = note_parts[0]
                    source_key = "/".join(note_parts[2:])
                    project = (
                        str(payload.get("project", "default")).strip() or "default"
                    )
                    research_owner = (
                        self._auth_scope_owner() if auth_enforcement_enabled() else None
                    )
                    try:
                        if (
                            research_lifecycle.get(session_id, owner=research_owner)
                            is None
                        ):
                            raise KeyError(session_id)
                        note = research_lifecycle.save_source_note(
                            session_id,
                            source_key,
                            str(payload.get("content", "")),
                            project=project,
                            owner=research_owner,
                        )
                    except KeyError:
                        self.send_json(
                            {"error": "Research session not found."},
                            status=HTTPStatus.NOT_FOUND,
                        )
                        return
                    except ValueError as exc:
                        self.send_json(
                            {"error": str(exc)}, status=HTTPStatus.BAD_REQUEST
                        )
                        return
                    self.send_json({"note": note})
                    return
                action = suffix.rsplit("/", 1)[-1] if "/" in suffix else ""
                session_id = suffix.rsplit("/", 1)[0] if action else suffix
                research_owner = (
                    self._auth_scope_owner() if auth_enforcement_enabled() else None
                )
                if research_lifecycle.get(session_id, owner=research_owner) is None:
                    self.send_json(
                        {"error": "Research session not found."},
                        status=HTTPStatus.NOT_FOUND,
                    )
                    return
                try:
                    if action == "cancel":
                        session = research_lifecycle.cancel(
                            session_id, owner=research_owner
                        )
                    elif action == "archive":
                        session = research_lifecycle.archive(
                            session_id,
                            archived=parse_bool(payload.get("archived"), default=True),
                            owner=research_owner,
                        )
                    elif action == "delete":
                        self.send_json(
                            research_lifecycle.delete(session_id, owner=research_owner)
                        )
                        return
                    elif action in {"retry", "branch"}:
                        session = (
                            research_lifecycle.retry(session_id, owner=research_owner)
                            if action == "retry"
                            else research_lifecycle.branch(
                                session_id,
                                query=str(payload.get("query", "")).strip(),
                                label=str(payload.get("label", "")).strip(),
                                owner=research_owner,
                            )
                        )
                        job = worker_runtime.enqueue(
                            "research.run",
                            {
                                "session_id": session["id"],
                                "query": session["query"],
                                "max_iterations": session["max_iterations"],
                                "allow_external": session["allow_external"],
                                "provider": session["provider"],
                                "model": session["model"],
                            },
                            project=session["project"],
                            priority=80,
                            max_attempts=session["max_attempts"],
                        )
                        session = research_lifecycle.attach_job(
                            session["id"], job["id"]
                        )

                    else:
                        self.send_json(
                            {"error": "Unknown research session action."},
                            status=HTTPStatus.NOT_FOUND,
                        )
                        return
                except KeyError:
                    self.send_json(
                        {"error": "Research session not found."},
                        status=HTTPStatus.NOT_FOUND,
                    )
                    return
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"session": session}, status=HTTPStatus.ACCEPTED)
                return
            if parsed.path == "/api/models/discover":
                discovered = gateway.discover_models()
                self.send_json({"discovered": discovered})
                return
            if parsed.path == "/api/local-ai/models/register":
                payload = self.read_json()
                # This dispatch is reached before the one in local_ai_routes,
                # which validates a different field set, so the validation that
                # actually runs is the one written here. An empty body used to
                # store a nameless model, which nothing can refer to again.
                #
                # Only the name is required. Registering metadata with neither a
                # local_path nor a source_url is a supported flow -- the
                # Marketplace & runtime form offers exactly that, and the
                # React-to-Python smoke asserts the stored record has neither --
                # so requiring a source here would remove a working capability.
                name = str(payload.get("name", "")).strip()
                source_url = str(payload.get("source_url", "")).strip()
                local_path = str(payload.get("local_path", "")).strip()
                if not name:
                    self.send_json(
                        {"error": "name is required."}, status=HTTPStatus.BAD_REQUEST
                    )
                    return
                model = local_ai.register_model(
                    name=name,
                    provider=str(payload.get("provider", "local")).strip() or "local",
                    source_url=source_url,
                    local_path=local_path,
                    metadata=payload.get("metadata")
                    if isinstance(payload.get("metadata"), dict)
                    else {},
                )
                self.send_json({"model": model}, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/local-ai/models/download":
                payload = self.read_json()
                try:
                    model = local_ai.download_model(
                        str(payload.get("model_id", "")).strip(),
                        allow_network=parse_bool(
                            payload.get("allow_network"), default=False
                        ),
                    )
                except (ValueError, ModelDownloadError) as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"model": model}, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/local-ai/ollama/pull":
                payload = self.read_json()
                try:
                    result = local_ai.pull_ollama_model(
                        str(payload.get("model", "")).strip(),
                        allow_network=parse_bool(
                            payload.get("allow_network"), default=False
                        ),
                        project=str(payload.get("project", "default")).strip()
                        or "default",
                    )
                except ModelDownloadError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json(result, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/local-ai/models/setup-chat":
                payload = self.read_json()
                try:
                    result = local_ai.setup_chat_model(
                        model_name=str(payload.get("model", "")).strip(),
                        allow_network=parse_bool(
                            payload.get("allow_network"), default=False
                        ),
                        project=str(payload.get("project", "default")).strip()
                        or "default",
                    )
                except ModelDownloadError as exc:
                    self.send_json(
                        {
                            "error": str(exc),
                            "tool_status": local_ai.model_tool_status(),
                        },
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                self.send_json(result, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/local-ai/models/setup-chat/job":
                payload = self.read_json()
                job = local_ai.create_setup_chat_job(
                    model_name=str(payload.get("model", "")).strip(),
                    allow_network=parse_bool(
                        payload.get("allow_network"), default=False
                    ),
                    project=account_space(
                        str(payload.get("project", "default")).strip() or "default",
                        self._account_owner(),
                    ),
                    task="chat",
                )
                public_project = (
                    str(payload.get("project", "default")).strip() or "default"
                )
                job_project = account_space(public_project, self._account_owner())
                self.send_json(
                    {"job": public_payload(job, job_project, public_project)},
                    status=HTTPStatus.ACCEPTED,
                )
                return
            if parsed.path == "/api/local-ai/models/setup/job":
                payload = self.read_json()
                task = str(payload.get("task", "chat")).strip().lower() or "chat"
                if task not in {
                    "chat",
                    "reasoning",
                    "research",
                    "code",
                    "speed",
                    "vision",
                }:
                    self.send_json(
                        {"error": "Unsupported model setup task."},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                job = local_ai.create_setup_chat_job(
                    model_name=str(payload.get("model", "")).strip(),
                    allow_network=parse_bool(
                        payload.get("allow_network"), default=False
                    ),
                    project=account_space(
                        str(payload.get("project", "default")).strip() or "default",
                        self._account_owner(),
                    ),
                    task=task,
                )
                public_project = (
                    str(payload.get("project", "default")).strip() or "default"
                )
                job_project = account_space(public_project, self._account_owner())
                self.send_json(
                    {"job": public_payload(job, job_project, public_project)},
                    status=HTTPStatus.ACCEPTED,
                )
                return
            if parsed.path == "/api/local-ai/jobs/cancel":
                payload = self.read_json()
                try:
                    public_project = (
                        str(payload.get("project", "default")).strip() or "default"
                    )
                    project = account_space(public_project, self._account_owner())
                    job = local_ai.cancel_model_job(
                        str(payload.get("job_id", "")).strip(), project=project
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"job": public_payload(job, project, public_project)})
                return
            if parsed.path == "/api/local-ai/llamacpp/register":
                payload = self.read_json()
                try:
                    result = local_ai.register_llamacpp_model(
                        local_path=str(payload.get("local_path", "")).strip(),
                        name=str(payload.get("name", "")).strip(),
                        project=str(payload.get("project", "default")).strip()
                        or "default",
                    )
                except ValueError as exc:
                    self.send_json(
                        {
                            "error": str(exc),
                            "tool_status": local_ai.model_tool_status(),
                        },
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                self.send_json(result, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/local-ai/models/quantize":
                payload = self.read_json()
                try:
                    quantization = local_ai.add_quantization(
                        str(payload.get("model_id", "")).strip(),
                        method=str(payload.get("method", "static")).strip() or "static",
                        bits=parse_int(str(payload.get("bits", "4")), default=4),
                        format=str(payload.get("format", "gguf")).strip() or "gguf",
                        metadata=payload.get("metadata")
                        if isinstance(payload.get("metadata"), dict)
                        else {},
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json(
                    {"quantization": quantization}, status=HTTPStatus.CREATED
                )
                return
            if parsed.path == "/api/local-ai/models/auto-quantize":
                payload = self.read_json()
                try:
                    result = local_ai.auto_quantize(
                        str(payload.get("model_id", "")).strip(),
                        task=str(payload.get("task", "chat")).strip() or "chat",
                        target_ram_gb=finite_float(
                            payload["target_ram_gb"], "target_ram_gb"
                        )
                        if payload.get("target_ram_gb") not in {None, ""}
                        else None,
                        quantization_mode=str(
                            payload.get("quantization_mode", "auto")
                        ).strip()
                        or "auto",
                        parameter_count_b=finite_float(
                            payload["parameter_count_b"], "parameter_count_b"
                        )
                        if payload.get("parameter_count_b") not in {None, ""}
                        else None,
                    )
                except (TypeError, ValueError, KeyError) as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json(result, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/local-ai/models/delete":
                payload = self.read_json()
                try:
                    result = local_ai.delete_model(
                        str(payload.get("model_id", "")).strip(),
                        delete_file=parse_bool(
                            payload.get("delete_file"), default=False
                        ),
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json(result)
                return
            if parsed.path == "/api/local-ai/benchmark":
                payload = self.read_json()
                try:
                    benchmark = local_ai.benchmark(
                        str(payload.get("model_id", "")).strip(),
                        prompt=str(payload.get("prompt", "Hello OpenAgent")),
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"benchmark": benchmark}, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/local-ai/cluster-plan":
                payload = self.read_json()
                try:
                    plan = local_ai.plan_cluster(
                        name=str(payload.get("name", "Local cluster")).strip()
                        or "Local cluster",
                        model_id=str(payload.get("model_id", "")).strip(),
                        nodes=parse_int(str(payload.get("nodes", "1")), default=1),
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"cluster": plan}, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/enterprise/users":
                payload = self.read_json()
                try:
                    user = enterprise.upsert_user(
                        email=str(payload.get("email", "")).strip(),
                        name=str(payload.get("name", "")).strip(),
                        status=str(payload.get("status", "active")).strip() or "active",
                        metadata=payload.get("metadata")
                        if isinstance(payload.get("metadata"), dict)
                        else {},
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"user": user}, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/enterprise/roles":
                payload = self.read_json()
                try:
                    role = enterprise.upsert_role(
                        role_id=str(payload.get("role_id", "")).strip(),
                        name=str(payload.get("name", "")).strip(),
                        description=str(payload.get("description", "")),
                        permissions=[
                            str(item) for item in payload.get("permissions", [])
                        ]
                        if isinstance(payload.get("permissions"), list)
                        else [],
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"role": role}, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/enterprise/workspaces":
                payload = self.read_json()
                try:
                    enterprise_workspace = enterprise.create_workspace(
                        name=str(payload.get("name", "")).strip(),
                        owner_user_id=str(payload.get("owner_user_id", "")).strip(),
                        metadata=payload.get("metadata")
                        if isinstance(payload.get("metadata"), dict)
                        else {},
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json(
                    {"workspace": enterprise_workspace}, status=HTTPStatus.CREATED
                )
                return
            if parsed.path == "/api/enterprise/workspace/members":
                payload = self.read_json()
                if self.send_route_result(
                    workspace_refusal(
                        enterprise,
                        self._auth_scope_owner(),
                        str(payload.get("workspace_id", "")).strip(),
                        "user.manage",
                        grants_role=str(payload.get("role_id", "member")).strip()
                        or "member",
                    )
                ):
                    return
                try:
                    member = enterprise.add_member(
                        workspace_id=str(payload.get("workspace_id", "")).strip(),
                        user_id=str(payload.get("user_id", "")).strip(),
                        role_id=str(payload.get("role_id", "member")).strip()
                        or "member",
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"member": member}, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/enterprise/org-memory":
                payload = self.read_json()
                if self.send_route_result(
                    workspace_refusal(
                        enterprise,
                        self._auth_scope_owner(),
                        str(payload.get("workspace_id", "")).strip(),
                        "workspace.write",
                    )
                ):
                    return
                try:
                    memory = enterprise.add_org_memory(
                        workspace_id=str(payload.get("workspace_id", "")).strip(),
                        title=str(payload.get("title", "")).strip(),
                        content=str(payload.get("content", "")).strip(),
                        metadata=payload.get("metadata")
                        if isinstance(payload.get("metadata"), dict)
                        else {},
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"memory": memory}, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/enterprise/policies":
                payload = self.read_json()
                try:
                    policy = enterprise.upsert_policy(
                        name=str(payload.get("name", "")).strip(),
                        description=str(payload.get("description", "")),
                        rules=[
                            rule
                            for rule in payload.get("rules", [])
                            if isinstance(rule, dict)
                        ]
                        if isinstance(payload.get("rules"), list)
                        else [],
                        enforcement=str(payload.get("enforcement", "enforce")).strip()
                        or "enforce",
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"policy": policy}, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/enterprise/sso":
                payload = self.read_json()
                try:
                    config = enterprise.configure_sso(
                        provider=str(payload.get("provider", "")).strip(),
                        issuer=str(payload.get("issuer", "")).strip(),
                        client_id=str(payload.get("client_id", "")).strip(),
                        enabled=parse_bool(payload.get("enabled"), default=True),
                        metadata=payload.get("metadata")
                        if isinstance(payload.get("metadata"), dict)
                        else {},
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"config": config}, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/enterprise/backups":
                backup = enterprise.create_backup()
                self.send_json({"backup": backup}, status=HTTPStatus.CREATED)
                return
            if parsed.path == "/api/enterprise/disaster-recovery":
                payload = self.read_json()
                plan = enterprise.create_disaster_recovery_plan(
                    name=str(payload.get("name", "Default DR Plan")).strip()
                    or "Default DR Plan",
                    rpo_minutes=parse_int(
                        str(payload.get("rpo_minutes", "60")), default=60
                    ),
                    rto_minutes=parse_int(
                        str(payload.get("rto_minutes", "240")), default=240
                    ),
                )
                self.send_json({"plan": plan}, status=HTTPStatus.CREATED)
                return
            if parsed.path.startswith("/api/local-ai/models/") and parsed.path.endswith(
                "/dependencies"
            ):
                model_id = unquote(
                    parsed.path.removeprefix("/api/local-ai/models/").removesuffix(
                        "/dependencies"
                    )
                ).strip()
                payload = self.read_json()
                try:
                    result = local_ai.add_model_dependency(
                        model_id,
                        str(payload.get("dependent_kind", "")),
                        str(payload.get("dependent_id", "")),
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"dependency": result}, status=HTTPStatus.CREATED)
                return
            if parsed.path.startswith("/api/local-ai/models/") and parsed.path.endswith(
                "/tools"
            ):
                model_id = unquote(
                    parsed.path.removeprefix("/api/local-ai/models/").removesuffix(
                        "/tools"
                    )
                ).strip()
                payload = self.read_json()
                try:
                    result = local_ai.assign_tool(
                        model_id,
                        str(payload.get("tool_id", "")),
                        enabled=parse_bool(payload.get("enabled"), default=True),
                        config=payload.get("config")
                        if isinstance(payload.get("config"), dict)
                        else {},
                    )
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json({"assignment": result}, status=HTTPStatus.CREATED)
                return

            # ---- Editor document + draft POST routes ----
            document_route = handle_document_post(
                parsed.path, document_route_dependencies(self), parsed.query
            )
            if self.send_route_result(document_route):
                return

            # ---- Model-ops lifecycle POST routes ----
            if parsed.path.startswith("/api/local-ai/models/") and parsed.path.endswith(
                "/transition"
            ):
                model_id = unquote(
                    parsed.path.removeprefix("/api/local-ai/models/").removesuffix(
                        "/transition"
                    )
                ).strip()
                payload = self.read_json()
                try:
                    result = local_ai.transition_model_lifecycle(
                        model_id,
                        str(payload.get("state", "")),
                        reason=str(payload.get("reason", "")),
                        detail=payload.get("detail")
                        if isinstance(payload.get("detail"), dict)
                        else None,
                    )
                except KeyError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                    return
                except ValueError as exc:
                    self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self.send_json(result)
                return
            voice_route = handle_voice_post(
                parsed.path,
                VoiceRouteDependencies(
                    voice=voice,
                    voice_websocket=voice_websocket,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    read_json=self.read_json,
                    read_query_string=lambda: parse_qs(parsed.query),
                ),
            )
            if self.send_route_result(voice_route):
                return

            self.send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)

        def do_PUT(self) -> None:
            parsed = self._admit_request("PUT")
            if parsed is None:
                return
            media_put_route = handle_media_put(
                parsed.path, media_route_dependencies(self)
            )
            if self.send_route_result(media_put_route):
                return
            draft_route = handle_draft_put(parsed.path, draft_route_dependencies(self))
            if self.send_route_result(draft_route):
                return
            workflow_route = handle_workflows_put(
                parsed.path, workflow_route_dependencies(self)
            )
            if self.send_route_result(workflow_route):
                return
            document_route = handle_document_put(
                parsed.path, document_route_dependencies(self)
            )
            if self.send_route_result(document_route):
                return
            knowledge_route = handle_knowledge_put(
                parsed.path, knowledge_route_dependencies(self)
            )
            personal_os_put_route = handle_personal_os_put(
                parsed.path,
                PersonalOSRouteDependencies(
                    personal_os=personal_os,
                    read_json=self.read_json,
                    auth_scope_owner=self._auth_scope_owner,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    first=first,
                    parse_int=parse_int,
                ),
            )
            if self.send_route_result(personal_os_put_route):
                return
            if self.send_route_result(knowledge_route):
                return
            developer_route = handle_developer_put(
                parsed.path,
                developer_route_dependencies(self.read_json),
            )
            if self.send_route_result(developer_route):
                return
            self.send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)

        def do_PATCH(self) -> None:
            parsed = self._admit_request("PATCH")
            if parsed is None:
                return
            contacts_route = handle_contacts_patch(
                parsed.path,
                contacts_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(contacts_route):
                return
            scheduler_route = handle_scheduler_patch(
                parsed.path,
                scheduler_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(scheduler_route):
                return
            conversation_route = handle_conversation_patch(
                parsed.path,
                conversation_route_dependencies(
                    self.read_json,
                    self._query_owner,
                    self._payload_owner,
                    self._account_owner,
                ),
            )
            if self.send_route_result(conversation_route):
                return
            mcp_runtime_route = handle_mcp_runtime_patch(
                parsed.path,
                mcp_runtime_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(mcp_runtime_route):
                return
            document_route = handle_document_patch(
                parsed.path, document_route_dependencies(self)
            )
            if self.send_route_result(document_route):
                return
            calendar_route = handle_calendar_patch(
                parsed.path,
                parsed.query,
                CalendarRouteDependencies(
                    calendar_system=calendar_system,
                    scope_owner=self._account_owner,
                    calendar_sync=calendar_sync,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    auth_scope_owner=self._auth_scope_owner,
                    read_json=self.read_json,
                ),
            )
            if self.send_route_result(calendar_route):
                return
            assistant_route = handle_assistant_patch(
                parsed.path,
                parsed.query,
                assistant_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(assistant_route):
                return
            vault_route = handle_vault_patch(
                parsed.path, vault_route_dependencies(self.read_json, self)
            )
            if self.send_route_result(vault_route):
                return
            self.send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:
            parsed = self._admit_request("DELETE")
            if parsed is None:
                return
            terminal_route = handle_terminal_delete(
                parsed.path,
                parsed.query,
                terminal_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
            )
            if self.send_route_result(terminal_route):
                return
            media_route = handle_media_delete(
                parsed.path, parsed.query, media_route_dependencies(self)
            )
            if self.send_route_result(media_route):
                return
            workspace_route = handle_workspace_delete(
                parsed.path,
                parsed.query,
                workspace_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(workspace_route):
                return
            knowledge_route = handle_knowledge_delete(
                parsed.path,
                parsed.query,
                knowledge_route_dependencies(self),
            )
            if self.send_route_result(knowledge_route):
                return
            semantic_route = handle_semantic_delete(
                parsed.path,
                parsed.query,
                semantic_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(semantic_route):
                return
            draft_route = handle_draft_delete(
                parsed.path, draft_route_dependencies(self)
            )
            if self.send_route_result(draft_route):
                return
            communication_delete_route = handle_communication_delete(
                parsed.path,
                parsed.query,
                CommunicationRouteDependencies(
                    communication=communication,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    read_json=self.read_json,
                ),
            )
            if self.send_route_result(communication_delete_route):
                return
            workflow_route = handle_workflows_delete(
                parsed.path, workflow_route_dependencies(self)
            )
            if self.send_route_result(workflow_route):
                return
            auth_route = handle_auth_delete(parsed.path, auth_route_dependencies(self))
            if self.send_route_result(auth_route):
                return
            identity_route = handle_identity_delete(
                parsed.path, identity_route_dependencies(self)
            )
            if self.send_route_result(identity_route):
                return
            contacts_route = handle_contacts_delete(
                parsed.path,
                contacts_route_dependencies(
                    self.read_json, self._query_owner, self._payload_owner
                ),
                parsed.query,
            )
            if self.send_route_result(contacts_route):
                return
            conversation_route = handle_conversation_delete(
                parsed.path,
                conversation_route_dependencies(
                    self.read_json,
                    self._query_owner,
                    self._payload_owner,
                    self._account_owner,
                ),
                parsed.query,
            )
            if self.send_route_result(conversation_route):
                return
            document_route = handle_document_delete(
                parsed.path, document_route_dependencies(self), parsed.query
            )
            if self.send_route_result(document_route):
                return
            calendar_route = handle_calendar_delete(
                parsed.path,
                parsed.query,
                CalendarRouteDependencies(
                    calendar_system=calendar_system,
                    scope_owner=self._account_owner,
                    calendar_sync=calendar_sync,
                    first=first,
                    parse_bool=parse_bool,
                    parse_int=parse_int,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    auth_scope_owner=self._auth_scope_owner,
                    read_json=self.read_json,
                ),
            )
            if self.send_route_result(calendar_route):
                return
            assistant_route = handle_assistant_delete(
                parsed.path,
                parsed.query,
                assistant_route_dependencies(self.read_json, self),
            )
            if self.send_route_result(assistant_route):
                return
            personal_os_delete_route = handle_personal_os_delete(
                parsed.path,
                parsed.query,
                PersonalOSRouteDependencies(
                    personal_os=personal_os,
                    read_json=self.read_json,
                    auth_scope_owner=self._auth_scope_owner,
                    query_owner=self._query_owner,
                    payload_owner=self._payload_owner,
                    first=first,
                    parse_int=parse_int,
                ),
            )
            if self.send_route_result(personal_os_delete_route):
                return
            developer_route = handle_developer_delete(
                parsed.path,
                developer_route_dependencies(self.read_json),
            )
            if self.send_route_result(developer_route):
                return
            self.send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)

        def serve_static(self, request_path: str) -> None:
            if request_path in {
                "/favicon.ico",
                "/icons/icon-192.png",
                "/icons/icon-512.png",
            }:
                size = 512 if "512" in request_path else 192
                if request_path == "/favicon.ico":
                    size = 32
                body = _generated_icon_png(size)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store, max-age=0")
                self.end_headers()
                self.wfile.write(body)
                return
            relative = (
                "index.html"
                if request_path in {"", "/"}
                else unquote(request_path).lstrip("/")
            )
            # Reject before resolving: a UNC ("\\host\share"), drive or stream
            # ("name::$DATA") spelling would make resolve() touch a network
            # share or a named stream instead of staying under the web root.
            if "\x00" in relative or ":" in relative or Path(relative).anchor:
                self.send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)
                return
            candidate = (root / relative).resolve()
            if not candidate.is_relative_to(root) or not candidate.is_file():
                self.send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)
                return
            content_type = (
                mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
            )
            body = candidate.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if candidate.name in {"index.html", "app.js", "styles.css", "sw.js"}:
                self.send_header("Cache-Control", "no-store, max-age=0")
                self.send_header("Pragma", "no-cache")
                self.send_header("Expires", "0")
            self.end_headers()
            self.wfile.write(body)

        def _content_length(self) -> int:
            """Return one unambiguous body length; this server does not decode chunked requests."""
            if self.headers.get_all("Transfer-Encoding", []):
                self.close_connection = True
                raise RequestRejected(
                    "Transfer-Encoding request bodies are not supported."
                )
            values = self.headers.get_all("Content-Length", [])
            if len(values) > 1:
                self.close_connection = True
                raise RequestRejected(
                    "Multiple Content-Length headers are not supported."
                )
            raw = values[0].strip() if values else ""
            if raw and (not raw.isascii() or not raw.isdecimal()):
                self.close_connection = True
                raise RequestRejected(
                    "Content-Length must be a non-negative decimal integer."
                )
            try:
                length = int(raw) if raw else 0
            except ValueError as exc:
                self.close_connection = True
                raise RequestRejected("Content-Length is invalid.") from exc
            return length

        def read_body(self, length: int) -> bytes:
            """Read a request body under one socket timeout; 408 and close when the client stalls."""
            # A client that announces a body and then stops sending must not hold this thread forever.
            if length != self._content_length():
                self.close_connection = True
                raise RequestRejected(
                    "The body length does not match its Content-Length header."
                )
            previous_timeout = self.connection.gettimeout()
            self.connection.settimeout(BODY_READ_TIMEOUT_SECONDS)
            self._body_consumed = True
            try:
                return self.rfile.read(length)
            except OSError as exc:
                self.close_connection = True
                raise RequestRejected(
                    "The request body was not received in time.",
                    HTTPStatus.REQUEST_TIMEOUT,
                ) from exc
            finally:
                self.connection.settimeout(previous_timeout)

        def _discard_unread_body(self) -> None:
            """Read and drop the part of a request body no handler read, then close the connection.

            Runs after every response, whatever its status: a route that ignores its
            body, or a gate that refuses before reading it, would otherwise close a
            socket with unread data. That resets the connection, and the client can
            lose the response it was just sent.
            """
            if (
                getattr(self, "_body_consumed", True)
                or getattr(self, "headers", None) is None
            ):
                return
            self._body_consumed = True
            values = self.headers.get_all("Content-Length", [])
            transfer_encoding = self.headers.get_all("Transfer-Encoding", [])
            if transfer_encoding or len(values) > 1:
                # This server does not decode chunked bodies. Closing is required
                # when framing is ambiguous so unread bytes cannot become a second request.
                self.close_connection = True
                return
            try:
                length = int(values[0].strip()) if values else 0
            except ValueError:
                self.close_connection = True
                return
            if length < 0:
                self.close_connection = True
                return
            if length <= 0:
                return
            self.close_connection = True
            remaining = min(length, UNREAD_BODY_DISCARD_BYTES)
            try:
                self.connection.settimeout(UNREAD_BODY_DISCARD_TIMEOUT_SECONDS)
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 65536))
                    if not chunk:
                        break
                    remaining -= len(chunk)
            except (OSError, ValueError):
                pass

        def read_json(self) -> dict[str, object]:
            # The dispatcher offers one body to many route modules in turn, and
            # a module that declines the path may already have read it. The
            # socket keeps the connection open, so a second rfile.read() would
            # block forever; cache the parsed body for the current request.
            cached = getattr(self, "_json_body_cache", None)
            if cached is not None:
                return cached
            length = self._content_length()
            if length <= 0:
                self._json_body_cache = {}
                return {}
            if length > settings.json_body_limit_bytes:
                # The unread body would be parsed as the next request on a kept-alive connection.
                self.close_connection = True
                raise RequestRejected(
                    "JSON request body exceeds the configured limit.",
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                )
            raw = self.read_body(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                if (
                    b"\\u" in raw
                ):  # a lone surrogate escape parses but can never be stored or sent back
                    json.dumps(payload, ensure_ascii=False).encode("utf-8")
            except (
                ValueError,
                RecursionError,
            ) as exc:  # also too deeply nested, or an over-long integer
                raise RequestRejected("Request body is not valid JSON.") from exc
            if not isinstance(payload, dict):
                raise RequestRejected("JSON request body must be an object.")
            if names_account_space(payload):
                raise RequestRejected(
                    "Project names may not contain the account separator."
                )
            if len(str(payload.get("project") or "")) > MAX_PROJECT_NAME:
                raise RequestRejected(
                    f"Project names are limited to {MAX_PROJECT_NAME} characters."
                )
            self._json_body_cache = payload = RequestBody(payload)
            return payload

        def _bearer_token(self) -> str:
            header = self.headers.get("Authorization", "")
            if header.lower().startswith("bearer "):
                return header[7:].strip()
            return ""

        def _route_credential(self, path: str) -> str:
            """Resolve credentials without broadening x-api-key to other APIs."""
            token = self._bearer_token()
            if path == "/v1/messages" and not token:
                return self.headers.get("x-api-key", "").strip()
            return token

        def _send_route_auth_error(
            self, path: str, message: str, status: int, anthropic_type: str
        ) -> None:
            """Use Anthropic's error envelope only on its compatibility route."""
            if path == "/v1/messages":
                self.send_json(
                    {
                        "type": "error",
                        "error": {"type": anthropic_type, "message": message},
                    },
                    status=status,
                )
            else:
                self.send_json({"error": message}, status=status)

        def _require_auth(self) -> dict[str, object] | None:
            # Anthropic clients send their credential in x-api-key rather than
            # Authorization: Bearer.  Reuse the same locally-issued token and
            # scope validation, but only for the Anthropic-compatible route;
            # never let an arbitrary x-api-key header authorize other APIs.
            path = urlparse(self.path).path
            # Do not silently prefer one credential when a request supplies
            # both schemes. This is particularly important for Anthropic
            # clients: a stale x-api-key must not be hidden by a valid local
            # bearer token (or vice versa).
            if (
                path == "/v1/messages"
                and self._bearer_token()
                and self.headers.get("x-api-key", "").strip()
            ):
                self._send_route_auth_error(
                    path,
                    "provide either Authorization: Bearer or x-api-key, not both",
                    HTTPStatus.BAD_REQUEST,
                    "invalid_request_error",
                )
                return None
            token = self._route_credential(path)
            user = auth.resolve_bearer(token)
            if user is None:
                self._send_route_auth_error(
                    path,
                    "authentication required",
                    HTTPStatus.UNAUTHORIZED,
                    "authentication_error",
                )
                return None
            self._auth_user = user
            set_acting_account(self._account_owner())
            return user

        def _account_owner(self) -> str:
            """The account whose records this request sees, where several accounts can exist.

            personal_remote has exactly one owner by design, and its records
            predate accounts; keying them by that owner would hide everything
            saved before. Single-user mode has no accounts. So only a deployment
            that can hold several accounts separates records by account.
            """
            if settings.deployment_mode == "personal_remote":
                return ""
            return self._auth_scope_owner()

        def _refuse_foreign_workspace(self, project: str) -> bool:
            """Answer 403 when *project* is a workspace whose memory this account may not read."""
            return enterprise.get_workspace(
                project
            ) is not None and self.send_route_result(
                workspace_refusal(enterprise, self._auth_scope_owner(), project)
            )

        def _auth_scope_owner(self) -> str:
            """Return the authenticated local owner id when auth enforcement is active.

            In the default single-user/local mode this returns an empty string,
            preserving the existing project-scoped behavior. When
            OPENAGENT_AUTH_ENFORCED=1 is active, document and draft routes use
            this as an owner filter so cross-user ids resolve as not found.
            """
            if not auth_enforcement_enabled():
                return ""
            user = getattr(self, "_auth_user", None)
            if user is None:
                user = auth.resolve_bearer(self._bearer_token())
                if user is not None:
                    self._auth_user = user
            return str(user.get("user_id", "")).strip() if user else ""

        def _document_write_owner(self, payload: dict[str, object]) -> str:
            scoped_owner = self._auth_scope_owner()
            if scoped_owner:
                return scoped_owner
            return str(payload.get("owner", "local")).strip() or "local"

        def _query_owner(self, params: dict[str, list[str]]) -> str:
            scoped_owner = self._auth_scope_owner()
            if scoped_owner:
                return scoped_owner
            return first(params, "owner") or ""

        def _payload_owner(
            self, payload: dict[str, object], default: str = "local"
        ) -> str:
            scoped_owner = self._auth_scope_owner()
            if scoped_owner:
                return scoped_owner
            return str(payload.get("owner", default)).strip() or default

        def _enforce_auth_gate(self, path: str, method: str) -> bool:
            """Return True if the request may proceed, else it has already sent 401/403.

            Only active when OPENAGENT_AUTH_ENFORCED is enabled (see
            config.auth_enforcement_enabled), so default/existing behavior is
            unchanged until an operator opts in. When enabled, gates every
            route group listed in auth.PROTECTED_ROUTE_SCOPES: GET requires
            the read scope, other verbs require the write/admin scope.
            """
            personal_remote = settings.deployment_mode == "personal_remote"
            if personal_remote:
                is_private_api = path.startswith(("/api/", "/v1/")) or path in {
                    "/health",
                    "/metrics",
                }
                if not is_private_api:
                    return True  # Static UI assets contain no account data.
                if personal_remote_public_route(path, method):
                    return True
            if not auth_enforcement_enabled():
                return True
            scope = required_scope_for_path(path, method)
            if scope is None and not personal_remote:
                return True
            user = auth.resolve_bearer(self._route_credential(path))
            if user is None:
                self._send_route_auth_error(
                    path,
                    "authentication required",
                    HTTPStatus.UNAUTHORIZED,
                    "authentication_error",
                )
                return False
            if personal_remote:
                try:
                    owner_id = auth.validate_personal_remote_accounts()
                except AuthError:
                    self._send_route_auth_error(
                        path,
                        "installation owner configuration is invalid",
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        "authentication_error",
                    )
                    return False
                if owner_id is None:
                    self._send_route_auth_error(
                        path,
                        "installation owner setup is incomplete",
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        "authentication_error",
                    )
                    return False
                if str(user.get("user_id", "")) != owner_id:
                    self._send_route_auth_error(
                        path,
                        "installation owner authentication required",
                        HTTPStatus.FORBIDDEN,
                        "permission_error",
                    )
                    return False
                if scope is None:
                    self._send_route_auth_error(
                        path,
                        "route has no approved personal-remote permission mapping",
                        HTTPStatus.FORBIDDEN,
                        "permission_error",
                    )
                    return False
            # Almost every route is reachable by exactly one scope. The few
            # with an alternative are listed in ALTERNATIVE_ROUTE_SCOPES, with
            # the reason each one is there.
            held = user.get("scopes", [])
            if not any(
                candidate in held
                for candidate in acceptable_scopes_for_path(path, method)
            ):
                self._send_route_auth_error(
                    path, "insufficient scope", HTTPStatus.FORBIDDEN, "permission_error"
                )
                return False
            if (
                requires_installation_owner(path, method)
                and user.get("role") != "owner"
            ):
                self._send_route_auth_error(
                    path,
                    "only the installation owner can use this",
                    HTTPStatus.FORBIDDEN,
                    "permission_error",
                )
                return False
            self._auth_user = user
            return True

        def _enforce_rate_limit(self, path: str) -> bool:
            if path.startswith("/v1/"):
                allowed, retry_after = gateway_limiter.consume(
                    self._client_ip(), "gateway"
                )
                if allowed:
                    self._retry_after = 0
                    return True
                self._retry_after = retry_after
                self.send_json(
                    {
                        "error": {
                            "message": "gateway request rate limit exceeded",
                            "type": "rate_limit_error",
                            "code": "rate_limit_exceeded",
                        }
                    },
                    status=HTTPStatus.TOO_MANY_REQUESTS,
                )
                return False
            if not path.startswith("/api/"):
                return True
            category = request_rate_class(path, self.command)
            allowed, retry_after = request_limiter.consume(self._client_ip(), category)
            if allowed:
                return True
            self._retry_after = retry_after
            self.send_json(
                {"error": f"{category.replace('_', ' ')} request rate limit exceeded"},
                status=HTTPStatus.TOO_MANY_REQUESTS,
            )
            return False

        def _handle_voice_upload(self) -> None:
            """Handle browser audio uploads from current and older workbench builds."""

            content_type = self.headers.get("Content-Type", "")
            content_length = parse_int(self.headers.get("Content-Length"), default=0)
            if content_length <= 0 or content_length > settings.upload_limit_bytes:
                self.send_json(
                    {
                        "error": "Content-Length missing or exceeds the configured upload limit"
                    },
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            # The legacy upload endpoint accepts raw and multipart audio bodies.
            # Reject bodies far beyond the audio cap before buffering them.
            if content_length > min(settings.upload_limit_bytes, MAX_AUDIO_BYTES * 2):
                self._discard_unread_body()
                self.send_json(
                    {"error": "Audio upload exceeds the configured voice limit"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            fields: dict[str, str] = {}
            audio_data = b""
            filename = "recording.webm"
            if "multipart/form-data" in content_type:
                raw = self.read_body(content_length)
                boundary = parse_multipart_boundary(content_type)
                if not boundary:
                    self.send_json(
                        {"error": "No boundary in multipart form"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                for part in parse_multipart_parts(raw, boundary):
                    name = str(part.get("name", ""))
                    part_filename = str(part.get("filename", ""))
                    content = part.get("content", b"")
                    if not isinstance(content, bytes):
                        continue
                    if part_filename or name in {
                        "audio",
                        "file",
                        "recording",
                        "upload",
                    }:
                        audio_data = content
                        filename = part_filename or filename
                    elif name:
                        fields[name] = content.decode("utf-8", errors="replace").strip()
            elif "application/json" in content_type:
                payload = self.read_json()
                fields = {
                    str(key): str(value)
                    for key, value in payload.items()
                    if not isinstance(value, (dict, list))
                }
                try:
                    audio_data = base64.b64decode(
                        str(payload.get("audio_base64", "")).encode("ascii"),
                        validate=True,
                    )
                except (ValueError, binascii.Error):
                    self.send_json(
                        {"error": "audio_base64 must contain valid base64 audio data"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return
                filename = str(payload.get("filename", filename)).strip() or filename
            else:
                audio_data = self.read_body(content_length)
                filename = self.headers.get("X-OpenAgent-Filename", filename)

            if not audio_data:
                self.send_json(
                    {"error": "No audio data uploaded."}, status=HTTPStatus.BAD_REQUEST
                )
                return
            if len(audio_data) > MAX_AUDIO_BYTES:
                self.send_json(
                    {"error": "Audio upload exceeds the 16 MiB voice limit"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            project = fields.get("project", "default").strip() or "default"
            session_id = fields.get("session_id", "").strip()
            if not session_id:
                session = voice.create_session(
                    project=project,
                    mode=fields.get("mode", "push_to_talk").strip() or "push_to_talk",
                    language=fields.get("language", "en").strip() or "en",
                    owner=self._auth_scope_owner(),
                )
                session_id = str(session["id"])

            try:
                transcription = voice.transcribe_audio(
                    session_id,
                    audio_data=audio_data,
                    filename=filename,
                    speaker=fields.get("speaker", "user").strip() or "user",
                    transcript_hint=fields.get("transcript_hint", "").strip(),
                    language=fields.get("language", "en").strip() or "en",
                    stt_engine=fields.get("stt_engine", "").strip(),
                    allow_fallback_stt=parse_bool(
                        fields.get("allow_fallback_stt"), default=False
                    ),
                    owner=self._auth_scope_owner(),
                    metadata={
                        "client_route": "voice-upload",
                        "content_type": content_type,
                        "size_bytes": len(audio_data),
                    },
                )
            except ValueError as exc:
                self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self.send_json(
                {"transcription": transcription, "session_id": session_id},
                status=HTTPStatus.CREATED,
            )

        def send_json(
            self,
            payload: dict[str, object],
            status: HTTPStatus = HTTPStatus.OK,
            headers: dict[str, str] | None = None,
        ) -> None:
            if self._hides_model_locations():
                payload = _scrub_paths(payload)
            if not self._wants_legacy_json():
                payload = self._envelope(payload, status)
            body = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for name, value in (headers or {}).items():
                    if (
                        type(name) is str
                        and type(value) is str
                        and name.lower() in {"retry-after", "x-queue-wait-ms"}
                        and "\r" not in value
                        and "\n" not in value
                    ):
                        self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return

        def _hides_model_locations(self) -> bool:
            """Provider and model listings name model files; only the installation owner sees where."""
            user = getattr(self, "_auth_user", None)
            if user is None or user.get("role") == "owner":
                return False
            path = urlparse(self.path).path
            return path in MODEL_LOCATION_ROUTES or path.startswith("/api/local-ai/")

        def send_route_result(
            self, result: JsonRouteResult | BinaryRouteResult | None
        ) -> bool:
            """Send a handled JSON or binary route result; return false for unhandled paths."""
            if result is None:
                return False
            if isinstance(result, BinaryRouteResult):
                self.send_binary_content(
                    result.body,
                    content_type=result.content_type,
                    filename=result.filename,
                    status=result.status,
                )
                return True
            self.send_json(result.payload, status=result.status)
            return True

        def send_binary_content(
            self,
            body: bytes,
            *,
            content_type: str,
            filename: str = "",
            disposition: str = "attachment",
            status: HTTPStatus = HTTPStatus.OK,
            cache_control: str = "",
        ) -> None:
            safe_name = Path(filename).name or "download"
            # Header values are latin-1 on the wire: anything else becomes an ASCII
            # fallback plus the RFC 6266 filename* form, and control characters,
            # quotes and backslashes can never reach the header.
            ascii_name = "".join(
                c if " " <= c <= "~" and c not in '"\\' else "_" for c in safe_name
            )
            content_disposition = (
                f'{disposition}; filename="{ascii_name}"' if filename else disposition
            )
            if filename and ascii_name != safe_name:
                content_disposition += f"; filename*=UTF-8''{quote(safe_name, safe='')}"
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", cache_control or "private, no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Disposition", content_disposition)
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return

        def send_media_content(
            self, body: bytes, *, content_type: str, cache_control: str = ""
        ) -> None:
            """Serve project-authorized local audio or images with restrictive cache/type headers."""
            self.send_binary_content(
                body,
                content_type=content_type,
                disposition="inline",
                cache_control=cache_control,
            )

        def _wants_legacy_json(self) -> bool:
            """Return True only when a caller explicitly asks for raw legacy JSON.

            The v2 response envelope is now the default contract. During the
            desktop/web migration period, successful responses keep the legacy
            top-level keys beside the envelope fields so current clients remain
            compatible. A caller can still request the old raw shape with
            X-Response-Envelope: legacy or ?envelope=legacy for diagnostics.
            """
            # Compatibility API routes own their wire envelopes (including
            # OpenAI and Anthropic error objects); wrapping them in the
            # OpenAgent migration envelope would silently break clients.
            path = urlparse(self.path).path
            if path.startswith("/v1/"):
                return True
            header = self.headers.get("X-Response-Envelope", "").strip().lower()
            if header in {"legacy", "raw", "off", "0", "false"}:
                return True
            query = parse_qs(urlparse(self.path).query)
            return (first(query, "envelope") or "").strip().lower() in {
                "legacy",
                "raw",
                "off",
                "0",
                "false",
            }

        def _envelope(self, payload: object, status: HTTPStatus) -> dict[str, object]:
            meta = {
                "request_id": getattr(self, "request_id", uuid4().hex),
                "ts": utc_now(),
            }
            if int(status) >= 400:
                message = (
                    payload.get("error", "Error")
                    if isinstance(payload, dict)
                    else str(payload)
                )
                code = (
                    status.name.lower() if hasattr(status, "name") else str(int(status))
                )
                return {
                    "success": False,
                    "data": None,
                    "error": {"code": code, "message": message},
                    "meta": meta,
                }
            data = (
                payload.get("data")
                if isinstance(payload, dict) and "data" in payload
                else payload
            )
            envelope = {"success": True, "data": data, "error": None, "meta": meta}
            if isinstance(payload, dict):
                for key, value in payload.items():
                    if key not in envelope:
                        envelope[key] = value
            return envelope

        def send_event_stream(
            self, events: object, *, headers: dict[str, str] | None = None
        ) -> None:
            terminal = False
            protocol_stream = False
            headers_sent = False
            close_events = getattr(events, "close", None)
            event_iterator = None
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                for name, value in (headers or {}).items():
                    if (
                        type(name) is str
                        and type(value) is str
                        and name.lower() in {"retry-after", "x-queue-wait-ms"}
                        and "\r" not in value
                        and "\n" not in value
                    ):
                        self.send_header(name, value)
                self.end_headers()
                headers_sent = True
                # A general iterable may create a distinct generator/iterator
                # in __iter__; that object, not the iterable wrapper, can own
                # the provider/session resources that need releasing.
                event_iterator = iter(events)
                iterator_close = getattr(event_iterator, "close", None)
                if callable(iterator_close):
                    close_events = iterator_close
                for event in event_iterator:
                    if isinstance(event, ServerSentEvent):
                        protocol_stream = True
                        if event.comment:
                            frame = f": {event.comment}\n\n"
                        else:
                            data = (
                                event.data
                                if event.raw_data
                                else json.dumps(event.data, sort_keys=True)
                            )
                            frame = (
                                (f"id: {event.id}\n" if event.id else "")
                                + (f"event: {event.event}\n" if event.event else "")
                                + f"data: {data}\n\n"
                            )
                        body = frame.encode("utf-8")
                        terminal = terminal or event.terminal
                    else:
                        body = f"data: {json.dumps(event, sort_keys=True)}\n\n".encode(
                            "utf-8"
                        )
                    self.wfile.write(body)
                    self.wfile.flush()
                    if (
                        not isinstance(event, ServerSentEvent)
                        and isinstance(event, dict)
                        and (
                            event.get("type")
                            in {
                                "done",
                                "error",
                                "terminal",
                                "complete",
                                "stream.closed",
                            }
                            or event.get("done") is True
                        )
                    ):
                        terminal = True
                if not terminal and not protocol_stream:
                    body = b'data: {"type":"done","done":true}\n\n'
                    self.wfile.write(body)
                    self.wfile.flush()
            except (ProviderConfigurationError, ValueError) as exc:
                terminal = True
                if headers_sent:
                    body = f"data: {json.dumps({'type': 'error', 'error': str(exc), 'done': True}, sort_keys=True)}\n\n"
                    try:
                        self.wfile.write(body.encode("utf-8"))
                        self.wfile.flush()
                    except (
                        BrokenPipeError,
                        ConnectionAbortedError,
                        ConnectionResetError,
                    ):
                        pass
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return
            except ExecutionCancelled:
                # The client stopped this stream or closed the page. The
                # generator is closed in finally; this is not a producer fault.
                return
            except Exception:
                HTTP_LOG.exception("event stream producer failed")
                terminal = True
                if headers_sent:
                    body = b'data: {"type":"error","error":"stream failed","done":true}\n\n'
                    try:
                        self.wfile.write(body)
                        self.wfile.flush()
                    except (
                        BrokenPipeError,
                        ConnectionAbortedError,
                        ConnectionResetError,
                    ):
                        return
            finally:
                # A generator-backed provider owns native/session resources
                # until its iterator is closed.  Closing here is required on
                # disconnect and on producer failure; otherwise the worker can
                # outlive the HTTP request and retain the stream ownership
                # lock until its next cancellation checkpoint.
                if callable(close_events):
                    try:
                        close_events()
                    except Exception:
                        HTTP_LOG.exception("event stream producer cleanup failed")

        def log_message(self, format: str, *args: object) -> None:
            return

    simulation_worker_stop = threading.Event()
    simulation_worker_thread: threading.Thread | None = None
    simulation_worker_thread = None
    research_worker_thread: threading.Thread | None = None

    def run_simulation_worker() -> None:
        while not simulation_worker_stop.wait(0.5):
            for job_type, lease_seconds in (
                ("science.simulate", 5),
                ("science.experiment", 120),
            ):
                if simulation_worker_stop.is_set():
                    break
                try:
                    worker_runtime.run_once(
                        job_type=job_type, lease_seconds=lease_seconds
                    )
                except Exception:
                    HTTP_LOG.exception("Science worker could not process %s", job_type)

    def run_research_worker() -> None:
        while not simulation_worker_stop.is_set():
            try:
                result = worker_runtime.run_once(
                    job_type="research.run", lease_seconds=300
                )
            except Exception:
                HTTP_LOG.exception("Research worker could not process the queue")
                simulation_worker_stop.wait(1.0)
                continue
            if result.get("status") == "idle":
                simulation_worker_stop.wait(0.5)

    class OpenAgentHTTPServer(ThreadingHTTPServer):
        # Model, research, and transcription requests may outlive the desktop
        # window briefly. They must never keep an otherwise closed workbench
        # process alive or retain the single-instance lock.
        daemon_threads = True
        block_on_close = False
        allow_reuse_address = True
        request_queue_size = SERVER_LISTEN_BACKLOG

        def __init__(self, *args: object, **kwargs: object) -> None:
            limit = parse_int(
                os.environ.get("OPENAGENT_MAX_CONNECTIONS"), SERVER_MAX_CONNECTIONS
            )
            self._connection_slots = threading.BoundedSemaphore(max(1, limit))
            self._refused: deque[tuple[socket.socket, float, bytes]] = deque()
            self._runtime_closers = BoundedClosers()
            self._registered_port = False
            super().__init__(*args, **kwargs)
            register_own_port(self.server_address[1])
            self._registered_port = True

        def process_request(
            self, request: socket.socket, client_address: object
        ) -> None:
            if not self._connection_slots.acquire(blocking=False):
                self._refuse(request)
                return
            try:
                super().process_request(request, client_address)
            except BaseException:
                self._connection_slots.release()
                raise

        def process_request_thread(
            self, request: socket.socket, client_address: object
        ) -> None:
            try:
                super().process_request_thread(request, client_address)
            finally:
                self._connection_slots.release()

        def _refuse(self, request: socket.socket) -> None:
            """Answer 503 from the accept loop without ever blocking it."""
            pending = SERVER_BUSY_RESPONSE
            try:
                request.setblocking(False)
                pending = pending[request.send(pending) :]
                if not pending:
                    request.shutdown(socket.SHUT_WR)
            except BlockingIOError:
                pass
            except OSError:
                request.close()
                return
            self._refused.append(
                (request, time.monotonic() + SERVER_REFUSED_LINGER_SECONDS, pending)
            )
            while len(self._refused) > SERVER_REFUSED_PARKED_MAX:
                self._refused.popleft()[0].close()

        def service_actions(self) -> None:
            super().service_actions()
            for _ in range(len(self._refused)):
                request, deadline, pending = self._refused.popleft()
                try:
                    if pending:
                        pending = pending[request.send(pending) :]
                        if not pending:
                            request.shutdown(socket.SHUT_WR)
                    finished = not pending and not request.recv(65536)
                except BlockingIOError:
                    finished = False
                except OSError:
                    finished = True
                if finished or time.monotonic() >= deadline:
                    request.close()
                else:
                    self._refused.append((request, deadline, pending))

        def server_close(self) -> None:
            super().server_close()
            while self._refused:
                self._refused.popleft()[0].close()
            simulation_worker_stop.set()
            if simulation_worker_thread is not None:
                simulation_worker_thread.join(timeout=10)
                if simulation_worker_thread.is_alive():
                    raise TimeoutError("science worker is still stopping")
            if research_worker_thread is not None:
                research_worker_thread.join(timeout=10)
                if research_worker_thread.is_alive():
                    raise TimeoutError("research worker is still stopping")
            workflow_worker.stop()
            failures = []
            for close in (
                safe_terminal.shutdown,
                codebase.previews.close,
                model_cookbook.stop_owned_sessions,
                lambda: autonomous_scheduler.stop_worker("default"),
                multi_agent.close,
            ):
                try:
                    close()
                except Exception as error:
                    failures.append(error)
            if failures:
                primary = failures[0]
                for failure in failures[1:]:
                    primary.add_note(
                        "additional service shutdown failure: " + type(failure).__name__
                    )
                raise primary
            # Retrieval may still borrow the gateway. Keep the store open
            # until every bounded close has completed successfully.
            self._runtime_closers.close_all(
                (("retrieval-runtime", advanced_rag.close, 3.0),)
            )

            def close_model_runtimes() -> None:
                gateway.close()
                ultra_model.close()
                adaptive_engine.close()

            self._runtime_closers.close_all(
                (("model-runtimes", close_model_runtimes, 16.0),)
            )
            # Timed-out or failed closes retain their owners for a later retry.
            store.close()
            if self._registered_port:
                release_own_port(self.server_address[1])
                self._registered_port = False

    server = OpenAgentHTTPServer((host, port), OpenAgentHandler)
    simulation_worker_thread = threading.Thread(
        target=run_simulation_worker, name="openagent-science-worker", daemon=True
    )
    simulation_worker_thread.start()
    research_worker_thread = threading.Thread(
        target=run_research_worker, name="openagent-research-worker", daemon=True
    )
    research_worker_thread.start()
    if not settings.loopback_only and settings.unsafe_network_override:
        warning = "UNSAFE DEVELOPMENT OVERRIDE: unauthenticated non-loopback network binding is enabled"
        print(warning)
        store.add_audit_event(
            AuditEvent(
                actor="startup",
                action="server.unsafe_network_override",
                resource=f"http://{host}:{port}",
                project="system",
                status="warning",
                metadata={
                    "warning": warning,
                    "deployment_mode": settings.deployment_mode,
                },
            )
        )
    workflow_worker.start()
    store.enable_connection_reuse()
    server.openvino_warm_event = openvino_warm_event  # type: ignore[attr-defined]
    server.openvino_warm_thread = openvino_warm_thread  # type: ignore[attr-defined]
    return server


def run_server(host: str, port: int, data_dir: str | Path) -> None:
    store = OpenAgentStore(data_dir)
    server = build_http_server(host, port, store)
    address = f"http://{host}:{server.server_address[1]}"
    print(f"OpenAgent local core running at {address}")
    print(f"Data directory: {store.data_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping OpenAgent.")
    finally:
        server.server_close()
