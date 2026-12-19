import { advancedQueryKeys } from '../../api/queryKeys/advanced';
import { ScreenRead } from "../../components/loadState";
import { CookbookOwnerOnly, isForbidden } from "./features/models/CookbookOwnerOnly";
import { useEffect, useRef, useState } from "react";
import { motion } from "motion/react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, BookOpen, CheckCircle2, CloudOff, FlaskConical, Info, Plus, Layers3, Mic, Search, Shield, UserRound, X } from "lucide-react";
import { fetchAdvancedScreenData, type AdvancedRoute, type JsonRecord } from "../../api/client";
import * as Dialog from "../../components/ui/dialog";
import { ProductionReadinessPanel } from "./ProductionReadinessPanel";
import { type Definition, routeIcons, EmptyState, scrollToPanel, definitions, resolveAdvancedEndpoints, shouldShowBackendActions, fetchSecurityScreenData, apiGet, ScreenTabs, LiveData, BackendActions, ConnectionRail } from './shared';
import { EngineLiveWorkspace } from './features/engine';
import { VoiceWorkspace, VoiceConversationsWorkspace } from './features/voice';
import { AssistantWorkspace } from './features/assistant';
import { SecurityWorkspace } from './features/security';
import { VaultWorkspace } from './features/vault';
import { FineTuneWorkspace } from './features/finetuning';
import { ScienceDataWorkspace, SimulatedExperimentRuns } from './features/science';
import { TwinOperations } from './features/twin';
import { ScraperDueJobs } from './features/scraper';
import { CommunicationsInbox, CommunicationsDraftQueue, CommunicationRecords } from './features/communications';
import { CommunicationsMailNav } from './features/communications/CommunicationsMailNav';
import { DeveloperResources } from './features/developer';
import { GalleryWorkspace } from './features/media';
import { CookbookWorkspace, UltraModelWorkspace, ModelServeWorkspace } from './features/models';
import { PersonalOSWorkspace } from './features/personalos';
import { G25AdvancedWorkspace, FactProvenanceWorkspace } from './features/knowledge';

function RouteContent({ route, tab, definition, data, query, onTabChange }: { route: string; tab: string; definition: Definition; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown }; onTabChange: (tab: string) => void }) {
  const Icon = routeIcons[route] ?? definition.icon;
  if (route === "engine" && ["Overview", "Hardware", "Jobs", "Plans"].includes(tab)) return <EngineLiveWorkspace tab={tab} data={data} query={query} />;

  if (route === "voice") return <VoiceWorkspace tab={tab} data={data} query={query} />;
  if (route === "assistant") return <AssistantWorkspace tab={tab} data={data} query={query} />;
  if (route === "security") return <SecurityWorkspace tab={tab} data={data} query={query} />;
  if (route === "vault") return <VaultWorkspace tab={tab} data={data} />;
  if (route === "finetune") return <FineTuneWorkspace tab={tab} data={data} />;
  if (route === "science" && tab === "Data") return <><ScienceDataWorkspace data={data} /><section className="p-card"><div className="p-card-heading"><h3>Project datasets and scientific notes</h3></div><p className="caption">Saved datasets and memory records below are backend records. A saved proposal or catalog analysis is not a measured experimental result.</p></section></>;
  if (route === "twin") return <><section className="p-card"><div className="p-card-heading"><h3>{tab}</h3></div><div className="p-context-intro"><div className="p-profile-avatar"><UserRound className="icon xl" aria-hidden="true" /></div><div><h2>Personal context</h2><p>Profile, patterns, suggestions and goals shown below come from the context service. Inferred suggestions are not verified facts.</p></div></div></section><TwinOperations tab={tab} data={data} /></>;
  if (route === "scraper" && tab === "Jobs") return <ScraperDueJobs data={data} />;

  if (route === "scraper" && tab === "New extraction") return <section className="p-card"><div className="p-card-heading"><h3>Review an extraction request</h3></div><p className="muted small">Provide the URL and network permission in the submission form below. The backend enforces robots and domain policy.</p><label className="demo-form-field">Website URL<input className="input" type="url" placeholder="Enter the URL in the submission form below" disabled /></label><label className="demo-form-field">Extraction scope<select className="select" disabled defaultValue=""><option value="">Backend policy determines allowed scope</option></select></label><button type="button" className="btn primary" onClick={() => scrollToPanel("advanced-backend-action")}>Review permissions</button><div className="p-note section-space"><Shield className="icon sm" aria-hidden="true" />No extraction request is sent until you submit the form below.</div></section>;

  if (route === "science" && tab === "Experiments") return <><section className="p-card"><div className="p-card-heading"><h3>Experiment proposals</h3></div><div className="p-science-hero"><div className="p-science-flask"><FlaskConical className="icon lg" aria-hidden="true" /></div><div><h2>Propose a reproducible experiment</h2><p>Backend proposals are saved with project scope and remain marked proposed until an execution operation records a run.</p></div></div><button type="button" className="btn primary" onClick={() => scrollToPanel("advanced-backend-action")} title="Enter a research question and candidate parameters first">Propose experiment</button></section><SimulatedExperimentRuns /></>;

  if (route === "communications" && tab === "Inbox") return <CommunicationsInbox data={data} query={query} onTabChange={onTabChange} />;
  if (route === "communications" && tab === "Drafts") return <CommunicationsDraftQueue data={data} />;
  if (route === "communications") return <CommunicationRecords tab={tab} data={data} />;

  if (route === "developer") return <DeveloperResources tab={tab} data={data} />;

  if (route === "readiness") return <ProductionReadinessPanel tab={tab} />;

  if (route === "knowledge") return <>
    <section className="demo-feature-hero"><div className="demo-feature-symbol"><BookOpen className="icon lg" aria-hidden="true" /></div><div><span className="p-eyebrow">Search · Workspace</span><h2>Knowledge that stays useful</h2><p>Search original sources, maintain collections and inspect citations.</p></div></section>
    <section className="p-card">
      <div className="p-card-heading"><h3>{tab === "Search" ? "Search the knowledge base" : tab}</h3></div>
      <label className="p-input-large"><Search className="icon sm" aria-hidden="true" /><input aria-label="Search indexed knowledge" placeholder="Search sources, documents or concepts…" disabled /><button className="btn primary" type="button" disabled>Search</button></label>
      <div className="row section-space" style={{ marginBottom: 12 }}><label className="search-field flex1"><Search className="icon sm" aria-hidden="true" /><input aria-label="Filter indexed documents" placeholder="Search documents…" disabled /></label><span className="caption">Index status unavailable</span><button className="btn primary" type="button" disabled title="Adding sources requires the knowledge service"><Plus className="icon sm" />Add</button></div>
      <div className="p-empty" role="status"><BookOpen className="icon lg" aria-hidden="true" /><h3>No indexed sources</h3><p className="muted small">Connect a knowledge source to search documents and citations.</p><span className="p-fixture"><CloudOff className="icon xs" aria-hidden="true" />Knowledge index not connected</span></div>
    </section>
  </>;

  if (route === "science" && tab !== "Experiments") return <section className="p-card"><div className="p-card-heading"><h3>{tab}</h3></div><EmptyState icon={Icon} title={`No ${tab.toLowerCase()} loaded`} detail="Scientific projects, data provenance and reports require a connected service." /></section>;

  if (route === "gallery") return <GalleryWorkspace tab={tab} data={data} query={query} />;
  if (route === "cookbook") return <CookbookWorkspace tab={tab} data={data} query={query} />;
  if (route === "ultramodel") return <UltraModelWorkspace tab={tab} data={data} query={query} />;
  if (route === "personalos") return <PersonalOSWorkspace tab={tab} data={data} query={query} />;
  if (route === "g25advanced") return <G25AdvancedWorkspace tab={tab} data={data} query={query} />;
  if (route === "voiceconv") return <VoiceConversationsWorkspace data={data} query={query} />;
  if (route === "modelserve") return <ModelServeWorkspace tab={tab} data={data} query={query} />;
  if (route === "factprovenance") return <FactProvenanceWorkspace tab={tab} data={data} query={query} />;

  return <section className="p-card"><div className="p-card-heading"><h3>{tab}</h3></div><EmptyState icon={Icon} title={`No ${tab.toLowerCase()} loaded`} detail={definition.note} /></section>;
}

export default function AdvancedScreen({ route }: { route: string }) {
  const definition = definitions[route] ?? definitions.knowledge;
  const [activeTab, setActiveTab] = useState(definition.tabs[0]);
  const [integrationGuideOpen, setIntegrationGuideOpen] = useState(false);
  const integrationGuideTrigger = useRef<HTMLButtonElement | null>(null);
  const currentTab = definition.tabs.includes(activeTab) ? activeTab : definition.tabs[0];
  const supportedRoutes: AdvancedRoute[] = ["voice", "assistant", "communications", "security", "developer", "engine", "science", "twin", "vault", "scraper", "finetune", "gallery", "cookbook", "ultramodel", "personalos", "g25advanced", "voiceconv", "modelserve", "factprovenance"];
  const isAdvanced = supportedRoutes.includes(route as AdvancedRoute);
  const selectedRoute = (isAdvanced ? route : "voice") as AdvancedRoute;
  const endpointMap = resolveAdvancedEndpoints(route, currentTab, selectedRoute, isAdvanced);
  const showBackendActions = shouldShowBackendActions(route, isAdvanced);
  const queryClient = useQueryClient();
  // Cached advanced-screen data belongs to the account that was signed in: drop it when the token changes.
  useEffect(() => {
    const clear = () => { void queryClient.resetQueries({ queryKey: advancedQueryKeys.all() }); };
    window.addEventListener("openagent-api-credentials-changed", clear);
    return () => window.removeEventListener("openagent-api-credentials-changed", clear);
  }, [queryClient]);
  const liveQuery = useQuery({
    queryKey: advancedQueryKeys.screen(route, currentTab),
    queryFn: async ({ signal }) => {
      if (route === "security") return fetchSecurityScreenData(currentTab, signal);
      const result = await fetchAdvancedScreenData(selectedRoute, currentTab, signal);
      if (route === "ultramodel" && ["Status", "Plans"].includes(currentTab)) result.manifests = await apiGet("/api/ultra-model/manifests", signal);
      if (route === "science" && currentTab === "Data") result.catalog = await apiGet("/api/science/materials/catalog", signal);
      return result;
    },
    enabled: isAdvanced && Boolean(endpointMap),
    staleTime: 15_000,
    refetchInterval: route === "communications" && currentTab === "Inbox" ? 15_000 : 30_000,
  });
  // Production Readiness reads each service inside its own panel, which reports its state.
  const connectionLabel = route === "readiness" ? "Status shown per service" : !isAdvanced ? "Backend unavailable" : !endpointMap ? "No read endpoint for this tab" : liveQuery.isError ? "Connection error" : liveQuery.isSuccess ? "Backend connected" : liveQuery.isLoading ? "Connecting…" : "Backend unavailable";
  const ownerOnly = route === "cookbook" && isForbidden(liveQuery.error);
  const showVoiceIntro = route === "voice" && currentTab === "Recordings";
  const visibleTabs = definition.tabs;
  return <motion.div className={`p-workspace p-workspace--${route}`} initial={{ opacity: 0, y: 7 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.22, ease: "easeOut" }}>
    <header className="p-titlebar">
      <div><span className="p-kicker"><Layers3 className="icon xs" aria-hidden="true" />Advanced tools / {definition.title}</span><h1>{definition.title}</h1><p>{definition.description}</p></div>
      <div className="p-header-actions"><span className="p-fixture" role="status">{!endpointMap || liveQuery.isError ? <CloudOff className="icon xs" aria-hidden="true" /> : liveQuery.isSuccess ? <CheckCircle2 className="icon xs" aria-hidden="true" /> : <Info className="icon xs" aria-hidden="true" />}{connectionLabel}</span><button ref={integrationGuideTrigger} className="btn soft" type="button" onClick={() => setIntegrationGuideOpen(true)}><ArrowRight className="icon sm" aria-hidden="true" />Service status</button></div>
    </header>
    {route !== "communications" && <ScreenTabs tabs={visibleTabs} active={currentTab} onChange={setActiveTab} />}
    <div className="p-main-grid"><div className="p-primary">
      {showVoiceIntro && <section className="demo-feature-hero" aria-label="Voice workspace"><div className="demo-feature-symbol"><Mic className="icon lg" aria-hidden="true" /></div><div><span className="p-eyebrow">Recordings · Workspace</span><h2>Capture and understand ideas</h2><p>Record, review and edit the words that matter.</p></div></section>}
      {ownerOnly ? <CookbookOwnerOnly /> : <ScreenRead.Provider value={liveQuery}>{route === "communications" ? <div className="communications-mail-app"><CommunicationsMailNav active={currentTab} onChange={setActiveTab} /><main className="communications-mail-main"><RouteContent route={route} tab={currentTab} definition={definition} data={liveQuery.data} query={liveQuery} onTabChange={setActiveTab} /></main></div> : <RouteContent route={route} tab={currentTab} definition={definition} data={liveQuery.data} query={liveQuery} onTabChange={setActiveTab} />}</ScreenRead.Provider>}
      {showBackendActions && !ownerOnly && <><LiveData route={route} tab={currentTab} query={liveQuery} supported={Boolean(endpointMap)} /><BackendActions route={route} tab={currentTab} data={liveQuery.data} /></>}
    </div>{route !== "communications" && <ConnectionRail definition={definition} route={route} tab={currentTab} connectionLabel={connectionLabel} data={liveQuery.data} onTabChange={setActiveTab} />}</div>
    <Dialog.Root open={integrationGuideOpen} onOpenChange={open => { setIntegrationGuideOpen(open); if (!open) requestAnimationFrame(() => integrationGuideTrigger.current?.focus()); }}>
      <Dialog.Portal>
        <Dialog.Overlay />
        <Dialog.Content className="advanced-integration-dialog">
          <div className="advanced-integration-heading"><Dialog.Title className="second-app-dialog-title">Service status</Dialog.Title><Dialog.Close asChild><button className="icon-button" type="button" aria-label="Close service status"><X size={16} aria-hidden="true"/></button></Dialog.Close></div>
          <Dialog.Description className="second-app-dialog-description">This workspace reads and writes through connected backend services. Data availability and actions follow the authenticated local installation's permissions.</Dialog.Description>
          <div className="p-note advanced-integration-note"><Info className="icon sm" aria-hidden="true"/><span>{endpointMap ? "A backend read route is configured for this tab. Available operations follow your authenticated workspace permissions." : "No backend read route is configured for this tab. Data and unsupported operations remain unavailable."}</span></div>
          <div className="demo-detail-grid"><div><small>Current screen</small><strong>{route}</strong></div><div><small>Record collection</small><strong>{({ knowledge: { Search: "documents", Collections: "collections", Ingestion: "documents", "Retrieval details": "documents" }, voice: { Recordings: "recordings", Transcripts: "recordings", "Voice settings": "settings" }, assistant: { Today: "tasks", Tasks: "tasks", Goals: "goals", "Daily brief": "tasks" }, communications: { Inbox: "messages", Sent: "messages", Drafts: "messages", "Connected accounts": "accounts" }, security: { Overview: "policies", Access: "policies", Sessions: "sessions", Audit: "audit" }, developer: { Connections: "connections", "API keys": "keys", Webhooks: "webhooks", MCP: "mcp", Activity: "connections" }, engine: { Overview: "jobs", Hardware: "hardware", Jobs: "jobs", Plans: "plans" }, science: { Projects: "projects", Experiments: "experiments", Data: "datasets", Reports: "reports" }, twin: { Profile: "preferences", Preferences: "preferences", Sources: "sources", "Data controls": "history" }, vault: { Secrets: "secrets", Access: "requests", Audit: "audit" }, scraper: { "New extraction": "jobs", Jobs: "jobs", Results: "results", Rules: "rules" }, finetune: { Datasets: "datasets", Jobs: "jobs", Checkpoints: "checkpoints", Results: "results" } } as Record<string, Record<string, string>>)[route]?.[currentTab] ?? "items"}</strong></div><div><small>Privacy</small><strong>Backend permissions apply</strong></div><div><small>Persistence</small><strong>{endpointMap ? "Managed by connected service" : "No live service for this tab"}</strong></div></div>
          <div className="advanced-integration-actions"><p className="caption" role="status">This guide does not export workspace data. Use the workspace's authenticated export control where available.</p></div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  </motion.div>;
}

