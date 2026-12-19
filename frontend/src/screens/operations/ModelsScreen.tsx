import { loadState } from '../../components/loadState';
import { useEffect, useRef, useState, type FormEvent } from 'react';
import { useQueryClient, useQuery, useMutation } from '@tanstack/react-query';
import { enc, apiGet, apiPost, apiConnectionMessage } from '../../api/client';
import { motion } from 'motion/react';
import { Cpu, CloudOff, Search, FileClock, Activity, Sparkles, MessageCircle, Code2, BookOpen, LockKeyhole, Brain, type LucideIcon } from 'lucide-react';
import { pageMotion, Icon, Tabs, PageHeading, Disconnected, modelTabs, modelPanels, type ModelRow, modelRows, modelRecord, jobTerminal, activeProject } from './shared';

export function ModelsScreen() {
  const project = activeProject();
  const [tab, setTab] = useState("All models");
  const [panel, setPanel] = useState("Inventory");
  const [query, setQuery] = useState("");
  const [allowNetwork, setAllowNetwork] = useState(false);
  const [providerSetupOpen, setProviderSetupOpen] = useState(false);
  const [selectedProviderId, setSelectedProviderId] = useState("");
  const providerSetupRef = useRef<HTMLDetailsElement>(null);
  const providerDetailsRef = useRef<HTMLDetailsElement>(null);
  // The provider facts live inside the collapsed Provider setup panel, so a
  // choice made from a model card must open it, or the click looks inert.
  const viewProvider = (id: string) => {
    setSelectedProviderId(id);
    setProviderSetupOpen(true);
    for (const panel of [providerSetupRef.current, providerDetailsRef.current]) if (panel) panel.open = true;
    const summary = providerDetailsRef.current?.querySelector("summary");
    summary?.scrollIntoView({ block: "nearest" });
    summary?.focus();
  };
  
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [modelName, setModelName] = useState("");
  const [modelSource, setModelSource] = useState("");
  const [modelPath, setModelPath] = useState("");
  const [probe, setProbe] = useState<ModelRow | null>(null);
  const [benchmarkResult, setBenchmarkResult] = useState<ModelRow | null>(null);
  const queryClient = useQueryClient();
  const providersQuery = useQuery({ queryKey: ["models", "providers"], queryFn: ({ signal }) => apiGet<{ providers?: unknown[] }>("/api/models", signal), retry: false });
  const localModelsQuery = useQuery({ queryKey: ["models", "local"], queryFn: ({ signal }) => apiGet<Record<string, unknown>>("/api/local-ai/models", signal), retry: false });
  const hardwareQuery = useQuery({ queryKey: ["models", "hardware"], queryFn: ({ signal }) => apiGet<Record<string, unknown>>("/api/local-ai/hardware", signal), retry: false });
  const policyQuery = useQuery({ queryKey: ["models", "policy"], queryFn: ({ signal }) => apiGet<Record<string, unknown>>("/api/model-policy", signal), retry: false });
  const setupQuery = useQuery({ queryKey: ["models", "setup"], queryFn: ({ signal }) => apiGet<Record<string, unknown>>("/api/local-ai/setup/status", signal), retry: false });
  const marketplaceQuery = useQuery({ queryKey: ["models", "marketplace"], queryFn: ({ signal }) => apiGet<Record<string, unknown>>("/api/local-ai/marketplace", signal), retry: false });
  const adaptersQuery = useQuery({ queryKey: ["models", "adapters"], queryFn: ({ signal }) => apiGet<Record<string, unknown>>("/api/local-ai/adapters", signal), retry: false });
  const benchmarksQuery = useQuery({
    queryKey: ["models", "benchmarks"],
    queryFn: ({ signal }) => apiGet<{ benchmarks?: unknown[] }>("/api/local-ai/benchmarks?limit=50", signal),
    retry: false,
  });
  const jobsQuery = useQuery({
    queryKey: ["models", "jobs", project],
    queryFn: ({ signal }) => apiGet<{ jobs?: unknown[] }>(`/api/local-ai/jobs?project=${enc(project)}&limit=12`, signal),
    retry: false,
    refetchInterval: query => modelRows(query.state.data, "jobs").some(job => !jobTerminal(job)) ? 1500 : false,
  });
  const providers = modelRows(providersQuery.data, "providers");
  const selectedProvider = providers.find(provider => String(provider.id ?? "") === selectedProviderId) ?? providers[0];
  const localModels = modelRows(localModelsQuery.data, "models");
  const jobs = modelRows(jobsQuery.data, "jobs");
  // A setup job that finishes while this screen is open has added or changed a
  // model, so the inventory behind it is stale until it is read again.
  const settledJobIds = useRef<Set<string> | null>(null);
  useEffect(() => {
    if (!jobsQuery.data) return;
    const settled = new Set(modelRows(jobsQuery.data, "jobs").filter(job => jobTerminal(job)).map(job => String(job.id ?? "")).filter(Boolean));
    const known = settledJobIds.current;
    settledJobIds.current = settled;
    if (!known || ![...settled].some(id => !known.has(id))) return;
    for (const key of ["local", "providers", "setup", "marketplace"]) void queryClient.invalidateQueries({ queryKey: ["models", key] });
  }, [jobsQuery.data, queryClient]);
  const catalog = modelRows(marketplaceQuery.data, "models");
  const adapters = modelRows(adaptersQuery.data, "adapters");
  const hardware = hardwareQuery.data ?? {};
  const policy = policyQuery.data ?? {};
  const setup = setupQuery.data ?? {};
  const loading = providersQuery.isLoading || localModelsQuery.isLoading;
  const mutation = useMutation({
    mutationFn: ({ path, body, method }: { path: string; body?: unknown; method?: "GET" | "POST" }) => method === "GET" ? apiGet<ModelRow>(path) : apiPost<ModelRow>(path, body ?? {}),
    onSuccess: async (result, variables) => {
      setError("");
      if (variables.path.endsWith("/probe")) setProbe(result);
      else if (variables.path.includes("/jobs/cancel")) setNotice("Cancellation request recorded by the backend.");
      else if (variables.path.includes("/setup/job")) { setNotice("Model setup job accepted. Progress will update from backend job records.");  }
      else if (variables.path.includes("/models/register")) { setNotice("Model metadata registered."); setModelName(""); setModelSource(""); setModelPath(""); }
      else if (variables.path.includes("/models/delete")) setNotice("Model removal request completed.");
      else if (variables.path.includes("/models/download")) setNotice("Model download request completed.");
      else if (variables.path.includes("/discover")) setNotice("Discovery response received from the backend.");
      else if (variables.path === "/api/local-ai/benchmark") { setBenchmarkResult(modelRecord(result.benchmark)); setNotice("Benchmark result received from the backend."); }
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["models", "providers"] }),
        queryClient.invalidateQueries({ queryKey: ["models", "local"] }),
        queryClient.invalidateQueries({ queryKey: ["models", "jobs"] }),
        queryClient.invalidateQueries({ queryKey: ["models", "marketplace"] }),
        queryClient.invalidateQueries({ queryKey: ["models", "setup"] }),
        queryClient.invalidateQueries({ queryKey: ["models", "benchmarks"] }),
      ]);
    },
    onError: (cause, variables) => { if (variables.path.endsWith("/probe")) setProbe(null); setNotice(""); setError(apiConnectionMessage(cause)); },
  });
  const allCards: (ModelRow & { _kind: "provider" | "local-model" })[] = [
    ...providers.map(item => ({ ...item, _kind: "provider" as const })),
    ...localModels.map(item => ({ ...item, _kind: "local-model" as const })),
  ];
  const visibleCards = allCards.filter(item => {
    const label = String(item.label ?? item.name ?? item.id ?? "");
    // Keep the category tabs aligned with the card status badge below. A configured
    // provider is available even when its fixture does not set `available: true`.
    const available = item.available === true || ["ready", "available", "installed", "downloaded", "configured"].includes(String(item.status ?? "").toLowerCase());
    const local = item._kind === "local-model" || item.local === true || ["local", "ollama", "llamacpp", "openvino-direct", "native-publisher"].includes(String(item.id ?? item.provider ?? "").toLowerCase());
    return (!query || `${label} ${item.provider ?? ""} ${item.status ?? ""}`.toLowerCase().includes(query.toLowerCase())) &&
      (tab === "All models" || tab === "Configured" && available || tab === "Local" && local || tab === "Setup needed" && !available);
  });
  const refresh = () => { void queryClient.invalidateQueries({ queryKey: ["models"] }); };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!modelName.trim()) return;
    mutation.mutate({ path: "/api/local-ai/models/register", body: { name: modelName.trim(), provider: "local", source_url: modelSource.trim(), local_path: modelPath.trim(), metadata: {} } });
  };
  const requestProbe = (model: ModelRow) => {
    const id = String(model.id ?? ""); if (!id) return;
    setProbe({ id, name: model.name, pending: true });
    mutation.mutate({ path: `/api/local-ai/models/${enc(id)}/probe`, method: "GET" });
  };
  const setupModel = (item: ModelRow) => {
    const name = String(modelRecord(item.metadata).model ?? "");
    if (!name) { setError("This catalog record does not include a supported model identifier."); return; }
    const confirmation = `Queue local model setup for ${name}? ${allowNetwork ? "Network downloads are explicitly enabled for this request." : "Network downloads remain disabled."}`;
    if (!window.confirm(confirmation)) return;
    mutation.mutate({ path: "/api/local-ai/models/setup/job", body: { task: "chat", model: name, allow_network: allowNetwork, project } });
  };
  const benchmarkModel = (item: ModelRow) => {
    const id = String(item.id ?? "");
    if (!id) return;
    const provider = providers.find(candidate => String(candidate.id ?? "") === String(item.provider ?? ""));
    if (provider?.local === false) { setError("This model is configured with an external provider. Benchmarking is disabled here to avoid sending a prompt without an explicit provider-consent flow."); return; }
    if (!window.confirm(`Run the backend benchmark for ${String(item.name ?? id)}? It sends a short fixed test prompt to this model and records timing and hardware details.`)) return;
    setError(""); setNotice(""); setBenchmarkResult(null);
    mutation.mutate({ path: "/api/local-ai/benchmark", body: { model_id: id, prompt: "Hello OpenAgent" } });
  };
  const removeModel = (model: ModelRow) => {
    const id = String(model.id ?? ""); if (!id) return;
    const name = String(model.name ?? id);
    const deleteFile = window.confirm(`Remove ${name} and delete its managed file if it is inside the OpenAgent model store? Choose Cancel to keep the file and unregister only.`);
    if (!window.confirm(`Confirm removal of ${name}? Dependent resources may prevent this operation.`)) return;
    mutation.mutate({ path: "/api/local-ai/models/delete", body: { model_id: id, delete_file: deleteFile } });
  };
  const hardwareFacts = [hardware.system && hardware.machine ? `${String(hardware.system)} · ${String(hardware.machine)}` : hardware.system ?? hardware.machine, hardware.cpu_count != null ? `${String(hardware.cpu_count)} CPU cores` : null, hardware.ram_gb != null ? `${String(hardware.ram_gb)} GB memory` : null, modelRecord(hardware.gpu).available === true ? `GPU · ${String(modelRecord(hardware.gpu).adapter ?? "Detected")}` : null].filter(Boolean);
  const recommendations = modelRecord(setup.recommended);
  const runtimeEntries = [["Ollama", modelRecord(setup.ollama)], ["llama.cpp", modelRecord(setup.llamacpp)]] as const;
  return (
    <motion.div className="page" {...pageMotion}>
      <div className={`models-heading${""}`}><PageHeading title="Models" subtitle="Choose the right model for each task." /><div className={undefined}><details ref={providerSetupRef} className="models-advanced-tools" open={panel !== "Inventory" || providerSetupOpen} onToggle={event => { if (panel === "Inventory") setProviderSetupOpen(event.currentTarget.open); }}><summary className="btn sm primary">{"Provider setup"}</summary><div className="models-advanced-panel"><label className="models-network-choice"><input type="checkbox" checked={allowNetwork} onChange={event => setAllowNetwork(event.target.checked)} /><span>Allow network for model downloads and setup</span></label><div className="row"><button className="btn sm" type="button" onClick={refresh} disabled={loading}>Refresh</button><button className="btn sm" type="button" onClick={() => { setError(""); setNotice(""); mutation.mutate({ path: "/api/models/discover", body: {} }); }} disabled={mutation.isPending}>Discover models</button></div><div className="models-advanced-tabs"><Tabs items={modelPanels} selected={panel} onSelect={setPanel} /></div><details ref={providerDetailsRef} className="model-provider-details"><summary><span><strong>Provider availability</strong><small>Live status and setup details</small></span><span className="caption">{providersQuery.isSuccess ? providers.length : "—"}</span></summary><div className="model-provider-list">{providersQuery.isError ? <p className="caption" role="alert">{apiConnectionMessage(providersQuery.error)}</p> : providers.map(provider => <button className="list-row" type="button" aria-pressed={String(selectedProvider?.id ?? "") === String(provider.id ?? "")} key={String(provider.id)} onClick={() => setSelectedProviderId(String(provider.id ?? ""))}><Icon icon={provider.available === true ? Cpu : CloudOff}/><span className="flex1 small">{String(provider.label ?? provider.id)} · {provider.available === true ? "Available" : provider.available === false ? "Unavailable" : "Not reported"}</span></button>)}</div>{selectedProvider && <div className="model-provider-facts"><div className="settings-line"><span className="flex1">Default model</span><span>{String(selectedProvider.default_model ?? "Not configured")}</span></div><div className="settings-line"><span className="flex1">Readiness</span><span>{selectedProvider.default_model_ready === true ? "Ready" : selectedProvider.default_model_ready === false ? "Not installed" : "Not reported"}</span></div><div className="settings-line"><span className="flex1">Network</span><span>{selectedProvider.network === true ? "Enabled" : selectedProvider.network === false ? "Disabled" : "Not reported"}</span></div>{Array.isArray(selectedProvider.installed_models) && selectedProvider.installed_models.length > 0 && <div className="section-space"><strong className="caption">Installed with provider</strong>{selectedProvider.installed_models.map((model, index) => <div className="list-row small" key={`${String(model)}-${index}`}>{String(model)}</div>)}</div>}</div>}</details></div></details></div></div>
      {(error || notice) && <div className="card padded section-space" role={error ? "alert" : "status"}>{error || notice}</div>}
      
      <div className="models-shell">
        <div>
          {panel === "Inventory" && <>
            <div className="models-filterbar"><Tabs items={modelTabs} selected={tab} onSelect={setTab} /><div className="row" style={{ gridColumn: 1, width: "100%", gap: 10, alignItems: "center" }}><label className="search-field" style={undefined}><Icon icon={Search} /><input value={query} onChange={event => setQuery(event.target.value)} placeholder="Search models…" aria-label="Search models" /></label></div></div>
            {loading ? <div className="card padded" role="status">Loading provider and local model inventory…</div> : visibleCards.length ? visibleCards.map((item, index) => {
              const local = item._kind === "local-model";
              const label = String(item.label ?? item.name ?? item.id ?? "Model");
              const remoteSource = /^https?:\/\//i.test(String(item.source_url ?? ""));
              const localPath = typeof item.local_path === "string" && item.local_path.length > 0;
              const sourceUrl = typeof item.source_url === "string" && item.source_url.length > 0;
              const provider = providers.find(candidate => String(candidate.id ?? "") === String(item.provider ?? ""));
              const available = item.available === true || ["ready", "available", "installed", "downloaded", "configured"].includes(String(item.status ?? "").toLowerCase());
              const statusText = item.available === true ? "Available" : item.available === false ? "Unavailable" : String(item.status ?? "Status not reported");
              const capabilities = Array.isArray(item.capabilities) ? item.capabilities.filter((value): value is string => typeof value === "string") : [];
              const locationLabel = local ? `Local model · ${String(provider?.label ?? item.provider ?? "provider not reported")}` : `${item.local === true ? "Local provider" : item.local === false ? "External provider" : "Provider"} · ${String(item.id ?? "unknown")}`;
              const description = String(item.description ?? item.privacy_warning ?? (local ? "Registered model metadata and runtime state from the backend." : "Provider availability and default model from the backend."));
              
              const fixtureCaps = capabilities;
              
              
              return <article className="card model-row" key={`${item._kind}-${String(item.id ?? index)}`}>
                <div className={`square-icon ${available ? "green" : "orange"}`}><Icon icon={Cpu}/></div>
                <div className="model-row-copy"><div className="model-row-title"><h3>{label}</h3><span className={`tag ${available ? "green" : "orange"}`}>{statusText}</span>{local && localPath && available && <span className="tag blue">Installed</span>}</div><p>{description}</p>{fixtureCaps.length > 0 && <div className="model-capabilities">{fixtureCaps.slice(0, 5).map(capability => <span className="tag" key={capability}>{capability}</span>)}</div>}<p className="caption">{`${locationLabel}${typeof item.default_model === "string" ? ` · Default model: ${item.default_model}` : ""}${typeof item.size_bytes === "number" ? ` · ${(item.size_bytes / 1024 ** 3).toFixed(2)} GB` : ""}`}</p></div>
                <div className="model-actions">{!local ? <button className="btn primary" type="button" onClick={() => viewProvider(String(item.id ?? ""))}>View provider</button> : <><button className="btn primary" type="button" onClick={() => localPath ? requestProbe(item) : (() => { const id = String(item.id ?? "");  if (id && sourceUrl && (!remoteSource || allowNetwork) && window.confirm(`Download ${label}? ${remoteSource ? "This contacts the configured remote source; network consent is enabled for this request." : "This copies from the registered local source path."}`)) mutation.mutate({ path: "/api/local-ai/models/download", body: { model_id: id, allow_network: allowNetwork } }); })()} disabled={mutation.isPending || (!localPath && (!sourceUrl || (remoteSource && !allowNetwork)))}>{localPath ? "Probe model" : "Download model"}</button><details className="model-row-more"><summary className="btn sm">Model actions</summary><div className="model-row-more-actions">{localPath && providersQuery.isSuccess && provider?.local !== false && <button className="btn sm" type="button" onClick={() => benchmarkModel(item)} disabled={mutation.isPending}>Benchmark</button>}{localPath && <button className="btn danger sm" type="button" onClick={() => removeModel(item)} disabled={mutation.isPending}>Remove</button>}{!localPath && <button className="btn sm" type="button" onClick={() => requestProbe(item)} disabled={mutation.isPending}>Probe</button>}</div></details></>}</div>
              </article>;
            }) : providersQuery.isError || localModelsQuery.isError ? <Disconnected icon={Cpu} title="Model inventory unavailable" offline detail={apiConnectionMessage(providersQuery.error ?? localModelsQuery.error)} /> : loadState(providersQuery, localModelsQuery) ?? <div className="empty" role="status"><Icon icon={Search} size="lg"/><h3>{query ? "No models found" : `No ${tab.toLowerCase()} entries`}</h3><p>{query ? "Try another search term or model category." : "No matching provider or local model records were returned by the backend."}</p></div>}
            {probe && <section className="card padded section-space" aria-label="Model probe result"><div className="row between"><strong>{String(probe.name ?? probe.id ?? "Model probe")}</strong><span className="caption">{probe.pending ? "Checking…" : String(probe.status ?? "Response received")}</span></div>{!probe.pending && <div className="caption section-space">File {probe.exists === true ? "present" : probe.exists === false ? "missing" : "status not reported"} · Checksum {probe.checksum_valid === true ? "verified" : probe.checksum_valid === false ? "mismatch" : "not available"} · Dependencies {Array.isArray(probe.dependents) ? probe.dependents.length : "not reported"} · Tools {Array.isArray(probe.tools) ? probe.tools.length : "not reported"}</div>}</section>}
            {benchmarkResult && <section className="card padded section-space" aria-label="Model benchmark result"><div className="row between"><strong>Backend benchmark</strong><span className="caption">{String(benchmarkResult.created_at ?? "Completed")}</span></div><div className="settings-line"><span className="flex1">Model / provider</span><span>{String(benchmarkResult.model ?? "Not reported")} · {String(benchmarkResult.provider ?? "Not reported")}</span></div><div className="settings-line"><span className="flex1">Generation time</span><span>{benchmarkResult.duration_ms == null ? "Not reported" : `${String(benchmarkResult.duration_ms)} ms`}</span></div><div className="settings-line"><span className="flex1">Output throughput</span><span>{benchmarkResult.tokens_per_second == null ? "Not reported" : `${String(benchmarkResult.tokens_per_second)} tokens/s`}</span></div><div className="settings-line"><span className="flex1">Prompt / output tokens</span><span>{String(benchmarkResult.prompt_tokens ?? "Not reported")} / {String(benchmarkResult.output_tokens ?? "Not reported")}</span></div></section>}
            <details className="card padded section-space"><summary>Routing policy</summary><div className="settings-line"><span className="flex1">Routing</span><strong>{String(policy.routing_policy ?? (policyQuery.isSuccess ? "Not reported" : "—"))}</strong></div><div className="settings-line"><span className="flex1">Fallback</span><strong>{String(policy.fallback_policy ?? (policyQuery.isSuccess ? "Not reported" : "—"))}</strong></div><div className="caption">Policy is read-only here; the backend remains authoritative.</div></details>
          </>}
          {panel === "Setup activity" && <div className="section-space">{jobsQuery.isLoading ? <p role="status">Loading setup activity…</p> : jobsQuery.isError ? <div role="alert">{apiConnectionMessage(jobsQuery.error)}</div> : jobs.length ? jobs.map(job => <article className="card padded section-space" key={String(job.id)}><div className="row between"><div><strong>{String(job.model_name ?? job.model ?? "Model setup")}</strong><p className="caption">{String(job.current_step ?? job.kind ?? "Setup job")} · {String(job.status ?? "Status not reported")}</p></div><span className="caption">{job.progress == null ? "Progress not reported" : `${String(job.progress)}%`}</span></div>{job.error != null && <p className="caption" role="alert">{String(job.error)}</p>}{!jobTerminal(job) && <button className="btn danger sm section-space" type="button" onClick={() => { if (window.confirm("Cancel this model setup job?")) mutation.mutate({ path: "/api/local-ai/jobs/cancel", body: { job_id: job.id } }); }} disabled={mutation.isPending || job.cancel_requested === true}>Cancel job</button>}</article>) : loadState(jobsQuery) ?? <Disconnected icon={FileClock} title="No setup jobs" detail="The backend has no recorded model setup jobs for this project." />}</div>}
          {panel === "Setup activity" && <section className="card padded section-space" aria-label="Model benchmark history">
            <div className="row between"><h3>Recent benchmark history</h3><span className="caption">Stored by this installation</span></div>
            {benchmarksQuery.isLoading ? <p role="status">Loading benchmark history…</p> : benchmarksQuery.isError ? <p role="alert">Benchmark history is unavailable: {apiConnectionMessage(benchmarksQuery.error)}</p> : modelRows(benchmarksQuery.data, "benchmarks").length ? modelRows(benchmarksQuery.data, "benchmarks").map(item => <article className="card padded section-space" key={String(item.id)}>
              <div className="row between"><div><strong>{String(item.model ?? item.model_id ?? "Local model")}</strong><p className="caption">{String(item.provider ?? "Provider not reported")} · {String(item.created_at ?? "Time not reported")}</p></div><span className="tag green">Measured</span></div>
              <div className="settings-line"><span className="flex1">Generation time</span><span>{item.duration_ms == null ? "Not reported" : `${String(item.duration_ms)} ms`}</span></div>
              <div className="settings-line"><span className="flex1">Output throughput</span><span>{item.tokens_per_second == null ? "Not reported" : `${String(item.tokens_per_second)} tokens/s`}</span></div>
              <div className="settings-line"><span className="flex1">Prompt / output tokens</span><span>{String(item.prompt_tokens ?? "Not reported")} / {String(item.output_tokens ?? "Not reported")}</span></div>
              <p className="caption section-space">Recorded by this local installation. Prompt and generated text are not included in this history.</p>
            </article>) : loadState(benchmarksQuery) ?? <Disconnected icon={Activity} title="No benchmark history" detail="This installation has not recorded any local model benchmark runs." />}
          </section>}
          {panel === "Marketplace & runtime" && <div className="section-space">
            <div className="card padded section-space"><div className="row between"><h3>Local runtime</h3></div>{runtimeEntries.map(([name, runtime]) => <div className="settings-line" key={name}><span className="flex1"><strong>{name}</strong><small>{runtime.server_available === true ? "Server responding" : runtime.available === true ? "Installed; server not responding" : runtime.available === false ? "Not installed" : "Availability not reported"}</small></span><span className="caption">{runtime.model_ready === true ? `Ready · ${String(runtime.selected_model ?? runtime.model ?? "model")}` : runtime.model_ready === false ? "Model not ready" : "Readiness not reported"}</span></div>)}{hardwareFacts.length > 0 ? <p className="caption section-space">{hardwareFacts.join(" · ")}</p> : hardwareQuery.isError ? <p role="alert">Hardware status unavailable: {apiConnectionMessage(hardwareQuery.error)}</p> : null}</div>
            <div className="card padded section-space"><h3>Setup catalog</h3>{marketplaceQuery.isError ? <p role="alert">{apiConnectionMessage(marketplaceQuery.error)}</p> : catalog.length ? catalog.filter(item => !query || `${item.name ?? ""} ${item.id ?? ""} ${item.provider ?? ""}`.toLowerCase().includes(query.toLowerCase())).map(item => <div className="settings-line" key={String(item.id)}><span className="flex1"><strong>{String(item.name ?? item.id ?? "Model")}</strong><small>{String(modelRecord(item.metadata).model ?? "No direct setup identifier")}{modelRecord(item.metadata).ram_gb != null ? ` · ${String(modelRecord(item.metadata).ram_gb)} GB RAM` : ""}</small></span><button className="btn sm" type="button" disabled={mutation.isPending || !modelRecord(item.metadata).model} onClick={() => setupModel(item)}>Queue setup</button></div>) : loadState(marketplaceQuery) ?? <p className="caption">No catalog entries returned by the backend.</p>}</div>
            <form className="card padded section-space" onSubmit={submit}><h3>Register local model</h3><p className="caption">Registration saves metadata only; it does not download files or contact a source URL.</p><label className="demo-form-field">Model name<input className="input" required maxLength={180} value={modelName} onChange={event => setModelName(event.target.value)} /></label><label className="demo-form-field">Local path<input className="input" value={modelPath} onChange={event => setModelPath(event.target.value)} /></label><label className="demo-form-field">Source URL (optional)<input className="input" type="url" value={modelSource} onChange={event => setModelSource(event.target.value)} placeholder="https://…" /></label><button className="btn primary" type="submit" disabled={mutation.isPending || !modelName.trim()}>Register model</button></form>
            <div className="card padded section-space"><h3>Role recommendations</h3>{Object.keys(recommendations).length ? Object.entries(recommendations).map(([role, model]) => <div className="settings-line" key={role}><span className="flex1">{role.replaceAll("_", " ")}</span><strong>{String(model)}</strong></div>) : loadState(setupQuery) ?? <p className="caption">No recommendations reported.</p>}<div className="settings-line"><span className="flex1">Acceleration adapters</span><strong>{adaptersQuery.isError ? "Unavailable" : adaptersQuery.isLoading ? "—" : adapters.length}</strong></div>{adapters.map((adapter, index) => <p className="caption" key={String(adapter.id ?? index)}>{String(adapter.label ?? adapter.name ?? adapter.id ?? "Adapter")} · {String(adapter.status ?? (adapter.available === true ? "Available" : adapter.available === false ? "Unavailable" : "Status not reported"))}</p>)}</div>
          </div>}
        </div>
        <aside className="model-info-side">
          <section className="card model-guidance-card"><div className="row"><div className="square-icon violet"><Icon icon={Sparkles}/></div><h3>Find the right model</h3></div>
            <p className="muted small model-guidance-intro">Choose based on actual availability, supported tools and privacy requirements.</p>
            <div className="model-usecase-list" aria-label="Model selection guidance">
              {[[MessageCircle, "Everyday chat"], [Code2, "Development and code"], [BookOpen, "Long documents"], [LockKeyhole, "Local privacy"], [Brain, "Reasoning tasks"]].map(([Glyph, label]) => <div className="list-row model-usecase" key={String(label)}><Icon icon={Glyph as LucideIcon}/><span className="flex1 small">{String(label)}</span></div>)}
            </div>
            {Object.entries(recommendations).length > 0 && <div className="model-recommendations"><strong className="caption">Role recommendations from setup service</strong>{Object.entries(recommendations).map(([role, value]) => <div className="settings-line" key={role}><span className="flex1">{role.replaceAll("_", " ")}</span><strong>{String(value)}</strong></div>)}</div>}
          </section>
          <section className="card model-guidance-card"><h3>Privacy reminder</h3>
            <p className="muted small model-privacy-copy">Remote models may send data to external providers. Check your project settings before connecting.</p>
            <button className="btn sm section-space" type="button" data-nav="settings">Privacy settings</button>
          </section>
        </aside>
      </div>
      
    </motion.div>
  );
}





