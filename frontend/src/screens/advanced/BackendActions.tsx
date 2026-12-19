import { advancedQueryKeys } from '../../api/queryKeys/advanced';
import { activeProject } from '../operations/modelsModel';
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { enc, apiConnectionMessage, apiGet as backendGet, type JsonRecord, errorMessage } from "../../api/client";
import { ActionResult, apiPost, rowsOf } from './common';

export function BackendActions({ route, tab, data }: { route: string; tab: string; data?: Record<string, JsonRecord> }) {
  const project = activeProject();
  const queryClient = useQueryClient();
  const actionContextRef = useRef({ route, tab, project });
  actionContextRef.current = { route, tab, project };
  const [values, setValues] = useState<Record<string, string>>({});
  const [message, setMessage] = useState("");
  const [simulationJob, setSimulationJob] = useState("");
  const [simulationProject, setSimulationProject] = useState("");
  const [resultContext, setResultContext] = useState<{ route: string; tab: string; project: string } | null>(null);
  const simulationStatus = useQuery({
    queryKey: ["science-simulation-job", project, simulationJob],
    queryFn: ({ signal }) => backendGet(`/api/science/simulations/job?project=${enc(project)}&id=${enc(simulationJob)}`, signal),
    enabled: !!simulationJob && simulationProject === project,
    refetchInterval: query => ["completed", "failed", "cancelled", "dead_lettered"].includes(String((query.state.data?.job as JsonRecord | undefined)?.state ?? "")) ? false : 2000,
  });
  useEffect(() => {
    if ((simulationStatus.data?.job as JsonRecord | undefined)?.state === "completed") {
      void queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route(route) });
    }
  }, [simulationStatus.data?.job, queryClient, route, project]);
  const [oneTimeKey, setOneTimeKey] = useState("");
  const [allowExternal, setAllowExternal] = useState(false);
  const [selectedScopes, setSelectedScopes] = useState<string[]>([]);
  const [activateWebhook, setActivateWebhook] = useState(false);
  const [confirmWebhookActivation, setConfirmWebhookActivation] = useState(false);
  useEffect(() => { setValues({}); setMessage(""); setOneTimeKey(""); setAllowExternal(false); setSelectedScopes([]); setActivateWebhook(false); setConfirmWebhookActivation(false); setSimulationJob(""); setSimulationProject(""); setResultContext(null); }, [route, tab, project]);
  const isCurrentAction = (context: { route: string; tab: string; project: string }) =>
    actionContextRef.current.route === context.route && actionContextRef.current.tab === context.tab && actionContextRef.current.project === context.project;
  const mutation = useMutation({
    mutationFn: ({ path, body }: { path: string; body: unknown; route: string; tab: string; project: string }) => apiPost(path, body),
    onSuccess: async (result, variables) => {
      if (!isCurrentAction(variables)) {
        await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route(variables.route) });
        return;
      }
      setMessage("The backend accepted the request.");
      if (variables.path === "/api/science/simulations/queue" && result.job && typeof result.job === "object") {
        setSimulationJob(String((result.job as JsonRecord).id ?? "")); setSimulationProject(variables.project);
        setMessage("Simulation queued.");
      }
      if (variables.path === "/api/science/simulations/cancel") {
        const state = String((result.job as JsonRecord | undefined)?.state ?? "unknown");
        setMessage(`Simulation: ${state}.`);
        await queryClient.invalidateQueries({ queryKey: ["science-simulation-job", variables.project, simulationJob] });
      }
      const key = result.api_key as JsonRecord | undefined;
      if (variables.path === "/api/developer/api-keys" && key && typeof (key.key ?? key.token) === "string") setOneTimeKey(String(key.key ?? key.token));
      // A repeat click must not issue a second live key and discard the token just shown.
      if (variables.path === "/api/developer/api-keys") { setValues((current) => ({ ...current, label: "" })); setSelectedScopes([]); }
      if (route === "vault") setValues((current) => ({ ...current, secret: "", passphrase: "" }));
      setResultContext({ route: variables.route, tab: variables.tab, project: variables.project });
      await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route(variables.route) });
    },
    onError: (error, variables) => { if (isCurrentAction(variables)) setMessage(apiConnectionMessage(error)); },
  });
  const mutateAction = (action: { path: string; body: unknown }) => {
    setMessage(""); setOneTimeKey(""); setResultContext(null);
    return mutation.mutate({ ...action, route, tab, project });
  };
  // The last request's result belongs to the screen and tab that sent it.
  const resetMutation = mutation.reset;
  useEffect(() => { resetMutation(); setResultContext(null); }, [route, tab, project, resetMutation]);
  const update = (key: string, value: string) => {
    if (route === "scraper" && key === "url") setAllowExternal(false);
    setValues((current) => ({ ...current, [key]: value }));
  };
  // `required` is per field, because marking every input required made four of
  // these forms impossible to submit. A required empty input fails the
  // browser's own validation, which fires no submit event at all: the button
  // did nothing, no request was made and no message appeared, including on
  // fields the backend treats as optional and one labelled "(optional)".
  // Each call below passes false wherever the submit control's own disabled
  // guard does not demand the value.
  const field = (key: string, label: string, type = "text", placeholder = "", required = true) => <label className="demo-form-field" key={key}>{label}<input className="input" type={type} value={values[key] ?? ""} placeholder={placeholder} onChange={(event) => update(key, event.target.value)} required={required} /></label>;
  const submit = (event: FormEvent, path: string, body: JsonRecord) => {
    event.preventDefault();
    if (route === "scraper" && !window.confirm(allowExternal ? "Submit this extraction request with external network permission? The server still applies egress and robots rules." : "Submit this extraction request? External access remains disabled and server policy still applies.")) return;
    setMessage(""); setOneTimeKey(""); setResultContext(null); mutateAction({ path, body });
  };
  let form: React.ReactNode = null;

  const availableScopes = rowsOf(data?.scopes?.scopes).filter(scope => typeof scope.scope === "string");
  if (route === "developer" && tab === "API keys") form = <form onSubmit={(event) => submit(event, "/api/developer/api-keys", { label: values.label?.trim(), scopes: selectedScopes })}>{field("label", "Key label", "text", "CI integration")}
    {!availableScopes.length ? <p className="caption" role="status">The permission catalogue could not be read, so there is nothing to choose a key&apos;s scopes from and a key cannot be created here. It is served by /api/auth/scopes, which this credential needs either developer:read or settings:read to reach.</p> : <fieldset className="p-record-section"><legend>Permissions</legend><div className="p-record-sections">{availableScopes.map((item) => { const scope = String(item.scope); return <label className="row" key={scope}><input type="checkbox" checked={selectedScopes.includes(scope)} onChange={(event) => setSelectedScopes((current) => event.target.checked ? [...current, scope] : current.filter((value) => value !== scope))} /><span><strong>{scope}</strong><span className="caption">{String(item.description ?? "")}</span></span></label>; })}</div></fieldset>}
    <p className="caption">Choose the minimum permissions needed. The token is returned once and cannot be retrieved later.</p><button className="btn primary" disabled={mutation.isPending || !values.label?.trim() || !selectedScopes.length || !availableScopes.length}>{mutation.isPending ? "Creating…" : "Create API key"}</button>{oneTimeKey && <label className="demo-form-field">New API token (shown once)<input className="input" type="password" autoComplete="new-password" readOnly value={oneTimeKey} onFocus={(event) => event.currentTarget.select()} /></label>}</form>;
  if (route === "developer" && tab === "Webhooks") form = <form onSubmit={(event) => submit(event, "/api/developer/webhooks", { event: values.event?.trim() || "*", target_url: values.target_url?.trim(), enabled: activateWebhook, secret_hint: "", metadata: {} })}>{field("event", "Event pattern", "text", "openagent.task.completed", false)}{field("target_url", "Target URL", "url", "https://example.org/webhook")}
    <label className="row"><input type="checkbox" checked={activateWebhook} onChange={(event) => { setActivateWebhook(event.target.checked); setConfirmWebhookActivation(false); }} />Enable immediately for matching future events</label>
    {activateWebhook && <label className="row"><input type="checkbox" checked={confirmWebhookActivation} onChange={(event) => setConfirmWebhookActivation(event.target.checked)} />I understand this can cause outbound requests to the target URL.</label>}
    <p className="caption">Disabled by default. Registration never sends a test request. Registered webhooks can be edited or disabled below; outbound delivery still requires explicit approval.</p><button className="btn primary" disabled={mutation.isPending || !values.target_url?.trim() || (activateWebhook && !confirmWebhookActivation)}>{mutation.isPending ? "Registering…" : "Register webhook"}</button></form>;
  if (route === "developer" && tab === "MCP") form = <form onSubmit={(event) => {
    event.preventDefault();
    try {
      const args = JSON.parse(values.args ?? "[]") as unknown;
      if (!Array.isArray(args) || args.some((arg) => typeof arg !== "string")) throw new Error("Arguments must be a JSON array of strings.");
      setMessage("");
      mutateAction({ path: "/api/developer/mcp/servers", body: { name: values.name?.trim(), command: values.command?.trim(), args, env: {}, enabled: false, metadata: {} } });
    } catch (error) { setMessage(errorMessage(error, "Enter command arguments as a JSON string array.")); }
  }}><p className="caption">Register a disabled definition. This does not execute the command. Environment variables and secret values are intentionally not accepted here.</p>{field("name", "Server name")}{field("command", "Executable command")}
    <label className="demo-form-field">Arguments (JSON string array)<textarea className="input" rows={3} value={values.args ?? "[]"} onChange={(event) => update("args", event.target.value)} placeholder='["--stdio"]' /></label>
    <button className="btn primary" disabled={mutation.isPending || !values.name?.trim() || !values.command?.trim()}>{mutation.isPending ? "Registering…" : "Register disabled server"}</button></form>;
  if (route === "science" && tab === "Experiments") form = <form onSubmit={(event) => {
    event.preventDefault();
    try {
      const candidates = JSON.parse(values.candidates ?? "") as unknown;
      if (!Array.isArray(candidates) || candidates.some((candidate) => !candidate || typeof candidate !== "object" || Array.isArray(candidate))) throw new Error("Enter a JSON array of candidate parameter objects.");
      setMessage("");
      mutateAction({ path: "/api/science/experiments", body: { goal: values.goal?.trim(), candidates } });
    } catch (error) { setMessage(errorMessage(error, "Candidate parameters must be a JSON array.")); }
  }}><p className="caption">The backend stores this proposal as proposed; it is not an executed experiment run.</p>{field("goal", "Research question", "text", "Describe what you want to investigate")}<label className="demo-form-field">Candidate parameter objects<textarea className="input" rows={4} value={values.candidates ?? ""} onChange={(event) => update("candidates", event.target.value)} placeholder={'[{"temperature_c": 40}]'} required /></label><button className="btn primary" disabled={mutation.isPending || !values.goal?.trim() || !values.candidates?.trim()}>{mutation.isPending ? "Requesting proposal…" : "Generate experiment proposal"}</button><div className="section-space">{field("wavelength_min", "Minimum wavelength (nm)", "number", "400", false)}{field("wavelength_max", "Maximum wavelength (nm)", "number", "700", false)}{field("points", "Spectrum points", "number", "101", false)}<button type="button" className="btn" disabled={mutation.isPending} onClick={() => mutateAction({ path: "/api/science/simulations", body: { project, parameters: { wavelength_min: Number(values.wavelength_min || 400), wavelength_max: Number(values.wavelength_max || 700), points: Number(values.points || 101) } } })}>Run simulated spectrum</button><button type="button" className="btn" disabled={mutation.isPending} onClick={() => mutateAction({ path: "/api/science/simulations/queue", body: { project, parameters: { wavelength_min: Number(values.wavelength_min || 400), wavelength_max: Number(values.wavelength_max || 700), points: Number(values.points || 101) } } })}>Queue simulated spectrum</button>{simulationJob && <span className="caption" role="status">Simulation: {String((simulationStatus.data?.job as JsonRecord | undefined)?.state ?? "loading")}</span>}{simulationJob && <button type="button" className="btn" disabled={mutation.isPending || !["queued", "running"].includes(String((simulationStatus.data?.job as JsonRecord | undefined)?.state ?? ""))} onClick={() => mutateAction({ path: "/api/science/simulations/cancel", body: { project, job_id: simulationJob } })}>Cancel queued simulation</button>}{field("camera_width", "Camera width", "number", "32", false)}{field("camera_height", "Camera height", "number", "32", false)}{field("exposure_ms", "Exposure (ms)", "number", "10", false)}<button type="button" className="btn" disabled={mutation.isPending} onClick={() => mutateAction({ path: "/api/science/simulations", body: { project, instrument: "camera", parameters: { width: Number(values.camera_width || 32), height: Number(values.camera_height || 32), exposure_ms: Number(values.exposure_ms || 10) } } })}>Run simulated camera</button><p className="caption">Simulated measurements are saved locally.</p></div></form>;
  if (route === "science" && tab === "Reports") form = <form onSubmit={(event) => submit(event, "/api/science/execute", { code: values.code ?? "", project, approved: values.approved === "true", timeout_seconds: 10, memory_limit_mb: 512, retries: 0 })}><label className="demo-form-field">Python source<textarea className="input" rows={8} value={values.code ?? ""} onChange={(event) => update("code", event.target.value)} placeholder="print(1 + 1)" required /></label><p className="caption">Runs only after explicit approval using the backend's policy-checked bounded runner. Source code is not saved; the actual result and source hash are kept in this project's history.</p><label className="row"><input type="checkbox" checked={values.approved === "true"} onChange={(event) => update("approved", event.target.checked ? "true" : "false")} />I reviewed this Python source and approve one bounded local execution.</label><button className="btn primary" disabled={mutation.isPending || !values.code?.trim() || values.approved !== "true"}>{mutation.isPending ? "Running approved code…" : "Run approved code"}</button></form>;
  if (route === "scraper" && tab === "New extraction") form = <form onSubmit={(event) => submit(event, "/api/scraper/scrape", { url: values.url?.trim(), project, respect_robots: true, ingest: values.ingest === "true", allow_external: allowExternal })}>{field("url", "Website URL", "url", "https://example.org/page")}<label className="demo-form-field">Knowledge ingestion<select className="select" value={values.ingest ?? "false"} onChange={(event) => update("ingest", event.target.value)}><option value="false">Do not ingest</option><option value="true">Ingest extracted content</option></select></label><label className="row"><input type="checkbox" checked={allowExternal} onChange={(event) => setAllowExternal(event.target.checked)} />I approve an external network request for this URL.</label><p className="caption">Robots rules are respected. The extraction will only be sent after you submit this form.</p><button className="btn primary" disabled={mutation.isPending || !values.url?.trim()}>{mutation.isPending ? "Requesting extraction…" : "Run extraction"}</button></form>;
  if (route === "scraper" && tab === "Jobs") form = <form onSubmit={(event) => submit(event, "/api/scraper/schedule", { url: values.url?.trim(), label: values.label?.trim() ?? "", interval_hours: Number(values.interval_hours || 24), project, allow_external: allowExternal })}>{field("url", "Website URL", "url", "https://example.org/page")}{field("label", "Job label", "text", "Optional label", false)}{field("interval_hours", "Repeat interval (hours)", "number", "24", false)}<label className="row"><input type="checkbox" checked={allowExternal} onChange={(event) => setAllowExternal(event.target.checked)} />I approve recurring external network requests for this URL.</label><button className="btn primary" disabled={mutation.isPending || !values.url?.trim()}>{mutation.isPending ? "Scheduling…" : "Schedule extraction"}</button></form>;
  if (route === "finetune" && tab === "Datasets") form = <form onSubmit={(event) => submit(event, "/api/finetune/datasets", { name: values.name?.trim(), description: values.description ?? "", format: "jsonl", project })}>{field("name", "Dataset name", "text", "Training dataset")}{field("description", "Description", "text", "", false)}<button className="btn primary" disabled={mutation.isPending || !values.name?.trim()}>{mutation.isPending ? "Creating…" : "Create dataset"}</button></form>;
  if (route === "finetune" && tab === "Jobs") form = <form onSubmit={(event) => submit(event, "/api/finetune/jobs", { dataset_id: values.dataset_id?.trim(), base_model: values.base_model?.trim(), method: "lora", project })}>{field("dataset_id", "Dataset ID", "text", "Use an ID from the loaded dataset list")}{field("base_model", "Base model", "text", "Model identifier")}<p className="caption">Starting this job asks the backend to create a fine-tuning job. It does not imply that training has started.</p><button className="btn primary" disabled={mutation.isPending || !values.dataset_id?.trim() || !values.base_model?.trim()}>{mutation.isPending ? "Submitting…" : "Create training job"}</button></form>;
  if (route === "engine" && tab === "Plans") form = <form onSubmit={(event) => submit(event, "/api/compute/plan", { task: values.task?.trim(), model: values.model?.trim() ?? "", allow_external: allowExternal, target_latency_ms: Number(values.target_latency_ms || 0), memory_budget_gb: Number(values.memory_budget_gb || 0), require_streaming: values.require_streaming === "true" })}>{field("task", "Task type", "text", "chat, code, embeddings…")}{field("model", "Preferred model (optional)", "text", "Model identifier", false)}{field("target_latency_ms", "Target latency (ms)", "number", "0", false)}{field("memory_budget_gb", "Memory budget (GB)", "number", "0", false)}<label className="row"><input type="checkbox" checked={allowExternal} onChange={(event) => setAllowExternal(event.target.checked)} />Allow external providers for this plan.</label><label className="row"><input type="checkbox" checked={values.require_streaming === "true"} onChange={(event) => update("require_streaming", event.target.checked ? "true" : "false")} />Require streaming support.</label><button className="btn primary" disabled={mutation.isPending || !values.task?.trim()}>{mutation.isPending ? "Planning…" : "Ask backend for a compute plan"}</button></form>;
  if (route === "vault" && tab === "Secrets") form = <form onSubmit={(event) => submit(event, "/api/vault/store", { label: values.label?.trim(), secret: values.secret ?? "", passphrase: values.passphrase ?? "", category: values.category?.trim() || "secret", project })}>{field("label", "Secret label", "text", "Credential name")}{field("secret", "Secret value", "password")}{field("passphrase", "Vault passphrase", "password")}<p className="caption">The value and passphrase are sent only when you submit. Secret contents are never shown in the response list.</p><button className="btn primary" disabled={mutation.isPending || !values.label?.trim() || !values.secret || !values.passphrase}>{mutation.isPending ? "Encrypting…" : "Store encrypted secret"}</button></form>;
  if (!form) return null;
  return <section id="advanced-backend-action" className="p-card"><div className="p-card-heading"><h3>{route === "scraper" ? "Submit a permitted request" : "Backend action"}</h3></div>{form}{message && <p className="caption" role={mutation.isError ? "alert" : "status"}>{message}</p>}{mutation.data && resultContext && isCurrentAction(resultContext) && <ActionResult route={route} result={mutation.data} />}{data?.datasets && route === "finetune" && <p className="caption">Dataset list has been loaded from the backend above; enter its dataset ID to create a job.</p>}</section>;
}
