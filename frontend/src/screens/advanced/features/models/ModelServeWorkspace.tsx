import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useRef, useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Cpu, Plus, Play, Server, Search as SearchIcon, Zap } from "lucide-react";
import { apiConnectionMessage, calibrateUltraModel, createModelServePlan, createUltraModelSession, downloadUltraModel, getModelServeSession, getUltraModelSession, launchUltraModelSession, reloadUltraModelSession, startModelServeSession, stopModelServeSession, stopUltraModelSession, type JsonRecord } from "../../../../api/client";
import { rowsOf, EmptyState, BackendResult } from '../../shared';

export function ModelServeWorkspace({ tab, data, query: lq }: { tab: string; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const client = useQueryClient();
  const [modelId, setModelId] = useState("");
  const [modelPath, setModelPath] = useState("");
  const [host, setHost] = useState("127.0.0.1");
  const [port, setPort] = useState("8000");
  const [sessionId, setSessionId] = useState("");
  const [sessionName, setSessionName] = useState("");
  const [ultraModelId, setUltraModelId] = useState("");
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");
  const [result, setResult] = useState<unknown>(null);
  const [resultTitle, setResultTitle] = useState("");
  const activeTab = useRef(tab);
  activeTab.current = tab;
  // The last action's message and result belong to the tab it ran on.
  const [messageTab, setMessageTab] = useState(tab);
  if (messageTab !== tab) { setMessageTab(tab); setFeedback(""); setError(""); setResult(null); setResultTitle(""); }

  const run = useMutation({
    mutationFn: async ({ title, operation, startedOn }: { title: string; operation: () => Promise<unknown>; startedOn: string }) => ({ title, value: await operation(), startedOn }),
    onSuccess: async ({ title, value, startedOn }) => {
      if (startedOn === activeTab.current) {
        setError(""); setResultTitle(title); setResult(value); setFeedback(`${title}: done.`);
      }
      await client.invalidateQueries({ queryKey: advancedQueryKeys.route("modelserve") });
    },
    onError: (cause, variables) => {
      if (variables.startedOn !== activeTab.current) return;
      setFeedback(""); setResult(null); setError(apiConnectionMessage(cause));
    },
  });
  const start = (title: string, operation: () => Promise<unknown>) => { setError(""); setFeedback(""); run.mutate({ title, operation, startedOn: tab }); };
  const busy = run.isPending;
  const notices = <>{error && <p className="caption" role="alert">{error}</p>}{feedback && <p className="caption" role="status">{feedback}</p>}</>;
  const loadState = lq.isLoading ? <p className="caption" role="status">Loading…</p> : Boolean(lq.error) ? <p className="caption" role="alert">{apiConnectionMessage(lq.error)}</p> : null;

  if (tab === "Ultra models") {
    const models = rowsOf(data?.models, "models", "items");
    return <section className="p-card">
      <div className="p-card-heading"><h3>Ultra models</h3></div>
      {notices}
      {loadState ?? (models.length === 0
        ? <EmptyState icon={Server} title="No ultra models" detail="Models appear when the ultra-model service reports its catalogue." />
        : <div className="p-list">{models.map((model, index) => { const id = String(model.id ?? model.model_id ?? ""); return <article className="p-list-row" key={id || index}>
            <span className="square-icon sm"><Server className="icon sm" aria-hidden="true" /></span>
            <div className="flex1"><strong>{String(model.name ?? (id || "Model"))}</strong><small className="muted">{String(model.status ?? model.size ?? "")}</small></div>
            <button className="btn sm" type="button" disabled={busy || !id} onClick={() => {
              if (window.confirm(`Download ${String(model.name ?? id)} to local storage?`)) {
                start("Model download", () => downloadUltraModel(id));
              }
            }}>Download</button>
            <button className="btn sm" type="button" disabled={busy || !id} onClick={() => start("Model calibration", () => calibrateUltraModel(id))}>Calibrate</button>
          </article>; })}</div>)}
      <BackendResult title={resultTitle} result={result} onClose={() => setResult(null)} />
    </section>;
  }

  if (tab === "Ultra sessions") {
    const sessions = rowsOf(data?.sessions, "sessions", "items");
    return <section className="p-card">
      <div className="p-card-heading"><h3>Ultra model sessions</h3></div>
      <form onSubmit={(event: FormEvent) => { event.preventDefault(); start("Create ultra session", () => createUltraModelSession({ model_id: ultraModelId.trim(), name: sessionName.trim() })); }}>
        <label className="demo-form-field">Model id<input className="input" value={ultraModelId} onChange={event => setUltraModelId(event.target.value)} required /></label>
        <label className="demo-form-field">Session name<input className="input" value={sessionName} onChange={event => setSessionName(event.target.value)} required /></label>
        <button className="btn primary" disabled={busy || !ultraModelId.trim() || !sessionName.trim()}><Plus className="icon sm" />Create session</button>
      </form>
      {notices}
      {loadState ?? (sessions.length === 0
        ? <EmptyState icon={Zap} title="No ultra sessions" detail="Create a session to launch an ultra-scale model." />
        : <div className="p-list">{sessions.map((session, index) => { const id = String(session.id ?? session.session_id ?? ""); return <article className="p-list-row" key={id || index}>
            <span className="square-icon sm"><Zap className="icon sm" aria-hidden="true" /></span>
            <div className="flex1"><strong>{String(session.name ?? (id || "Session"))}</strong><small className="muted">{String(session.status ?? session.model_id ?? "")}</small></div>
            <button className="btn sm" type="button" disabled={busy || !id} onClick={() => start("Launch ultra session", () => launchUltraModelSession(id))}>Launch</button>
            <button className="btn sm" type="button" disabled={busy || !id} onClick={() => start("Reload ultra session", () => reloadUltraModelSession(id))}>Reload</button>
            <button className="btn sm" type="button" disabled={busy || !id} onClick={() => start("Ultra session detail", () => getUltraModelSession(id))}>Open</button>
            <button className="btn sm danger" type="button" disabled={busy || !id} onClick={() => start("Stop ultra session", () => stopUltraModelSession(id))}>Stop</button>
          </article>; })}</div>)}
      <BackendResult title={resultTitle} result={result} onClose={() => setResult(null)} />
    </section>;
  }

  if (tab === "Readiness") {
    const readiness = data?.readiness;
    // The service reports "blocked" when no serving runtime is installed, and
    // a serving plan is not a running model. Say which it is in one line
    // instead of leaving it to be read out of the raw report.
    const servingRuntime = readiness ? Boolean(readiness.llama_server_available) : null;
    return <section className="p-card">
      <div className="p-card-heading"><h3>Ultra model readiness</h3>
        {servingRuntime !== null && <span className="p-fixture">{servingRuntime ? "Serving runtime installed" : "No serving runtime"}</span>}
      </div>
      {notices}
      {servingRuntime === false && <p className="muted small">{String(readiness?.message ?? "No serving runtime is installed, so a plan cannot start a model.").replace(/\.?\s*$/, ".")} Plans and sessions can still be created and inspected; none of them is a running model.</p>}
      {loadState ?? (readiness ? <BackendResult title="Readiness report" result={readiness} /> : <EmptyState icon={CheckCircle2} title="No readiness report" detail="The ultra-model service has not reported readiness." />)}
      <BackendResult title={resultTitle} result={result} onClose={() => setResult(null)} />
    </section>;
  }

  // Serving sessions tab (default)
  const sessions = rowsOf(data?.sessions, "sessions", "items");
  return <section className="p-card">
    <div className="p-card-heading"><h3>Model serving plans and sessions</h3></div>
    <form onSubmit={(event: FormEvent) => { event.preventDefault(); const parsedPort = Number.parseInt(port, 10); if (!Number.isFinite(parsedPort)) { setFeedback(""); setError("Enter a numeric port."); return; } start("Serving plan", () => createModelServePlan({ model_id: modelId.trim(), model_path: modelPath.trim(), host: host.trim(), port: parsedPort })); }}>
      <label className="demo-form-field">Model id<input className="input" value={modelId} onChange={event => setModelId(event.target.value)} required /></label>
      <label className="demo-form-field">Model path<input className="input" value={modelPath} onChange={event => setModelPath(event.target.value)} required /></label>
      <label className="demo-form-field">Host<input className="input" value={host} onChange={event => setHost(event.target.value)} required /></label>
      <label className="demo-form-field">Port<input className="input" type="number" min={1} max={65535} value={port} onChange={event => setPort(event.target.value)} required /></label>
      <button className="btn primary" disabled={busy || !modelId.trim() || !modelPath.trim() || !host.trim()}><Plus className="icon sm" />Create serving plan</button>
    </form>
    <label className="demo-form-field">Session id<input className="input" value={sessionId} onChange={event => setSessionId(event.target.value)} /></label>
    <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
      <button className="btn" type="button" disabled={busy || !sessionId.trim()} onClick={() => start("Start serving session", () => startModelServeSession(sessionId.trim()))}><Play className="icon sm" />Start session</button>
      <button className="btn" type="button" disabled={busy || !sessionId.trim()} onClick={() => start("Serving session detail", () => getModelServeSession(sessionId.trim()))}><SearchIcon className="icon sm" />Open session</button>
      <button className="btn danger" type="button" disabled={busy || !sessionId.trim()} onClick={() => start("Stop serving session", () => stopModelServeSession(sessionId.trim()))}>Stop session</button>
    </div>
    {notices}
    {loadState ?? (sessions.length === 0
      ? <EmptyState icon={Server} title="No serving sessions" detail="Create a serving plan to start a model session." />
      : <div className="p-list">{sessions.map((session, index) => { const id = String(session.id ?? session.session_id ?? ""); return <article className="p-list-row" key={id || index}>
          <span className="square-icon sm"><Cpu className="icon sm" aria-hidden="true" /></span>
          <div className="flex1"><strong>{String(session.model_id ?? (id || "Session"))}</strong><small className="muted">{String(session.status ?? "")}{session.host ? ` · ${String(session.host)}:${String(session.port ?? "")}` : ""}</small></div>
          <button className="btn sm" type="button" disabled={!id} onClick={() => { setSessionId(id); setError(""); setFeedback(""); }}>Select</button>
          <button className="btn sm" type="button" disabled={busy || !id} onClick={() => start("Start serving session", () => startModelServeSession(id))}>Start</button>
          <button className="btn sm danger" type="button" disabled={busy || !id} onClick={() => start("Stop serving session", () => stopModelServeSession(id))}>Stop</button>
        </article>; })}</div>)}
    <BackendResult title={resultTitle} result={result} onClose={() => setResult(null)} />
  </section>;
}
