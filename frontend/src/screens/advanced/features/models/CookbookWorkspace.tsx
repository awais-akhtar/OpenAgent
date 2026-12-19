import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { activeProject } from '../../../../api/projectContext';
import { useState } from "react";
import { loadState } from "../../../../components/loadState";
import { CookbookOwnerOnly, isForbidden } from "./CookbookOwnerOnly";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { BookMarked, Check, HardDrive, Plus, Server } from "lucide-react";
import { apiConnectionMessage, type JsonRecord, errorMessage } from "../../../../api/client";
import { recordsAt } from "../../../../api/records";
import { apiGet, apiPost, enc, EmptyState, LogsViewer } from '../../shared';

function serveNotice(session: JsonRecord | undefined): string {
  if (!session) return "Serve plan recorded. No process was launched.";
  const status = String(session.status ?? "planned");
  if (status === "running") return `Ollama is running at ${String(session.endpoint ?? "")} (process ${String(session.pid ?? "")}). Stop ends it.`;
  if (status === "failed") return "Ollama did not start. Open Logs for the reason; no process was left running.";
  return `Serve plan ${String(session.id ?? "")} · ${status}. No process was launched.`;
}

export function CookbookWorkspace({ tab, data, query: lq }: { tab: string; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const client = useQueryClient();
  const project = activeProject();
  const [hostName, setHostName] = useState("");
  const [hostUrl, setHostUrl] = useState("");
  const [addError, setAddError] = useState("");
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);
  const [modelRef, setModelRef] = useState("");
  const [runner, setRunner] = useState("ollama");
  const [sessionError, setSessionError] = useState("");
  const [sessionNotice, setSessionNotice] = useState("");
  const [certificationEndpoint, setCertificationEndpoint] = useState("");
  const [certificationModel, setCertificationModel] = useState("");
  const [certificationExternalApproval, setCertificationExternalApproval] = useState(false);
  const [completionProbe, setCompletionProbe] = useState(false);
  const [certificationError, setCertificationError] = useState("");
  const [certificationNotice, setCertificationNotice] = useState("");

  const hosts = recordsAt<JsonRecord>(data?.hosts, "hosts");
  // The Logs tab has no screen-level read route, so it reads the sessions it lists itself.
  const logSessions = useQuery({
    queryKey: ["cookbook-log-sessions", project],
    queryFn: ({ signal }) => apiGet(`/api/model-cookbook/sessions?project=${enc(project)}`, signal),
    enabled: tab === "Logs",
  });
  const hostSessions = recordsAt<JsonRecord>(tab === "Logs" ? logSessions.data : data?.sessions, "sessions");
  const cached = recordsAt<JsonRecord>(data?.cached, "files");
  const certs = recordsAt<JsonRecord>(data?.certifications, "certifications");

  const addHostMutation = useMutation({
    mutationFn: () => apiPost("/api/model-cookbook/hosts", { label: hostName.trim(), address: hostUrl.trim(), host_type: "local", project }),
    onSuccess: async (result) => {
      const host = (result as { host?: JsonRecord }).host;
      if (host) client.setQueryData(advancedQueryKeys.screen("cookbook", tab), (previous: Record<string, JsonRecord> | undefined) => {
        const current = (previous?.hosts as { hosts?: unknown } | undefined)?.hosts;
        const items = Array.isArray(current) ? current as JsonRecord[] : [];
        return { ...previous, hosts: { ...previous?.hosts, hosts: [host, ...items.filter(item => String(item.id ?? "") !== String(host.id ?? ""))] } };
      });
      setHostName(""); setHostUrl(""); setAddError(""); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("cookbook") });
    },
    onError: (e) => setAddError(errorMessage(e, "Failed to add host")),
  });

  const serveMutation = useMutation({
    mutationFn: ({ id, modelRef, runner, start }: { id: string; modelRef: string; runner: string; start: boolean }) => apiPost("/api/model-cookbook/serve", { host_id: id, model_ref: modelRef, runner, project, allow_process: start }),
    onSuccess: async (result) => {
      const session = (result as { session?: JsonRecord }).session;
      if (session?.id) {
        setSelectedSessionId(String(session.id));
        client.setQueryData(advancedQueryKeys.screen("cookbook", tab), (previous: Record<string, JsonRecord> | undefined) => {
          const current = (previous?.sessions as { sessions?: unknown } | undefined)?.sessions;
          const items = Array.isArray(current) ? current as JsonRecord[] : [];
          return { ...previous, sessions: { ...previous?.sessions, sessions: [session, ...items.filter(item => String(item.id ?? "") !== String(session.id))] } };
        });
      }
      setSessionError("");
      setSessionNotice(serveNotice(session));
      await client.invalidateQueries({ queryKey: advancedQueryKeys.route("cookbook") });
    },
    onError: (e) => setSessionError(errorMessage(e, "Could not serve the model")),
  });

  const stopMutation = useMutation({
    mutationFn: (id: string) => apiPost(`/api/model-cookbook/stop/${enc(id)}`, {}),
    onSuccess: async (result) => {
      const session = (result as { session?: JsonRecord }).session;
      if (session?.id) client.setQueryData(advancedQueryKeys.screen("cookbook", tab), (previous: Record<string, JsonRecord> | undefined) => {
        const current = (previous?.sessions as { sessions?: unknown } | undefined)?.sessions;
        const items = Array.isArray(current) ? current as JsonRecord[] : [];
        return { ...previous, sessions: { ...previous?.sessions, sessions: items.map(item => String(item.id ?? "") === String(session.id) ? session : item) } };
      });
      setSessionError(""); setSessionNotice("Serve session was marked stopped by the backend."); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("cookbook") });
    },
    onError: (e) => setSessionError(errorMessage(e, "Could not stop serve session")),
  });

  const certifyMutation = useMutation({
    mutationFn: () => apiPost("/api/model-cookbook/certify", {
      endpoint: certificationEndpoint.trim(), model_ref: certificationModel.trim(),
      allow_external: certificationExternalApproval, completion_probe: completionProbe, project,
    }),
    onSuccess: async (result) => {
      const certification = result.certification as JsonRecord | undefined;
      setCertificationEndpoint(""); setCertificationModel(""); setCertificationExternalApproval(false); setCompletionProbe(false);
      setCertificationError(""); setCertificationNotice(`Backend certification status: ${String(certification?.status ?? "recorded")}.`);
      await client.invalidateQueries({ queryKey: advancedQueryKeys.route("cookbook") });
    },
    onError: (error) => setCertificationError(apiConnectionMessage(error)),
  });
  const revokeMutation = useMutation({
    mutationFn: (id: string) => apiPost(`/api/model-cookbook/certifications/${enc(id)}/revoke`, {}),
    onSuccess: async (result) => {
      const certification = result.certification as JsonRecord | undefined;
      setCertificationError(""); setCertificationNotice(`Backend certification status: ${String(certification?.status ?? "revoked")}.`);
      await client.invalidateQueries({ queryKey: advancedQueryKeys.route("cookbook") });
    },
    onError: (error) => setCertificationError(apiConnectionMessage(error)),
  });

  if (tab === "Logs" && isForbidden(logSessions.error)) return <CookbookOwnerOnly />;

  if (tab === "Cached") return <section className="p-card">
    <div className="p-card-heading"><h3>Cached model files</h3></div>
    {loadState(lq) ?? (cached.length === 0
      ? <EmptyState icon={BookMarked} title="No cached files" detail="Cached model files appear here after a model is adopted." />
      : <div className="p-list">{cached.map((f, idx) => <div className="p-list-row" key={String(f.id ?? idx)}>
          <span className="square-icon sm"><HardDrive className="icon sm" aria-hidden="true"/></span>
          <div className="flex1"><strong>{String(f.name ?? f.filename ?? "File")}</strong><small className="muted">{String(f.size ?? "")} · {String(f.status ?? "")}</small></div>
        </div>)}</div>)}
  </section>;

  if (tab === "Certifications") return <section className="p-card">
    <div className="p-card-heading"><h3>Model certifications</h3></div>
    <form className="p-record-section" onSubmit={(event) => { event.preventDefault(); setCertificationError(""); setCertificationNotice(""); certifyMutation.mutate(); }}>
      <label className="demo-form-field">OpenAI-compatible endpoint<input className="input" type="url" value={certificationEndpoint} onChange={(event) => setCertificationEndpoint(event.target.value)} required placeholder="http://127.0.0.1:port" /></label>
      <label className="demo-form-field">Model reference<input className="input" value={certificationModel} onChange={(event) => setCertificationModel(event.target.value)} placeholder="Optional model ID" /></label>
      <label className="row small"><input type="checkbox" checked={certificationExternalApproval} onChange={(event) => setCertificationExternalApproval(event.target.checked)} />I explicitly authorize requests to a non-local HTTPS endpoint.</label>
      <label className="row small"><input type="checkbox" checked={completionProbe} onChange={(event) => setCompletionProbe(event.target.checked)} />Send a fixed minimal completion probe after listing models.</label>
      <button className="btn primary" disabled={!certificationEndpoint.trim() || certifyMutation.isPending}>{certifyMutation.isPending ? "Checking endpoint…" : "Certify endpoint"}</button>
    </form>
    {certificationError && <p className="caption" role="alert">{certificationError}</p>}{certificationNotice && <p className="caption" role="status">{certificationNotice}</p>}
    {loadState(lq) ?? (certs.length === 0
      ? <EmptyState icon={BookMarked} title="No certifications" detail="Endpoint certification records appear here after an explicit check." />
      : <div className="p-list">{certs.map((c, idx) => <div className="p-list-row" key={String(c.id ?? idx)}>
          <span className="square-icon sm green"><Check className="icon sm" aria-hidden="true"/></span>
          <div className="flex1"><strong>{String(c.model_ref ?? c.model ?? c.name ?? "Model")}</strong><small className="muted">{String(c.endpoint ?? "Endpoint unavailable")} · {String(c.created_at ?? c.issued_at ?? "")} · {String(c.status ?? "unknown")}</small></div>
          {c.status !== "revoked" && Boolean(c.id) && <button className="btn sm" type="button" disabled={revokeMutation.isPending} onClick={() => { if (window.confirm(`Revoke certification for "${String(c.model_ref ?? c.endpoint ?? "this endpoint")}"?`)) revokeMutation.mutate(String(c.id)); }}>{revokeMutation.isPending ? "Revoking…" : "Revoke"}</button>}
        </div>)}</div>)}
  </section>;

  if (tab === "Logs") return <section className="p-card">
    <div className="p-card-heading"><h3>Serving logs</h3></div>
    {hostSessions.length > 0 && <label className="demo-form-field">Serve session<select className="select" aria-label="Serve session" value={selectedSessionId ?? ""} onChange={event => setSelectedSessionId(event.target.value)}><option value="">Select a session</option>{hostSessions.map(session => <option key={String(session.id)} value={String(session.id)}>{String(session.model_ref ?? "Model")} · {String(session.status ?? "unknown")}</option>)}</select></label>}
    {selectedSessionId
      ? <LogsViewer path={`/api/model-cookbook/logs/${enc(selectedSessionId)}`} label="serve session logs" />
      : <p className="caption">Select a serve session to view its backend logs.</p>}
  </section>;

  // Hosts tab (default)
  return <section className="p-card">
    <div className="p-card-heading"><h3>Model hosts</h3></div>
    <div className="row" style={{ gap: 8, marginBottom: 12 }}>
      <input className="input flex1" placeholder="Host name" value={hostName} onChange={e => setHostName(e.target.value)} />
      <input className="input flex1" placeholder="Host address" aria-label="Host address" aria-invalid={Boolean(hostAddressProblem(hostUrl))} value={hostUrl} onChange={e => setHostUrl(e.target.value)} />
      <button className="btn sm primary" type="button" disabled={!hostName.trim() || Boolean(hostAddressProblem(hostUrl)) || addHostMutation.isPending} onClick={() => addHostMutation.mutate()}><Plus className="icon sm"/>Add</button>
    </div>
    {hostAddressProblem(hostUrl) && <p className="caption" role="alert">{hostAddressProblem(hostUrl)}</p>}
    <div className="row" style={{ gap: 8, marginBottom: 12 }}>
      <input className="input flex1" aria-label="Model reference to serve" placeholder="Model reference" value={modelRef} onChange={event => setModelRef(event.target.value)} />
      <select className="select flex1" aria-label="Model runner" value={runner} onChange={event => setRunner(event.target.value)}>{["ollama", "llama-server", "llama.cpp", "python", "vllm"].map(value => <option key={value} value={value}>{value}</option>)}</select>
    </div>
    <p className="caption">Create serve plan only records a plan. Start Ollama launches Ollama on this PC on a private local port; Stop ends it and the model workers it started.</p>
    {addError && <p className="caption" role="alert">{addError}</p>}
    {sessionError && <p className="caption" role="alert">{sessionError}</p>}
    {sessionNotice && <p className="caption" role="status">{sessionNotice}</p>}
    {loadState(lq) ?? (hosts.length === 0
      ? <EmptyState icon={Server} title="No hosts" detail="Add a model host to get started." />
      : <div className="p-list">{hosts.map((h, idx) => {
          const id = String(h.id ?? idx);
          const sessionsForHost = hostSessions.filter(session => String(session.host_id ?? "") === id);
          const latestSession = sessionsForHost[0];
          const status = latestSession ? String(latestSession.status ?? "unknown") : "No serve session";
          const processRunning = latestSession && ["running", "serving"].includes(status);
          const adopted = status === "adopted";
          return <div className="p-list-row" key={id}>
            <span className={`square-icon sm ${processRunning ? "green" : ""}`}><Server className="icon sm" aria-hidden="true"/></span>
            <div className="flex1"><strong>{String(h.label ?? h.name ?? "Host")}</strong><small className="muted">{String(h.address ?? h.url ?? "")} · {status}{processRunning && latestSession?.endpoint ? ` · ${String(latestSession.endpoint)}` : ""}</small></div>
            <div className="row" style={{ gap: 4 }}>
              {!processRunning && !adopted && <button className="btn sm" type="button" disabled={!modelRef.trim() || serveMutation.isPending} onClick={() => serveMutation.mutate({ id, modelRef: modelRef.trim(), runner, start: false })}>Create serve plan</button>}
              {!processRunning && !adopted && runner === "ollama" && <button className="btn sm primary" type="button" disabled={!modelRef.trim() || serveMutation.isPending} onClick={() => serveMutation.mutate({ id, modelRef: modelRef.trim(), runner, start: true })}>{serveMutation.isPending && serveMutation.variables?.start ? "Starting…" : "Start Ollama"}</button>}
              {latestSession && status === "planned" && <button className="btn sm" type="button" disabled={stopMutation.isPending} onClick={() => stopMutation.mutate(String(latestSession.id))}>Close plan</button>}
              {latestSession && processRunning && <button className="btn sm" type="button" disabled={stopMutation.isPending} onClick={() => stopMutation.mutate(String(latestSession.id))}>Stop</button>}
              {latestSession && adopted && <button className="btn sm" type="button" disabled={stopMutation.isPending} title="Remove this tracked session; an adopted external process is not terminated." onClick={() => stopMutation.mutate(String(latestSession.id))}>End tracking</button>}
              {latestSession && <button className="btn sm soft" type="button" onClick={() => setSelectedSessionId(String(latestSession.id))}>Logs</button>}
            </div>
          </div>;
        })}</div>)}
  </section>;
}

/** Why a typed host address is not a host name or IP address (with an optional port), or "" when it is. Empty means the local default. */
export function hostAddressProblem(value: string): string {
  const text = value.trim();
  if (!text) return "";
  const example = "Enter a host name or IP address, for example 127.0.0.1 or gpu-box.local:11434.";
  const validIpv6 = (candidate: string) => {
    try { new URL(`http://[${candidate}]/`); return true; } catch { return false; }
  };
  if (/\s/.test(text) || text.length > 260 || text.includes("/")) return example;
  let host = text; let port = "";
  if (text.startsWith("[")) {
    const end = text.indexOf("]");
    if (end < 0 || (text.length > end + 1 && text[end + 1] !== ":")) return example;
    host = text.slice(1, end); port = text.slice(end + 2);
    if (!/^[0-9a-fA-F:.]+$/.test(host) || !host.includes(":") || !validIpv6(host) || (text.length > end + 1 && !port)) return example;
  } else if ((text.match(/:/g) ?? []).length === 1) {
    [host, port] = text.split(":");
  } else if (text.includes(":")) {
    return /^[0-9a-fA-F:.]+$/.test(text) && validIpv6(text) ? "" : example;
  }
  if (port && !(/^\d+$/.test(port) && Number(port) >= 1 && Number(port) <= 65535)) return "The port must be a number from 1 to 65535.";
  if (text.startsWith("[")) return "";
  if (/^\d+(\.\d+){3}$/.test(host)) return host.split(".").every(part => Number(part) <= 255) ? "" : example;
  const labels = host.replace(/\.$/, "").split(".");
  if (!host || host.length > 253 || /^\d+$/.test(labels[labels.length - 1]) || !labels.every(label => /^(?!-)[A-Za-z0-9-]{1,63}(?<!-)$/.test(label))) return example;
  return "";
}
