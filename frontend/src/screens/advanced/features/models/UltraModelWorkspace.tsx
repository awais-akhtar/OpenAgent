import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { activeProject } from '../../../../api/projectContext';
import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Activity, Play, Zap } from "lucide-react";
import { apiConnectionMessage, type JsonRecord, errorMessage } from "../../../../api/client";
import { recordsAt } from "../../../../api/records";
import { apiPost, enc, EmptyState } from '../../shared';

export function UltraModelWorkspace({ tab, data, query: lq }: { tab: string; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const client = useQueryClient();
  const project = activeProject();
  const [launchManifestId, setLaunchManifestId] = useState("");
  const [launchApproved, setLaunchApproved] = useState(false);
  const [launchError, setLaunchError] = useState("");
  const [launchNotice, setLaunchNotice] = useState("");
  const [operationError, setOperationError] = useState("");
  const [operationNotice, setOperationNotice] = useState("");
  const [manifestName, setManifestName] = useState("");
  const [shardPath, setShardPath] = useState("");
  const [parameterCount, setParameterCount] = useState("7");
  const [architecture, setArchitecture] = useState("dense");
  const [quantizationBits, setQuantizationBits] = useState("4");
  const [planManifestId, setPlanManifestId] = useState("");
  const [contextTokens, setContextTokens] = useState("4096");
  const [outputTokens, setOutputTokens] = useState("256");

  const manifests = recordsAt<JsonRecord>(data?.manifests, "manifests");
  const plans = recordsAt<JsonRecord>(data?.plans, "plans");
  const sessions = recordsAt<JsonRecord>(data?.sessions, "sessions").filter((s) => !["stopped", "exited"].includes(String(s.status ?? "").toLowerCase()));
  const status = data?.status as JsonRecord | undefined;
  const loadState = lq.isLoading
    ? <p className="caption" role="status">Loading ultra-model data…</p>
    : lq.error ? <p className="caption" role="alert">{apiConnectionMessage(lq.error)}</p>
      : null;

  const launchMutation = useMutation({
    mutationFn: () => apiPost("/api/ultra-model/launch", { manifest_id: launchManifestId, approved: launchApproved, project, host: "127.0.0.1", allow_distributed: false, keep_warm: true }),
    onSuccess: async (result) => { setLaunchError(""); setLaunchApproved(false); setLaunchNotice(`Backend launch response: ${String((result.session as JsonRecord | undefined)?.status ?? result.status ?? "accepted")}.`); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("ultramodel") }); },
    onError: (e) => setLaunchError(errorMessage(e, "Launch failed")),
  });

  const manifestMutation = useMutation({
    mutationFn: () => apiPost("/api/ultra-model/manifests", { name: manifestName.trim(), shard_path: shardPath.trim(), parameter_count_b: Number(parameterCount), quantization_bits: Number(quantizationBits), architecture, project }),
    onSuccess: async () => { setManifestName(""); setShardPath(""); setOperationError(""); setOperationNotice("Manifest registered by the backend."); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("ultramodel") }); },
    onError: (error) => setOperationError(apiConnectionMessage(error)),
  });
  const planMutation = useMutation({
    mutationFn: () => apiPost("/api/ultra-model/plan", { manifest_id: planManifestId, specification: {}, project, context_tokens: Number(contextTokens), expected_output_tokens: Number(outputTokens) }),
    onSuccess: async (result) => { setOperationError(""); setOperationNotice(`Routing plan saved by the backend${result.plan && typeof result.plan === "object" && (result.plan as JsonRecord).id ? ` (${String((result.plan as JsonRecord).id)})` : ""}.`); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("ultramodel") }); },
    onError: (error) => setOperationError(apiConnectionMessage(error)),
  });

  const stopSessionMutation = useMutation({
    mutationFn: (id: string) => apiPost(`/api/ultra-model/sessions/${enc(id)}/stop`, { project }),
    onSuccess: async (result) => { setOperationError(""); setOperationNotice(`Backend session status: ${String((result.session as JsonRecord | undefined)?.status ?? "stopped response received")}.`); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("ultramodel") }); },
    onError: (error) => setOperationError(apiConnectionMessage(error)),
  });

  const calibrateMutation = useMutation({
    mutationFn: () => apiPost("/api/ultra-model/calibrate", { project }),
    onSuccess: async (result) => {
      const calibration = result.calibration && typeof result.calibration === "object" ? result.calibration as JsonRecord : {};
      setOperationError(""); setOperationNotice(calibration.status ? `Calibration result returned by the backend: ${String(calibration.status)}.` : "Calibration result returned by the backend.");
      await client.invalidateQueries({ queryKey: advancedQueryKeys.route("ultramodel") });
    },
    onError: (error) => setOperationError(apiConnectionMessage(error)),
  });

  if (tab === "Manifests") return <section className="p-card">
    <div className="p-card-heading"><h3>Inference manifests</h3></div>
    <form className="p-record-section" onSubmit={(event) => { event.preventDefault(); setOperationError(""); setOperationNotice(""); manifestMutation.mutate(); }}>
      <label className="demo-form-field">Manifest name<input className="input" value={manifestName} onChange={(event) => setManifestName(event.target.value)} required maxLength={160} /></label>
      <label className="demo-form-field">Model shard path<input className="input" value={shardPath} onChange={(event) => setShardPath(event.target.value)} required placeholder="Local checkpoint path" /></label>
      <div className="row" style={{ gap: 8 }}><label className="demo-form-field flex1">Parameters (billions)<input className="input" type="number" min="0.01" step="0.01" value={parameterCount} onChange={(event) => setParameterCount(event.target.value)} required /></label><label className="demo-form-field flex1">Quantization bits<input className="input" type="number" min="1" max="64" step="1" value={quantizationBits} onChange={(event) => setQuantizationBits(event.target.value)} required /></label></div>
      <label className="demo-form-field">Architecture<select className="select" value={architecture} onChange={(event) => setArchitecture(event.target.value)}><option value="dense">Dense</option><option value="mixture_of_experts">Mixture of experts</option></select></label>
      <button className="btn primary" disabled={!manifestName.trim() || !shardPath.trim() || Number(parameterCount) <= 0 || Number(quantizationBits) <= 0 || manifestMutation.isPending}>{manifestMutation.isPending ? "Registering…" : "Register manifest"}</button>
    </form>
    {operationError && <p className="caption" role="alert">{operationError}</p>}{operationNotice && <p className="caption" role="status">{operationNotice}</p>}
    {loadState ?? (manifests.length === 0
      ? <EmptyState icon={Zap} title="No manifests" detail="Manifests appear after a model is routed or launched." />
      : <div className="p-list">{manifests.map((m, idx) => <div className="p-list-row" key={String(m.id ?? idx)}>
          <span className="square-icon sm"><Zap className="icon sm" aria-hidden="true"/></span>
          <div className="flex1"><strong>{String(m.model_id ?? m.name ?? "Manifest")}</strong><small className="muted">{String(m.status ?? "")} · {String(m.created_at ?? "")}</small></div>
        </div>)}</div>)}
  </section>;

  if (tab === "Plans") return <section className="p-card">
    <div className="p-card-heading"><h3>Routing plans</h3></div>
    <form className="p-record-section" onSubmit={(event) => { event.preventDefault(); setOperationError(""); setOperationNotice(""); planMutation.mutate(); }}>
      <label className="demo-form-field">Manifest<select className="select" value={planManifestId} onChange={(event) => setPlanManifestId(event.target.value)} required><option value="">Choose a registered manifest</option>{manifests.map((manifest, index) => <option key={String(manifest.id ?? index)} value={String(manifest.id ?? "")}>{String(manifest.name ?? manifest.id ?? "Manifest")}</option>)}</select></label>
      <div className="row" style={{ gap: 8 }}><label className="demo-form-field flex1">Context tokens<input className="input" type="number" min="1" max="1048576" value={contextTokens} onChange={(event) => setContextTokens(event.target.value)} required /></label><label className="demo-form-field flex1">Expected output tokens<input className="input" type="number" min="1" max="1048576" value={outputTokens} onChange={(event) => setOutputTokens(event.target.value)} required /></label></div>
      <button className="btn primary" disabled={!planManifestId || Number(contextTokens) < 1 || Number(outputTokens) < 1 || planMutation.isPending}>{planMutation.isPending ? "Planning…" : "Create routing plan"}</button>
    </form>
    {operationError && <p className="caption" role="alert">{operationError}</p>}{operationNotice && <p className="caption" role="status">{operationNotice}</p>}
    {loadState ?? (plans.length === 0
      ? <EmptyState icon={Zap} title="No plans" detail="Routing plans are computed when a model is routed." />
      : <div className="p-list">{plans.map((p, idx) => <div className="p-list-row" key={String(p.id ?? idx)}>
          <span className="square-icon sm"><Activity className="icon sm" aria-hidden="true"/></span>
          <div className="flex1"><strong>{String(p.name ?? p.plan_id ?? "Plan")}</strong><small className="muted">{String(p.strategy ?? "")} · {String(p.created_at ?? "")}</small></div>
        </div>)}</div>)}
  </section>;

  if (tab === "Sessions") return <section className="p-card">
    <div className="p-card-heading"><h3>Active sessions</h3></div>
    {operationError && <p className="caption" role="alert">{operationError}</p>}
    {loadState ?? (sessions.length === 0
      ? <EmptyState icon={Zap} title="No active sessions" detail="Launch a model to start an inference session." />
      : <div className="p-list">{sessions.map((s, idx) => {
          const id = String(s.id ?? idx);
          return <div className="p-list-row" key={id}>
            <span className="square-icon sm green"><Zap className="icon sm" aria-hidden="true"/></span>
            <div className="flex1"><strong>{String(s.model_id ?? s.name ?? "Session")}</strong><small className="muted">{String(s.status ?? "active")} · {String(s.started_at ?? "")}</small></div>
            <button className="btn sm" type="button" disabled={stopSessionMutation.isPending} onClick={() => stopSessionMutation.mutate(id)}>{stopSessionMutation.isPending ? "Stopping…" : "Stop"}</button>
          </div>;
        })}</div>)}
  </section>;

  // Status tab (default)
  return <section className="p-card">
    <div className="p-card-heading"><h3>Ultra model status</h3></div>
    {loadState}
    {status && <div className="p-kv-grid" style={{ marginBottom: 16 }}>
      <div><small>Service</small><strong>{String(status.status ?? "unknown")}</strong></div>
      <div><small>Version</small><strong>{String(status.version ?? "—")}</strong></div>
      <div><small>Active sessions</small><strong>{String(status.active_sessions ?? sessions.length)}</strong></div>
    </div>}
    <div className="row" style={{ gap: 8, marginBottom: 12 }}>
      <select className="select flex1" aria-label="Manifest to launch" value={launchManifestId} onChange={event => { setLaunchManifestId(event.target.value); setLaunchApproved(false); setLaunchError(""); }}><option value="">Choose a registered manifest</option>{manifests.map((manifest, index) => <option key={String(manifest.id ?? index)} value={String(manifest.id ?? "")}>{String(manifest.name ?? manifest.id ?? "Manifest")}</option>)}</select>
      <button className="btn sm primary" type="button" disabled={!launchManifestId || !launchApproved || launchMutation.isPending} onClick={() => launchMutation.mutate()}><Play className="icon sm"/>{launchMutation.isPending ? "Launching…" : "Launch"}</button>
    </div>
    <label className="row small"><input type="checkbox" checked={launchApproved} onChange={event => setLaunchApproved(event.target.checked)} />I approve launching this registered model on the local host.</label>
    {launchError && <p className="caption" role="alert">{launchError}</p>}
    {launchNotice && <p className="caption" role="status">{launchNotice}</p>}
    {operationError && <p className="caption" role="alert">{operationError}</p>}{operationNotice && <p className="caption" role="status">{operationNotice}</p>}
    <div className="row" style={{ gap: 8, marginTop: 8 }}>
      <button className="btn sm soft" type="button" disabled={calibrateMutation.isPending} onClick={() => calibrateMutation.mutate()}>Calibrate</button>
    </div>
    {sessions.length > 0 && <div style={{ marginTop: 16 }}>
      <div className="p-card-heading"><h3>Active sessions</h3></div>
      <div className="p-list">{sessions.slice(0, 5).map((s, idx) => <div className="p-list-row" key={String(s.id ?? idx)}>
        <span className="status-dot green" aria-hidden="true"/>
        <div className="flex1"><strong>{String(s.model_id ?? "Session")}</strong><small className="muted">{String(s.status ?? "active")}</small></div>
      </div>)}</div>
    </div>}
  </section>;
}
