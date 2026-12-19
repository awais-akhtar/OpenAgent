import { useContext } from "react";
import { claimState, ScreenRead } from "../../components/loadState";
import { useQuery } from "@tanstack/react-query";
import { Activity, AlertCircle, BookOpen, CheckCircle2, CircleHelp, CloudOff, FileClock, FileDown, Layers3, LockKeyhole, Settings2, Shield, type LucideIcon } from "lucide-react";
import { ADVANCED_SECTION_ERROR, apiConnectionMessage, enc, apiDelete as backendDelete, apiGet as backendGet, apiPatch as backendPatch, apiPost as backendPost, type JsonRecord } from "../../api/client";
import { activeProject } from "../../api/projectContext";
import { recordAt, recordsAt } from "../../api/records";
import { TabList } from "../../components/TabList";
import { type Definition, routeIcons } from './definitions';

export const apiPost = <T extends JsonRecord = JsonRecord>(path: string, body: unknown, signal?: AbortSignal): Promise<T> =>
  backendPost<T>(path, body, signal);

export const apiPatch = <T extends JsonRecord = JsonRecord>(path: string, body: unknown): Promise<T> => backendPatch<T>(path, body);

export const apiDelete = <T extends JsonRecord = JsonRecord>(path: string): Promise<T> => backendDelete<T>(path);

export const apiGet = <T extends JsonRecord = JsonRecord>(path: string, signal?: AbortSignal): Promise<T> => {
  return backendGet<T>(path, signal);
};

export { enc };

export function ScreenTabs({ tabs, active, onChange }: { tabs: string[]; active: string; onChange: (tab: string) => void }) {
  return <TabList items={tabs} value={active} onChange={onChange} ariaLabel="Workspace sections" />;
}

export function EmptyState({ icon: Icon, title, detail }: { icon: LucideIcon; title: string; detail: string }) {
  const pending = claimState(useContext(ScreenRead));
  return pending ?? <div className="p-empty" role="status"><Icon className="icon lg" aria-hidden="true" /><h3>{title}</h3><p className="muted small">{detail}</p><span className="p-fixture"><CloudOff className="icon xs" aria-hidden="true" />No items in this view</span></div>;
}

export function humanize(value: string) { return value.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase()); }

export function recordTitle(record: JsonRecord) {
  for (const key of ["title", "name", "label", "subject", "url", "action", "kind", "id", "session_id", "run_id", "task_id", "goal", "query"]) {
    const value = record[key];
    if (typeof value === "string" && value.trim()) return value;
  }
  return "Backend record";
}

const isSensitiveField = (key: string) => {
  // Backend extensions may use camelCase even when built-in routes use
  // snake_case. Treat both spellings as sensitive before summarising records.
  const words = key.replace(/([a-z0-9])([A-Z])/g, "$1_$2");
  return /(?:^|[_-])(?:secret|password|passphrase|token|credential|api[_-]?key|private[_-]?key|ciphertext)(?:$|[_-])/i.test(words);
};

export function recordSummary(record: JsonRecord, route: string) {
  const hidden = route === "twin" ? new Set(["content", "context"]) : route === "scraper" ? new Set(["content", "text", "html", "body", "markdown", "extracted_content", "raw_response"]) : route === "vault" || route === "security" ? new Set(["value", "secret", "ciphertext", "passphrase", "token", "key"]) : new Set<string>();
  const values = Object.entries(record)
    .filter(([key, value]) => !hidden.has(key.toLowerCase()) && !isSensitiveField(key) && !(route === "twin" && /(password|secret|token|credential|api[_-]?key)/i.test(key)) && !["title", "name", "label", "id"].includes(key.toLowerCase()) && (typeof value === "string" || typeof value === "number" || typeof value === "boolean"))
    .slice(0, 3)
    .map(([key, value]) => `${humanize(key)}: ${String(value).slice(0, 90)}`);
  if (route === "twin" && Array.isArray(record.topics) && record.topics.every((topic) => typeof topic === "string")) {
    values.unshift(`Topics: ${(record.topics as string[]).slice(0, 8).join(", ") || "none extracted"}`);
  }
  return values.join(" · ");
}





export function ActionResult({ route, result }: { route: string; result: JsonRecord }) {
  if (route === "science" && Array.isArray(result.experiments)) {
    const proposals = rowsOf(result.experiments);
    return <div className="p-record-sections" role="status"><h4>Backend experiment proposals</h4>{proposals.length ? <ul>{proposals.map((item, index) => <li key={`${recordTitle(item)}-${index}`}><strong>{recordTitle(item)}</strong><span className="caption">{typeof item.rationale === "string" ? item.rationale : recordSummary(item, route)}</span></li>)}</ul> : <p className="caption">The backend returned no proposals for those candidates.</p>}</div>;
  }
  const candidates = ["task", "goal", "brief", "draft", "session", "dataset", "job", "sent", "run", "result", "scrape", "record", "profile", "webhook", "entry", "plan"];
  const records = candidates.flatMap((key) => {
    const item = recordAt(result, key);
    return item ? [{ key, value: item }] : [];
  });
  const hiddenScalars = new Set(["value", "content", "text", "html"]);
  if (route === "twin") { hiddenScalars.add("context"); }
  if (route === "scraper") { ["body", "markdown", "extracted_content", "raw_response"].forEach(key => hiddenScalars.add(key)); }
  if (route === "vault" || route === "security") { ["secret", "ciphertext", "passphrase", "token", "key"].forEach(key => hiddenScalars.add(key)); }
  const scalars = Object.fromEntries(Object.entries(result).filter(([key, value]) => !isSensitiveField(key) && !hiddenScalars.has(key.toLowerCase()) && (typeof value === "string" || typeof value === "number" || typeof value === "boolean")));
  return <div className="p-note" role="status"><CheckCircle2 className="icon sm" aria-hidden="true" /><span>{records.length ? `${humanize(records[0].key)}: ${recordTitle(records[0].value)}${recordSummary(records[0].value, route) ? ` · ${recordSummary(records[0].value, route)}` : ""}` : Object.keys(scalars).length ? Object.entries(scalars).slice(0, 3).map(([key, value]) => `${humanize(key)}: ${String(value).slice(0, 100)}`).join(" · ") : "The backend returned a response."}</span></div>;
}

export function LiveData({ route, tab, query, supported }: { route: string; tab: string; query: { data?: Record<string, JsonRecord>; isLoading: boolean; error: unknown }; supported: boolean }) {
  if (route === "communications" || route === "voice" || route === "assistant" || route === "security" || (route === "twin" && tab === "Sources")) return null;
  if (query.isLoading) return <section className="p-card" aria-live="polite"><div className="p-card-heading"><h3>Loading verified backend data</h3></div><p className="caption">Waiting for the OpenAgent response…</p></section>;
  if (query.error) return <section className="p-card" role="alert"><div className="p-card-heading"><h3>Backend request failed</h3></div><p className="muted small">{apiConnectionMessage(query.error)}</p></section>;
  if (route === "developer") return null;
  if (!supported) {
    const gaps: Record<string, string> = {
      "science:Projects": "The backend exposes scientific status and datasets, but no project-list endpoint.",
      "finetune:Checkpoints": "Fine-tuning checkpoints are listed from the backend.",
    };
    return <section className="p-card"><div className="p-card-heading"><h3>{tab}</h3></div><p className="muted small">{gaps[`${route}:${tab}`] ?? "This tab has no matching backend read endpoint yet."}</p></section>;
  }
  const failedSections = Object.entries(query.data ?? {}).filter(([, response]) => ADVANCED_SECTION_ERROR in response);
  const sections = Object.entries(query.data ?? {}).filter(([, response]) => !(ADVANCED_SECTION_ERROR in response)).flatMap(([key, response]) => Object.entries(response).flatMap(([collection, value]) => {
    // Several endpoints can return a collection of the same name, so a
    // section's identity is its endpoint and collection together.
    if (Array.isArray(value)) return [{ id: `${key}/${collection}`, name: collection, items: rowsOf(value) }];
    if (value && typeof value === "object") {
      const record = value as JsonRecord;
      const arrays = Object.entries(record).filter(([, nested]) => Array.isArray(nested));
      if (arrays.length) return arrays.map(([name, nested]) => ({ id: `${key}/${collection}/${name}`, name, items: rowsOf(nested) }));
      const scalars = Object.fromEntries(Object.entries(record).filter(([field, item]) => !["secrets", "secret", "value", "token", "key", "ciphertext"].includes(field.toLowerCase()) && (typeof item === "string" || typeof item === "number" || typeof item === "boolean")));
      return Object.keys(scalars).length ? [{ id: `${key}/${collection}`, name: key, items: [scalars] }] : [];
    }
    return [];
  }));
  const hasRows = sections.some((section) => section.items.length > 0);
  if (route === "science" && tab === "Experiments") {
    const records = Object.values(query.data ?? {}).flatMap((response) => rowsOf(response.experiments));
    const simulations = Object.values(query.data ?? {}).flatMap((response) => rowsOf(response.simulations));
    return <section id="advanced-live-data" className="p-card" aria-live="polite"><div className="p-card-heading"><h3>Saved proposals</h3><span className="p-fixture">{records.length} records</span></div><h4>Simulated measurements</h4>{simulations.map((item) => <article className="p-record-section" key={String(item.id)}><strong>{item.model === "gradient-sensor-v1" ? "Simulated camera" : "Simulated spectrum"}</strong><p className="caption">{String(item.created_at ?? "")} · {String(item.model ?? "")}</p><code className="caption">{JSON.stringify(item.parameters)}</code><details><summary>View simulated data</summary><pre style={{ whiteSpace: "pre-wrap", maxHeight: 240, overflow: "auto" }}>{JSON.stringify(item.model === "gradient-sensor-v1" ? item.pixels : { wavelengths: item.wavelengths, intensities: item.intensities }, null, 2)}</pre></details></article>)}{!records.length ? <p className="muted small">No saved experiment proposals for this project.</p> : <div className="p-record-sections">{records.map((record, index) => { const proposals = rowsOf(record.proposals); return <article className="p-record-section" key={String(record.id ?? index)}><h4>{recordTitle(record)}</h4><p className="caption">{String(record.status ?? "proposed")} · {String(record.execution_status ?? "not_started")} · {String(record.created_at ?? "")}</p>{typeof record.goal === "string" && <p className="caption">Goal: {record.goal}</p>}{proposals.map((proposal, proposalIndex) => <div className="p-record-section" key={String(proposal.id ?? proposalIndex)}><strong>{recordTitle(proposal)}</strong>{typeof proposal.rationale === "string" && <span className="caption">{proposal.rationale}</span>}{typeof proposal.variables === "object" && proposal.variables !== null ? <code className="caption">{JSON.stringify(proposal.variables)}</code> : null}</div>)}</article>; })}</div>}</section>;
  }
  if (route === "science" && tab === "Reports") {
    const executions = Object.values(query.data ?? {}).flatMap(response => rowsOf(response.executions));
    return <section id="advanced-live-data" className="p-card" aria-live="polite"><div className="p-card-heading"><h3>Recorded scientific executions</h3><span className="p-fixture">{executions.length} backend records</span></div>{!executions.length ? <p className="muted small">No bounded code execution results have been recorded for this project.</p> : <div className="p-record-sections">{executions.map((item, index) => <article className="p-record-section" key={String(item.id ?? index)}><div className="row between"><strong>{String(item.status ?? "Execution status unavailable")}</strong><span className="caption">Exit {String(item.returncode ?? "not reported")} · {String(item.created_at ?? "time unavailable")}</span></div><p className="caption">{String(item.elapsed_ms ?? "not reported")} ms · {String(item.attempts ?? "not reported")} attempt(s) · source SHA-256 {String(item.code_sha256 ?? "not recorded")}</p><details><summary>Inspect actual output</summary><pre className="terminal-window" style={{ whiteSpace: "pre-wrap" }}>{String(item.stdout ?? "")}{item.stderr ? `\n${String(item.stderr)}` : ""}</pre></details></article>)}</div>}</section>;
  }
  const failedAlerts = failedSections.map(([key, response]) => <section key={`failed-${key}`} className="p-card" role="alert"><div className="p-card-heading"><h3>Backend request failed</h3></div><p className="muted small">{String(response[ADVANCED_SECTION_ERROR])}</p></section>);
  return <>{failedAlerts}<section id="advanced-live-data" className="p-card" aria-live="polite"><div className="p-card-heading"><h3>Live backend data</h3><span className="p-fixture">{hasRows ? "Verified response" : "Connected · no records"}</span></div>{!hasRows ? <p className="muted small">The backend returned no records for this view.</p> : <div className="p-record-sections">{sections.filter((section) => section.items.length).map((section) => <div className="p-record-section" key={section.id}><h4>{humanize(section.name)}</h4><ul>{section.items.slice(0, 12).map((record, index) => <li key={`${String(record.id ?? record.run_id ?? record.task_id ?? "row")}-${index}`}><strong>{recordTitle(record)}</strong>{recordSummary(record, route) && <span className="caption">{recordSummary(record, route)}</span>}</li>)}</ul></div>)}</div>}</section></>;
}

export const privacySummary = (value: JsonRecord): Array<{ label: string; value: string }> => {
  const secretSection = value.secrets && typeof value.secrets === "object" ? value.secrets as JsonRecord : {};
  const chain = value.audit_chain && typeof value.audit_chain === "object" ? value.audit_chain as JsonRecord : {};
  const inventory = value.data_inventory && typeof value.data_inventory === "object" ? value.data_inventory as JsonRecord : {};
  const inventoryCount = Object.values(inventory).filter((item): item is number => typeof item === "number").reduce((sum, item) => sum + item, 0);
  return [
    ...(value.generated_at != null ? [{ label: "Generated", value: String(value.generated_at) }] : []),
    ...(typeof value.network_default === "boolean" ? [{ label: "Network default", value: value.network_default ? "Allowed" : "Denied" }] : []),
    ...(secretSection.count != null ? [{ label: "Secret records", value: String(secretSection.count) }] : []),
    ...(Array.isArray(value.retention_policies) ? [{ label: "Retention policies", value: String(value.retention_policies.length) }] : []),
    ...(Array.isArray(value.share_grants) ? [{ label: "Share grants", value: String(value.share_grants.length) }] : []),
    ...(Array.isArray(value.egress_requests) ? [{ label: "External-access requests", value: String(value.egress_requests.length) }] : []),
    ...(Array.isArray(value.sandbox_profiles) ? [{ label: "Sandbox profiles", value: String(value.sandbox_profiles.length) }] : []),
    ...(typeof chain.ok === "boolean" ? [{ label: "Audit chain", value: chain.ok ? "Verified" : "Needs review" }] : []),
    ...(inventoryCount ? [{ label: "Tracked data records", value: String(inventoryCount) }] : []),
  ];
};

/** Bring a panel into view and put focus on its first field, so the move is
 *  noticeable to keyboard and screen-reader users, not only by scrolling. */
export function scrollToPanel(id: string) {
  const panel = document.getElementById(id);
  if (!panel) return;
  panel.scrollIntoView({ behavior: "smooth", block: "center" });
  const field = panel.querySelector<HTMLElement>("input:not([type=hidden]):not([disabled]), textarea:not([disabled]), select:not([disabled])");
  field?.focus({ preventScroll: true });
}

export function ConnectionRail({ definition, route, connectionLabel, data, onTabChange, tab: _tab = "" }: { definition: Definition; route: string; connectionLabel: string; data?: Record<string, JsonRecord>; onTabChange?: (tab: string) => void; tab?: string }) {
  const Icon = routeIcons[route] ?? definition.icon;
  const project = activeProject();
  const communicationsActivity = useQuery({
    queryKey: ["communications", "sync-runs", project],
    queryFn: ({ signal }) => apiGet<{ runs?: JsonRecord[] }>(`/api/communication/sync-runs?project=${enc(project)}&limit=20`, signal),
    enabled: route === "communications",
    staleTime: 15_000,
    retry: false,
  });
  if (route === "communications") {
    const messages = recordsAt<JsonRecord>(data?.messages, "messages");
    const runs = Array.isArray(communicationsActivity.data?.runs) ? communicationsActivity.data.runs : [];
    
    
    return <aside className="p-rail communications-rail">
      <section className="p-rail-section">
        <div className="p-rail-heading"><h3>Workspace overview</h3><Activity className="icon sm" aria-hidden="true" /></div>
        <div className="demo-metric"><strong>{messages.length}</strong><span>messages</span></div>
        <div className="demo-metric"><strong>{runs.length}</strong><span>recorded syncs</span></div>
        <button className="btn sm" type="button" disabled title="Export is unavailable until a supported communications export operation is provided"><FileDown className="icon sm" aria-hidden="true" />Export unavailable</button>
      </section>
      <section className="p-rail-section">
        <div className="p-rail-heading"><h3>How it works</h3></div>
        <p className="caption">Review connected messages, prepare drafts and request approval before any external send.</p>
        <p className="caption section-space">Mailbox sync and message delivery follow backend permissions.</p>
      </section>
      <section className="p-rail-section">
        <div className="p-rail-heading"><h3>Latest events</h3><Activity className="icon sm" aria-hidden="true" /></div>
        {communicationsActivity.isLoading ? <p className="caption" role="status">Loading recorded events…</p> : communicationsActivity.isError ? <p className="caption" role="alert">Event history unavailable.</p> : runs.length ? runs.slice(0, 3).map((run, index) => <p className="caption communications-rail-event" key={String(run.id ?? index)}>{String(run.platform ?? "Mailbox sync")} sync — {String(run.status ?? "status unavailable")}</p>) : <p className="caption">No communication activity has been recorded.</p>}
      </section>
    </aside>;
  }
  
  if (route === "voice") {
    const sessions = rowsOf(data?.sessions?.sessions);
    const transcripts = recordsAt<JsonRecord>(data?.transcripts, "transcripts");
    
    return <aside className="p-rail voice-rail">
      <section className="p-rail-section">
        <div className="p-rail-heading"><h3>Workspace overview</h3><Activity className="icon sm" aria-hidden="true" /></div>
        <div className="demo-metric"><strong>{data?.sessions ? sessions.length : "—"}</strong><span>{sessions.length === 1 ? "session" : "sessions"}</span></div>
        <div className="demo-metric"><strong>{data?.transcripts ? transcripts.length : "—"}</strong><span>{transcripts.length === 1 ? "transcript" : "transcripts"}</span></div>
        <button className="btn sm" type="button" disabled title="A voice export operation is not provided by the backend"><FileDown className="icon sm" aria-hidden="true" />Export unavailable</button>
      </section>
      <section className="p-rail-section">
        <div className="p-rail-heading"><h3>How it works</h3></div>
        <p className="caption">Create a session, then upload audio to transcribe it. Voice services and microphone access are controlled by the backend.</p>
        <button className="btn sm section-space" type="button" onClick={() => onTabChange?.("Transcripts")}>Review transcripts</button>
      </section>
      <section className="p-rail-section">
        <div className="p-rail-heading"><h3>Latest events</h3><Activity className="icon sm" aria-hidden="true" /></div>
        {connectionLabel === "Connection error" ? <p className="caption" role="alert">Voice events are unavailable.</p> : connectionLabel === "Connecting…" ? <p className="caption" role="status">Loading voice sessions…</p> : sessions.length ? sessions.slice(0, 3).map((session, index) => <p className="caption voice-rail-event" key={String(session.id ?? index)}>{String(session.mode ?? "Voice session")} · {String(session.status ?? "status unavailable")}</p>) : <p className="caption">No activity yet.</p>}
      </section>
    </aside>;
  }
  if (route === "vault") return <aside className="p-rail">
    <section className="p-rail-section">
      <div className="p-rail-heading"><h3>Private by design</h3><LockKeyhole className="icon sm" aria-hidden="true" /></div>
      <article className="p-item"><div className="square-icon"><LockKeyhole className="icon sm" aria-hidden="true" /></div><div className="p-item-copy"><strong>Mask by default</strong><small>Never expose secret values in page source</small></div></article>
      <article className="p-item"><div className="square-icon"><FileClock className="icon sm" aria-hidden="true" /></div><div className="p-item-copy"><strong>Time-limited access</strong><small>Reveal only after verified authorization</small></div></article>
      <article className="p-item"><div className="square-icon"><Shield className="icon sm" aria-hidden="true" /></div><div className="p-item-copy"><strong>Trusted audit logs</strong><small>Backend records protected secret operations</small></div></article>
      <div className="p-note section-space"><AlertCircle className="icon sm" aria-hidden="true" /><span>{definition.note}</span></div>
    </section>
    <section className="p-rail-section"><div className="p-rail-heading"><h3>Connection</h3><CloudOff className="icon sm" aria-hidden="true" /></div><div className="row"><div className="square-icon"><Icon className="icon" aria-hidden="true" /></div><div className="flex1"><strong className="small">Vault</strong><div className="caption">{connectionLabel}</div></div></div></section>
    <div className="p-rail-foot"><CircleHelp className="icon sm" aria-hidden="true" /><span>Protected data remains hidden until permission is confirmed.</span></div>
  </aside>;
  if (route === "knowledge") return <aside className="p-rail">
    <section className="p-rail-section">
      <div className="p-rail-heading"><h3>Workspace overview</h3><BookOpen className="icon sm" aria-hidden="true" /></div>
      <div className="demo-metric"><strong>—</strong><span>indexed sources · count unavailable</span></div>
      <div className="demo-metric"><strong>—</strong><span>verified activity</span></div>
      <button className="btn sm" type="button" disabled title="Export requires connected indexed sources"><FileDown className="icon sm" />Export unavailable</button>
    </section>
    <section className="p-rail-section">
      <div className="p-rail-heading"><h3>How it works</h3></div>
      <p className="caption">Connect a knowledge source to index documents and search with citations.</p>
      <button className="btn sm section-space" type="button" data-nav="settings">Open settings</button>
    </section>
    <section className="p-rail-section"><div className="p-rail-heading"><h3>Latest events</h3><Activity className="icon sm" aria-hidden="true" /></div><p className="caption">No verified activity loaded.</p></section>
  </aside>;
  return <aside className="p-rail">
    <section className="p-rail-section">
      <div className="p-rail-heading"><h3>Connection</h3><CloudOff className="icon sm" aria-hidden="true" /></div>
      <div className="row"><div className="square-icon"><Icon className="icon" aria-hidden="true" /></div><div className="flex1"><strong className="small">{definition.title}</strong><div className="caption">{connectionLabel}</div></div></div>
      <div className="p-note section-space"><AlertCircle className="icon sm" aria-hidden="true" /><span>{definition.note}</span></div>
    </section>
    <section className="p-rail-section"><div className="p-rail-heading"><h3>Workspace</h3><Settings2 className="icon sm" aria-hidden="true" /></div><div className="p-prefs"><div><Layers3 className="icon sm" aria-hidden="true" /><strong>{definition.subject}</strong></div><div><CheckCircle2 className="icon sm" aria-hidden="true" /><strong>Actions require a verified connection</strong></div></div></section>
    <div className="p-rail-foot"><CircleHelp className="icon sm" aria-hidden="true" /><span>{route === "vault" || route === "security" ? "Protected data remains hidden until permission is confirmed." : "This frontend does not simulate service activity."}</span></div>
  </aside>;
}

export const rowsOf = recordsAt<JsonRecord>;

export function BackendResult({ title, result, onClose }: { title: string; result: unknown; onClose?: () => void }) {
  if (result === null || result === undefined) return null;
  return <section className="p-record-section">
    <h4>{title}</h4>
    <pre style={{ fontFamily: "var(--font-mono)", fontSize: 12, background: "var(--surface)", borderRadius: 6, padding: 12, maxHeight: 280, overflow: "auto", whiteSpace: "pre-wrap", margin: 0 }}>{JSON.stringify(result, null, 2)}</pre>
    {onClose && <button className="btn sm" type="button" onClick={onClose} style={{ marginTop: 8 }}>Close</button>}
  </section>;
}

export const isRetracted = (fact: JsonRecord): boolean => Boolean(String(fact.retracted_at ?? "").trim());

export function LogsViewer({ path, label }: { path: string; label: string }) {
  const q = useQuery({ queryKey: ["logs", path], queryFn: ({ signal }) => apiGet(path, signal), staleTime: 10_000 });
  const payload = q.data as { lines?: unknown; logs?: unknown } | undefined;
  const rawLines = Array.isArray(payload?.lines) ? payload.lines : Array.isArray(payload?.logs) ? payload.logs : [];
  const lines = rawLines.map((line) => {
    if (typeof line === "string") return line;
    if (!line || typeof line !== "object" || Array.isArray(line)) return "";
    const record = line as JsonRecord;
    const prefix = [record.created_at, record.level].filter(value => typeof value === "string" && value.trim()).join(" · ");
    return [prefix, record.message ?? record.text ?? record.line].filter(value => typeof value === "string" && value.trim()).join(" — ");
  }).filter(Boolean);
  return <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, background: "var(--surface)", borderRadius: 6, padding: 12, overflowX: "auto", maxHeight: 300, overflowY: "auto" }}>
    {q.isLoading ? <p className="caption">Loading {label}…</p> : q.error ? <p className="caption">{apiConnectionMessage(q.error)}</p> : lines.length === 0 ? <p className="caption">No log entries.</p> : lines.map((line, i) => <div key={i}>{line}</div>)}
  </div>;
}
