import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { AlertCircle, BarChart3, Check, Fingerprint, Plus, RotateCcw, Search as SearchIcon, X } from "lucide-react";
import { apiConnectionMessage, createProvenanceFact, getProvenanceFact, listProvenanceFacts, retractProvenanceFact, restoreProvenanceFact, searchProvenanceFacts, type FactProvenanceSourceInput, type JsonRecord } from "../../../../api/client";
import { asRecord, recordAt } from "../../../../api/records";
import * as Dialog from "../../../../components/ui/dialog";
import { rowsOf, isRetracted, EmptyState } from '../../shared';
import { FactSourceList } from './FactSourceList';

export function FactProvenanceWorkspace({ tab, data, query: lq }: { tab: string; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const client = useQueryClient();
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");
  const [detail, setDetail] = useState<JsonRecord | null>(null);
  const [searchTerm, setSearchTerm] = useState("");
  const [searchResults, setSearchResults] = useState<JsonRecord[] | null>(null);
  const [newFact, setNewFact] = useState("");
  const [newFactType, setNewFactType] = useState("statement");
  const [newConfidence, setNewConfidence] = useState("1");
  const [sourceType, setSourceType] = useState("");
  const [sourceReference, setSourceReference] = useState("");
  const [sourceConfidence, setSourceConfidence] = useState("1");
  const [pending, setPending] = useState<{ action: "retract" | "restore"; fact: JsonRecord } | null>(null);
  const searchGeneration = useRef(0);
  const [retractReason, setRetractReason] = useState("");
  const [retractEvidence, setRetractEvidence] = useState("");
  const [retractedBy, setRetractedBy] = useState("");

  // Search and reload snapshots follow one tab's filter; do not carry them to another.
  useEffect(() => {
    searchGeneration.current += 1;
    setSearchResults(null);
  }, [tab]);

  const facts = rowsOf(data?.facts, "facts", "items");
  const statistics = (data?.statistics ?? {}) as JsonRecord;
  const rows = searchResults ?? facts;

  const refresh = () => client.invalidateQueries({ queryKey: advancedQueryKeys.route("factprovenance") });
  const run = useMutation({
    mutationFn: async ({ message, operation }: { message: string; operation: () => Promise<unknown> }) => ({ message, value: await operation() }),
    onSuccess: async ({ message, value }) => {
      setError(""); setFeedback(message);
      const returned = recordAt(asRecord(value), "fact");
      if (returned) setDetail(returned);
      searchGeneration.current += 1;
      setSearchResults(null);
      await refresh();
    },
    onError: cause => { setFeedback(""); setError(apiConnectionMessage(cause)); },
  });
  const search = useMutation({
    mutationFn: ({ term }: { term: string; activeOnly: boolean; generation: number }) => searchProvenanceFacts(term),
    onSuccess: (payload, variables) => {
      if (variables.generation !== searchGeneration.current) return;
      setError(""); setFeedback("");
      const results = rowsOf(payload, "results", "facts", "items");
      setSearchResults(variables.activeOnly ? results.filter(fact => !isRetracted(fact)) : results);
    },
    onError: (cause, variables) => {
      if (variables.generation !== searchGeneration.current) return;
      setSearchResults(null); setFeedback(""); setError(apiConnectionMessage(cause));
    },
  });
  // Re-reads the list route directly so the shown rows can be refreshed without
  // waiting for the shared screen poll, and so a search can be cleared back to
  // the live list for the current tab's active_only setting.
  const reload = useMutation({
    mutationFn: ({ activeOnly }: { activeOnly: boolean; generation: number }) => listProvenanceFacts("default", { activeOnly }),
    onSuccess: (payload, variables) => {
      if (variables.generation !== searchGeneration.current) return;
      setError(""); setFeedback(""); setSearchResults(rowsOf(payload, "facts", "items"));
    },
    onError: (cause, variables) => {
      if (variables.generation !== searchGeneration.current) return;
      setFeedback(""); setError(apiConnectionMessage(cause));
    },
  });
  const openDetail = useMutation({
    mutationFn: (factId: string) => getProvenanceFact(factId),
    onSuccess: payload => {
      setError("");
      setDetail(recordAt(payload, "fact"));
    },
    onError: cause => { setDetail(null); setError(apiConnectionMessage(cause)); },
  });
  const start = (message: string, operation: () => Promise<unknown>) => { setError(""); setFeedback(""); run.mutate({ message, operation }); };
  const busy = run.isPending || search.isPending || openDetail.isPending || reload.isPending;
  const notices = <>{error && <p className="caption" role="alert">{error}</p>}{feedback && <p className="caption" role="status">{feedback}</p>}</>;

  const closeConfirm = () => { setPending(null); setRetractReason(""); setRetractEvidence(""); setRetractedBy(""); };
  const confirmPending = () => {
    if (!pending) return;
    const id = String(pending.fact.id ?? "");
    if (!id) { setError("This fact has no id, so the backend cannot act on it."); return; }
    if (pending.action === "retract") {
      const reason = retractReason.trim();
      if (!reason) { setError("The backend requires a retraction reason."); return; }
      start("Fact retracted. The record and its sources are kept and can be restored.", () => retractProvenanceFact(id, {
        reason,
        evidence: retractEvidence.trim(),
        ...(retractedBy.trim() ? { retracted_by: retractedBy.trim() } : {}),
      }));
    } else {
      start("Fact restored. The retraction has been reversed.", () => restoreProvenanceFact(id));
    }
    closeConfirm();
  };

  const statisticsPanel = <section className="p-card">
    <div className="p-card-heading"><h3>Provenance statistics</h3><span className="p-fixture"><BarChart3 className="icon xs" aria-hidden="true" />project default</span></div>
    {lq.isLoading ? <p className="caption" role="status">Loading statistics…</p>
      : Boolean(lq.error) ? <p className="caption" role="alert">{apiConnectionMessage(lq.error)}</p>
        : <div className="demo-detail-grid">
            <div><small>Total facts</small><strong>{String(statistics.total_facts ?? "—")}</strong></div>
            <div><small>Active facts</small><strong>{String(statistics.active_facts ?? "—")}</strong></div>
            <div><small>Retracted facts</small><strong>{String(statistics.retracted_facts ?? "—")}</strong></div>
            <div><small>Recorded sources</small><strong>{String(statistics.total_sources ?? "—")}</strong></div>
            <div><small>Retraction events</small><strong>{String(statistics.total_retractions ?? "—")}</strong></div>
          </div>}
  </section>;

  const confirmDialog = <Dialog.Root open={Boolean(pending)} onOpenChange={open => { if (!open) closeConfirm(); }}>
    <Dialog.Portal><Dialog.Overlay /><Dialog.Content className="advanced-integration-dialog">
      <div className="advanced-integration-heading">
        <Dialog.Title className="second-app-dialog-title">{pending?.action === "restore" ? "Restore this fact?" : "Retract this fact?"}</Dialog.Title>
        <Dialog.Close asChild><button className="icon-button" type="button" aria-label="Close confirmation"><X size={16} aria-hidden="true" /></button></Dialog.Close>
      </div>
      <Dialog.Description className="second-app-dialog-description">{pending?.action === "restore"
        ? "Restoring clears the retraction and makes this fact active again. Its retraction history is kept."
        : "Retracting marks the fact as no longer relied upon. The fact and its sources are not deleted, and you can restore it later."}</Dialog.Description>
      <p className="caption">{String(pending?.fact.fact ?? "")}</p>
      {pending?.action === "retract" && <>
        <label className="demo-form-field">Reason (required by the backend)<textarea className="input" rows={3} value={retractReason} onChange={event => setRetractReason(event.target.value)} /></label>
        <label className="demo-form-field">Evidence (optional)<textarea className="input" rows={2} value={retractEvidence} onChange={event => setRetractEvidence(event.target.value)} /></label>
        <label className="demo-form-field">Retracted by (optional)<input className="input" value={retractedBy} onChange={event => setRetractedBy(event.target.value)} placeholder="system" /></label>
      </>}
      <div className="advanced-integration-actions">
        <button type="button" className="btn" onClick={closeConfirm}>Cancel</button>
        <button type="button" className="btn primary" disabled={busy || (pending?.action === "retract" && !retractReason.trim())} onClick={confirmPending}>
          {pending?.action === "restore" ? <><RotateCcw className="icon sm" />Restore fact</> : <><AlertCircle className="icon sm" />Retract fact</>}
        </button>
      </div>
    </Dialog.Content></Dialog.Portal>
  </Dialog.Root>;

  const detailPanel = detail && <section className="p-card">
    <div className="p-card-heading">
      <h3>Fact detail</h3>
      <div className="row" style={{ gap: 8 }}>
        <span className="p-fixture">{isRetracted(detail) ? "Retracted" : "Active"}</span>
        <button className="btn sm" type="button" onClick={() => setDetail(null)}>Close</button>
      </div>
    </div>
    <p>{String(detail.fact ?? "")}</p>
    <div className="demo-detail-grid">
      <div><small>Fact id</small><strong>{String(detail.id ?? "—")}</strong></div>
      <div><small>Type</small><strong>{String(detail.fact_type ?? "—")}</strong></div>
      <div><small>Confidence</small><strong>{String(detail.confidence ?? "—")}</strong></div>
      <div><small>Recorded</small><strong>{String(detail.created_at ?? "—")}</strong></div>
      <div><small>Project</small><strong>{String(detail.project ?? "—")}</strong></div>
      <div><small>Retracted at</small><strong>{isRetracted(detail) ? String(detail.retracted_at) : "Not retracted"}</strong></div>
    </div>
    <div className="p-record-section section-space"><h4>Sources</h4><FactSourceList sources={rowsOf(detail.sources)} /></div>
    <div className="p-record-section section-space"><h4>Retraction history</h4>
      {rowsOf(detail.retractions).length === 0 ? <p className="caption">This fact has never been retracted.</p>
        : <ul className="p-list">{rowsOf(detail.retractions).map((entry, index) => <li className="p-list-row" key={String(entry.id ?? index)}>
            <span className="square-icon sm"><AlertCircle className="icon sm" aria-hidden="true" /></span>
            <div className="flex1">
              <strong>{String(entry.reason ?? "No reason recorded")}</strong>
              <small className="muted">by {String(entry.retracted_by ?? "unknown")} · {String(entry.created_at ?? "")}{entry.evidence ? ` · evidence: ${String(entry.evidence)}` : ""}</small>
            </div>
            <span className="p-fixture">{String(entry.restored_at ?? "").trim() ? `restored ${String(entry.restored_at)}` : "in effect"}</span>
          </li>)}</ul>}
    </div>
  </section>;

  if (tab === "Statistics") return <>{statisticsPanel}{notices}{confirmDialog}</>;

  if (tab === "Record a fact") return <>
    <section className="p-card">
      <div className="p-card-heading"><h3>Record a fact with its sources</h3></div>
      <p className="muted small">The fact is stored against this project together with the source references you provide. Ordinary identical facts are de-duplicated within the project; profile-field links keep a separate stable identity per field.</p>
      <form onSubmit={(event: FormEvent) => {
        event.preventDefault();
        const confidence = Number(newConfidence);
        if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1) { setFeedback(""); setError("Confidence must be a number between 0 and 1."); return; }
        const sources: FactProvenanceSourceInput[] = [];
        if (sourceType.trim() && sourceReference.trim()) {
          const sourceScore = Number(sourceConfidence);
          if (!Number.isFinite(sourceScore) || sourceScore < 0 || sourceScore > 1) { setFeedback(""); setError("Source confidence must be a number between 0 and 1."); return; }
          sources.push({ source_type: sourceType.trim(), source_reference: sourceReference.trim(), confidence: sourceScore });
        }
        start("Fact recorded by the provenance service.", () => createProvenanceFact({
          fact: newFact.trim(), fact_type: newFactType.trim() || "statement", confidence, ...(sources.length ? { sources } : {}),
        }));
      }}>
        <label className="demo-form-field">Fact<textarea className="input" rows={3} value={newFact} onChange={event => setNewFact(event.target.value)} required /></label>
        <label className="demo-form-field">Fact type<select className="select" value={newFactType} onChange={event => setNewFactType(event.target.value)}>
          <option value="statement">statement</option><option value="observation">observation</option><option value="inference">inference</option>
        </select></label>
        <label className="demo-form-field">Confidence (0–1)<input className="input" type="number" min="0" max="1" step="0.05" value={newConfidence} onChange={event => setNewConfidence(event.target.value)} /></label>
        <h4 className="section-space">Provenance source (optional)</h4>
        <label className="demo-form-field">Source type<input className="input" value={sourceType} onChange={event => setSourceType(event.target.value)} placeholder="document, conversation, observation" /></label>
        <label className="demo-form-field">Source reference<input className="input" value={sourceReference} onChange={event => setSourceReference(event.target.value)} placeholder="Document id, URL or message id" /></label>
        <label className="demo-form-field">Source confidence (0–1)<input className="input" type="number" min="0" max="1" step="0.05" value={sourceConfidence} onChange={event => setSourceConfidence(event.target.value)} /></label>
        <button className="btn primary" disabled={busy || !newFact.trim()}><Plus className="icon sm" />Record fact</button>
      </form>
      {notices}
    </section>
    {detailPanel}
    {confirmDialog}
  </>;

  // Facts and All facts tabs.
  return <>
    <section className="p-card">
      <div className="p-card-heading">
        <h3>{tab === "All facts" ? "All recorded facts, including retracted" : "Active facts"}</h3>
        <span className="p-fixture">{rows.length} {rows.length === 1 ? "fact" : "facts"}{searchResults ? " · search result" : ""}</span>
      </div>
      <form className="row section-space" style={{ gap: 8 }} onSubmit={(event: FormEvent) => {
        event.preventDefault();
        const term = searchTerm.trim();
        const generation = ++searchGeneration.current;
        if (!term) { setSearchResults(null); return; }
        setError(""); setFeedback(""); search.mutate({ term, activeOnly: tab !== "All facts", generation });
      }}>
        <label className="search-field flex1"><SearchIcon className="icon sm" aria-hidden="true" />
          <input aria-label="Search recorded facts" placeholder="Search fact text…" value={searchTerm} onChange={event => setSearchTerm(event.target.value)} />
        </label>
        <button className="btn primary" disabled={busy || !searchTerm.trim()}><SearchIcon className="icon sm" />Search</button>
        {searchResults && <button className="btn" type="button" onClick={() => { searchGeneration.current += 1; setSearchResults(null); setSearchTerm(""); }}>Clear search</button>}
        <button className="btn" type="button" disabled={busy} onClick={() => {
          setSearchTerm("");
          const generation = ++searchGeneration.current;
          reload.mutate({ activeOnly: tab !== "All facts", generation });
        }}><RotateCcw className="icon sm" />Reload facts</button>
      </form>
      {notices}
      {lq.isLoading ? <p className="caption" role="status">Loading facts…</p>
        : Boolean(lq.error) ? <p className="caption" role="alert">{apiConnectionMessage(lq.error)}</p>
          : rows.length === 0 ? <EmptyState icon={Fingerprint} title="No recorded facts" detail="Record a fact to track where a piece of personal context came from." />
            : <div className="p-list">{rows.map((fact, index) => {
                const id = String(fact.id ?? "");
                const retracted = isRetracted(fact);
                const sources = rowsOf(fact.sources);
                return <article className="p-list-row" key={id || index} data-fact-id={id} data-retracted={retracted ? "true" : "false"}>
                  <span className="square-icon sm">{retracted ? <AlertCircle className="icon sm" aria-hidden="true" /> : <Check className="icon sm" aria-hidden="true" />}</span>
                  <div className="flex1">
                    <strong>{String(fact.fact ?? (id || "Fact"))}</strong>
                    <small className="muted">
                      {String(fact.fact_type ?? "statement")} · confidence {String(fact.confidence ?? "—")} · {sources.length} {sources.length === 1 ? "source" : "sources"}
                      {sources.length > 0 ? ` (${sources.map(source => String(source.source_type ?? "source")).join(", ")})` : ""}
                      {fact.created_at ? ` · ${String(fact.created_at)}` : ""}
                      {retracted ? ` · retracted ${String(fact.retracted_at)}${fact.retraction_reason ? `: ${String(fact.retraction_reason)}` : ""}` : ""}
                    </small>
                  </div>
                  <span className="p-fixture">{retracted ? "Retracted" : "Active"}</span>
                  <button className="btn sm" type="button" disabled={busy || !id} onClick={() => openDetail.mutate(id)}>Open</button>
                  {retracted
                    ? <button className="btn sm" type="button" disabled={busy || !id} onClick={() => { setError(""); setFeedback(""); setPending({ action: "restore", fact }); }}><RotateCcw className="icon sm" />Restore</button>
                    : <button className="btn sm" type="button" disabled={busy || !id} onClick={() => { setError(""); setFeedback(""); setPending({ action: "retract", fact }); }}><AlertCircle className="icon sm" />Retract</button>}
                </article>;
              })}</div>}
    </section>
    {detailPanel}
    {statisticsPanel}
    {confirmDialog}
  </>;
}
