import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { Answered } from "../../../../components/loadState";
import { useEffect, useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Fingerprint, Plus } from "lucide-react";
import { apiConnectionMessage, createProvenanceFact, listProvenanceFacts, type JsonRecord } from "../../../../api/client";
import { activeProject } from "../../../../api/projectContext";
import { asRecord, recordsAt } from "../../../../api/records";
import { apiPost, ActionResult } from '../../shared';
import { PreferenceWhy } from './PreferenceWhy';

function sourceRowsForProfile(facts: JsonRecord[], profileId: string): Array<{ fact: JsonRecord; field: string }> {
  const prefix = `${profileId || "twin-profile"}:`;
  return facts.flatMap(fact => recordsAt(fact.sources).flatMap(source => {
    const reference = String(source.source_reference ?? "");
    return source.source_type === "personal_context_profile_field" && reference.startsWith(prefix)
      ? [{ fact, field: reference.slice(prefix.length) }]
      : [];
  }));
}

function redactProfileValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(redactProfileValue);
  if (!value || typeof value !== "object") return value;
  return Object.fromEntries(Object.entries(value as Record<string, unknown>)
    .filter(([key]) => !/(password|secret|token|credential|api[_-]?key|private[_-]?key|authorization)/i.test(key))
    .map(([key, nested]) => [key, redactProfileValue(nested)]));
}

export function TwinOperations({ tab, data }: { tab: string; data?: Record<string, JsonRecord> }) {
  const client = useQueryClient();
  const [context, setContext] = useState("");
  const [goal, setGoal] = useState("");
  const [feedback, setFeedback] = useState("");
  const [result, setResult] = useState<JsonRecord>({});
  const [linkingField, setLinkingField] = useState<string | null>(null);
  const [sourceType, setSourceType] = useState("user_input");
  const [sourceReference, setSourceReference] = useState("");
  const [provenanceError, setProvenanceError] = useState("");
  const [provenanceFeedback, setProvenanceFeedback] = useState("");
  // A suggestion or save result belongs to the tab that requested it.
  useEffect(() => { setFeedback(""); setResult({}); }, [tab]);
  const profileResponse = asRecord(data?.profile);
  const profile = asRecord(profileResponse.profile);
  const profileId = String(profileResponse.id ?? "");
  const project = String(profileResponse.project ?? activeProject());
  const profileFacts = useQuery({
    queryKey: ["twin-profile-field-provenance", project, profileId],
    queryFn: () => listProvenanceFacts(project, { activeOnly: false, limit: 500 }),
    enabled: tab === "Profile" || tab === "Sources",
  });
  const linkedFacts = recordsAt(profileFacts.data, "facts");
  const linkFact = useMutation({
    mutationFn: (input: { field: string; value: unknown; sourceType: string; sourceReference: string }) => {
      const fieldReference = `${profileId || "twin-profile"}:${input.field}`;
      const safeValue = redactProfileValue(input.value);
      return createProvenanceFact({
        fact: `Profile field "${input.field}" = ${JSON.stringify(safeValue)}`,
        fact_type: "profile_field",
        confidence: 1,
        project,
        sources: [
          { source_type: "personal_context_profile_field", source_reference: fieldReference, confidence: 1 },
          { source_type: input.sourceType, source_reference: input.sourceReference, confidence: 1 },
        ],
      });
    },
    onSuccess: async () => {
      setProvenanceError("");
      setProvenanceFeedback("Source linked to this profile field.");
      setSourceReference("");
      setLinkingField(null);
      await Promise.all([
        client.invalidateQueries({ queryKey: ["twin-profile-field-provenance"] }),
        client.invalidateQueries({ queryKey: advancedQueryKeys.route("factprovenance") }),
      ]);
    },
    onError: error => { setProvenanceFeedback(""); setProvenanceError(apiConnectionMessage(error)); },
  });
  const mutation = useMutation({
    mutationFn: ({ path, body }: { path: string; body: unknown }) => apiPost(path, body),
    onSuccess: async (response, variables) => { setResult(response); setFeedback(variables.path.endsWith("/predict") ? "Prediction returned by the context service. Treat it as a suggestion, not a fact." : variables.path.endsWith("/consolidate") ? "The backend returned its memory-consolidation result." : "The backend saved the selected personal goal."); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("twin") }); },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const predictions = tab === "Preferences";
  const controls = tab === "Data controls";
  if (tab === "Profile") {
    const visibleFields = Object.entries(profile).filter(([key]) => !/(password|secret|token|credential|api[_-]?key)/i.test(key));
    const sourceRows = sourceRowsForProfile(linkedFacts, profileId).filter(row => visibleFields.some(([key]) => key === row.field));
    return <>
      <section className="p-card">
        <div className="p-card-heading"><h3>Profile fields</h3><Answered quiet><span className="p-fixture">{visibleFields.length} fields</span></Answered></div>
        <p className="muted small">Profile values are shown as stored. Link a source only when you can identify what supports the current value; existing values are not assigned invented origins.</p>
        {profileFacts.isLoading ? <p className="caption" role="status">Checking saved source links…</p>
          : profileFacts.isError ? <p className="caption" role="alert">{apiConnectionMessage(profileFacts.error)}</p>
            : visibleFields.length === 0 ? <Answered><p className="caption">No profile fields are stored.</p></Answered>
              : <div className="p-list">{visibleFields.map(([key, value]) => {
                const reference = `${profileId || "twin-profile"}:${key}`;
                const associations = sourceRows.filter(row => row.field === key && recordsAt(row.fact.sources).some(source => source.source_type === "personal_context_profile_field" && source.source_reference === reference));
                return <article className="p-list-row" key={key} data-profile-field={key}>
                  <span className="square-icon sm"><Fingerprint className="icon sm" aria-hidden="true" /></span>
                  <div className="flex1"><strong>{key}</strong><small className="muted">{JSON.stringify(redactProfileValue(value))} · {associations.length} linked {associations.length === 1 ? "fact" : "facts"}</small>
                    {associations.map(({ fact }) => <small className="muted" key={String(fact.id)}>{String(fact.fact)} · {recordsAt(fact.sources).filter(source => source.source_type !== "personal_context_profile_field").map(source => `${String(source.source_type)}: ${String(source.source_reference)}`).join("; ")}</small>)}
                  </div>
                  <button className="btn sm" type="button" disabled={profileFacts.isLoading || linkFact.isPending || !profileId} onClick={() => { setProvenanceError(""); setProvenanceFeedback(""); setSourceType("user_input"); setSourceReference(""); setLinkingField(linkingField === key ? null : key); }}>{linkingField === key ? "Cancel" : "Link source"}</button>
                  {linkingField === key && <form className="p-field-source-form" onSubmit={(event: FormEvent) => { event.preventDefault(); if (!sourceType.trim() || !sourceReference.trim()) return; linkFact.mutate({ field: key, value, sourceType: sourceType.trim(), sourceReference: sourceReference.trim() }); }}>
                    <label className="demo-form-field">Source type<input className="input" value={sourceType} onChange={event => setSourceType(event.target.value)} required /></label>
                    <label className="demo-form-field">Source reference<input className="input" value={sourceReference} onChange={event => setSourceReference(event.target.value)} placeholder="Document ID, conversation ID or user-input reference" required /></label>
                    <button className="btn primary" disabled={linkFact.isPending || !sourceType.trim() || !sourceReference.trim()}><Plus className="icon sm" />{linkFact.isPending ? "Linking…" : "Confirm source"}</button>
                  </form>}
                </article>;
              })}</div>}
        {provenanceError && <p className="caption" role="alert">{provenanceError}</p>}
        {provenanceFeedback && <p className="caption" role="status"><Check className="icon xs" aria-hidden="true" /> {provenanceFeedback}</p>}
      </section>
    </>;
  }
  if (tab === "Sources") {
    const preferenceSources = recordsAt(data?.sources, "sources", "items");
    return <section className="p-card">
      <div className="p-card-heading"><h3>Personal context sources</h3><span className="p-fixture">{preferenceSources.length + linkedFacts.length} records</span></div>
      <p className="muted small">Preference signals and explicitly linked profile facts are shown separately. Topic signals are inferred from interactions; they are not verified user facts.</p>
      <h4 className="section-space">Inferred preference signals</h4>
      {preferenceSources.length === 0 ? <Answered><p className="caption">No inferred preference sources are available.</p></Answered> : <div className="p-list">{preferenceSources.map((source, index) => <article className="p-list-row" key={String(source.id ?? index)}><div className="flex1"><strong>{String(source.topic ?? source.preference ?? source.kind ?? "Preference signal")}</strong><small className="muted">{String(source.source ?? source.source_type ?? "Interaction-derived")}</small></div><span className="p-fixture">Inferred</span></article>)}</div>}
      <h4 className="section-space">Recorded interaction metadata</h4>
      {preferenceSources.length === 0 ? <Answered><p className="caption">No interaction metadata is available. Original interaction text and context are not returned here.</p></Answered> : <div className="p-record-sections">{preferenceSources.map((source, index) => {
        const topics = Array.isArray(source.topics) ? source.topics.filter((topic): topic is string => typeof topic === "string") : [];
        const signals = recordsAt(source.preference_signals);
        return <article className="p-record-section" data-source-id={String(source.id ?? "")} key={`interaction:${String(source.id ?? index)}`}>
          <h4>{String(source.kind ?? source.type ?? "Interaction source")}</h4>
          <p className="caption">{topics.length ? topics.join(", ") : "No extracted topics"}{source.created_at ? ` · ${String(source.created_at)}` : ""}</p>
          {signals.length > 0 && <p className="caption"><strong>Inferred preference signals:</strong> {signals.map(signal => <PreferenceWhy key={String(signal.key ?? signal.value)} topic={String(signal.key ?? signal.value ?? "topic")} />)}</p>}
        </article>;
      })}</div>}
      <h4 className="section-space">Profile field source links</h4>
      {profileFacts.isLoading ? <p className="caption" role="status">Loading linked facts…</p> : profileFacts.isError ? <p className="caption" role="alert">{apiConnectionMessage(profileFacts.error)}</p> : sourceRowsForProfile(linkedFacts, profileId).length === 0 ? <Answered><p className="caption">No profile field sources have been linked.</p></Answered> : <div className="p-list">{sourceRowsForProfile(linkedFacts, profileId).map(({ fact, field }) => <article className="p-list-row" key={`${String(fact.id)}:${field}`}><div className="flex1"><strong>{field}</strong><small className="muted">{String(fact.fact)}</small><small className="muted">{recordsAt(fact.sources).filter(source => source.source_type !== "personal_context_profile_field").map(source => `${String(source.source_type)}: ${String(source.source_reference)}`).join("; ")}</small></div><span className="p-fixture">Source linked</span></article>)}</div>}
    </section>;
  }
  if (!predictions && !controls) return null;
  return <section className="p-card"><div className="p-card-heading"><h3>{predictions ? "Ask for a context suggestion" : "Personal data controls"}</h3></div>
    {predictions ? <form onSubmit={(event) => { event.preventDefault(); setFeedback(""); setResult({}); mutation.mutate({ path: "/api/twin/predict", body: { context: context.trim(), project } }); }}><label className="demo-form-field">Context to consider<textarea className="input" rows={3} value={context} onChange={(event) => setContext(event.target.value)} required /></label><p className="caption">Only the context you enter is sent. The result is an inferred suggestion and may be wrong.</p><button className="btn primary" disabled={mutation.isPending || !context.trim()}>{mutation.isPending ? "Requesting suggestion…" : "Get suggestion"}</button></form> : <><form onSubmit={(event) => { event.preventDefault(); setFeedback(""); setResult({}); mutation.mutate({ path: "/api/twin/goals", body: { title: goal.trim(), project } }); }}><label className="demo-form-field">Goal you choose to track<input className="input" value={goal} onChange={(event) => setGoal(event.target.value)} required /></label><button className="btn" disabled={mutation.isPending || !goal.trim()}>{mutation.isPending ? "Saving…" : "Save personal goal"}</button></form><div className="p-record-section section-space"><p className="caption">Consolidation may update stored personal context. Review the backend response after the operation.</p><button type="button" className="btn" disabled={mutation.isPending} onClick={() => { if (!window.confirm("Consolidate this project's personal context memory now?")) return; setFeedback(""); setResult({}); mutation.mutate({ path: "/api/twin/consolidate", body: { project } }); }}>Consolidate context memory</button></div></>}
    {feedback && <p className="caption" role={mutation.isError ? "alert" : "status"}>{feedback}</p>}{Object.keys(result).length > 0 && <ActionResult route="twin" result={result} />}
    <span className="sr-only">Loaded goals: {recordsAt<JsonRecord>(data?.goals, "goals").length}</span>
  </section>;
}
