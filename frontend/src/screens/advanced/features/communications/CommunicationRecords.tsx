import { activeProject } from '../../../../api/projectContext';
import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { Answered } from "../../../../components/loadState";
import { useEffect, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { CalendarClock, CalendarDays, Mail } from "lucide-react";
import { enc, apiConnectionMessage, type JsonRecord } from "../../../../api/client";
import { ADVANCED_SECTION_ERROR } from "../../../../api/client";
import { rowsOf, apiPost, apiDelete, EmptyState, recordTitle, recordSummary } from '../../shared';
import { ContactsPanel } from './ContactsPanel';
import { EmailAccountForm } from './EmailAccountForm';
import { OAuthMailboxConnect } from './OAuthMailboxConnect';

export function CommunicationRecords({ tab, data }: { tab: string; data?: Record<string, JsonRecord> }) {
  const queryClient = useQueryClient();
  const [search, setSearch] = useState("");
  const [title, setTitle] = useState("");
  const [startsAt, setStartsAt] = useState("");
  const [endsAt, setEndsAt] = useState("");
  const [allowExternal, setAllowExternal] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [selectedSentId, setSelectedSentId] = useState("");
  const [sentSearch, setSentSearch] = useState("");
  // Consent to contact a provider belongs to the tab where it was given.
  useEffect(() => { setAllowExternal(false); }, [tab]);
  const contacts = rowsOf(data?.contacts?.contacts);
  const events = rowsOf(data?.events?.events);
  const sent = rowsOf(data?.sent?.sent);
  const visibleSent = sent.filter((item) => `${item.subject ?? ""} ${item.body ?? ""} ${Array.isArray(item.recipients) ? item.recipients.join(" ") : ""}`.toLowerCase().includes(sentSearch.toLowerCase().trim()));
  const selectedSent = visibleSent.find((item) => item.id === selectedSentId) ?? visibleSent[0];
  const deleteSent = useMutation({
    mutationFn: (id: string) => apiDelete(`/api/communication/sent/${enc(id)}?project=${encodeURIComponent(activeProject())}`),
    onSuccess: async () => { setSelectedSentId(""); setFeedback("Local Sent record deleted. Provider delivery cannot be recalled."); await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.tab("communications", "Sent") }); },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const scheduled = rowsOf(data?.scheduled?.scheduled);
  const add = useMutation({
    mutationFn: ({ path, body }: { path: string; body: JsonRecord }) => apiPost(path, body),
    onSuccess: async () => {
      setFeedback("Saved by the backend."); setTitle(""); setStartsAt(""); setEndsAt("");
      await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("communications") });
    },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const sync = useMutation({
    mutationFn: () => apiPost("/api/communication/sync", { platform: "email", project: activeProject(), allow_external: true }),
    onSuccess: async (result) => { setFeedback(`Backend sync result: ${String((result.run as JsonRecord | undefined)?.status ?? "response received")}.`); setAllowExternal(false); await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("communications") }); },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const process = useMutation({
    mutationFn: () => apiPost("/api/communication/scheduled/process", { project: activeProject(), allow_external: true }),
    onSuccess: async (result) => { setFeedback(`Backend processed ${String(result.count ?? 0)} due scheduled send(s).`); setAllowExternal(false); await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("communications") }); },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });

  

  if (tab === "Contacts") return <ContactsPanel commContacts={contacts} data={data} search={search} onSearchChange={setSearch} onFeedback={setFeedback} feedback={feedback} addIsPending={add.isPending} addIsError={add.isError} onAdd={(name, email, notes) => add.mutateAsync({ path: "/api/contacts", body: { name, handles: email ? { email } : {}, notes: notes || undefined, project: activeProject() } })} />;

  if (tab === "Calendar") return <section className="p-card">
    <div className="p-card-heading"><h3>Communication calendar</h3><Answered quiet><span className="p-fixture">{events.length} backend records</span></Answered></div>
    {!events.length ? <EmptyState icon={CalendarDays} title="No communication events" detail="Events are loaded from the communications service." /> : <div className="p-record-sections">{events.map((event, index) => <article className="p-record-section" key={String(event.id ?? index)}><h4>{recordTitle(event)}</h4><p className="caption">{String(event.starts_at ?? "Time unavailable")} – {String(event.ends_at ?? "")}</p>{recordSummary(event, "communications") && <p className="caption">{recordSummary(event, "communications")}</p>}</article>)}</div>}
    <details className="p-record-section section-space"><summary>Add local calendar event</summary><form onSubmit={(event) => { event.preventDefault(); setFeedback(""); add.mutate({ path: "/api/communication/calendar", body: { title: title.trim(), starts_at: new Date(startsAt).toISOString(), ends_at: new Date(endsAt).toISOString(), attendees: [], project: activeProject(), calendar_id: "local", source: "local" } }); }}><label className="demo-form-field">Title<input className="input" value={title} onChange={(event) => setTitle(event.target.value)} required /></label><label className="demo-form-field">Starts<input className="input" type="datetime-local" value={startsAt} onChange={(event) => setStartsAt(event.target.value)} required /></label><label className="demo-form-field">Ends<input className="input" type="datetime-local" value={endsAt} onChange={(event) => setEndsAt(event.target.value)} required /></label><button className="btn primary" disabled={add.isPending || !title.trim() || !startsAt || !endsAt || new Date(endsAt) < new Date(startsAt)}>{add.isPending ? "Saving…" : "Save event"}</button></form></details>
    {feedback && <p role={add.isError ? "alert" : "status"} className="caption">{feedback}</p>}
  </section>;

  if (tab === "Sent") return <section className="p-card"><div className="p-card-heading"><h3>Sent</h3><Answered quiet><span className="p-fixture">{sent.length} recorded messages</span></Answered></div>
    <label className="communications-inbox-search"><Mail className="icon sm" aria-hidden="true" /><input aria-label="Search sent messages" value={sentSearch} onChange={(event) => setSentSearch(event.target.value)} placeholder="Search sent mail…" /><span className="caption">{visibleSent.length} shown</span></label>
    <div className="p-mail-shell p-mail-live"><div className="p-mail-list" aria-label="Sent messages">{visibleSent.length ? visibleSent.map((message, index) => <button className={`p-item p-mail-item${selectedSent?.id === message.id ? " active" : ""}`} key={String(message.id ?? index)} type="button" aria-pressed={selectedSent?.id === message.id} onClick={() => setSelectedSentId(String(message.id ?? ""))}><span className="p-item-copy"><strong>{recordTitle(message)}</strong><small>To {Array.isArray(message.recipients) ? message.recipients.map(String).join(", ") : "recipient unavailable"} · {String(message.status ?? "status unavailable")}</small></span><span className="p-item-meta">{String(message.created_at ?? "")}</span></button>) : <EmptyState icon={Mail} title={sentSearch ? "No matching sent mail" : "No sent messages"} detail="Sent records appear here after the backend records a send." />}</div>
      <article className="p-mail-reader" aria-live="polite">{selectedSent ? <><div className="p-mail-top"><h2>{recordTitle(selectedSent)}</h2><p className="caption">To {Array.isArray(selectedSent.recipients) ? selectedSent.recipients.map(String).join(", ") : "recipient unavailable"} · {String(selectedSent.created_at ?? "")}</p><p className="caption">Delivery status: {String(selectedSent.status ?? "unknown")}</p><button className="btn sm danger" type="button" disabled={deleteSent.isPending} onClick={() => { if (window.confirm("Delete this local Sent record? This cannot recall an email already delivered by the provider.")) deleteSent.mutate(String(selectedSent.id ?? "")); }}>Delete Sent record</button></div><div className="p-mail-body">{String(selectedSent.body ?? "")}</div></> : <EmptyState icon={Mail} title="Select sent mail" detail="Choose a message to read its recorded content." />}</article></div>
    {feedback && <p className="caption" role={deleteSent.isError ? "alert" : "status"}>{feedback}</p>}
  </section>;

  if (tab === "Scheduled") return <section className="p-card"><div className="p-card-heading"><h3>Scheduled sends</h3><Answered quiet><span className="p-fixture">{scheduled.length} backend records</span></Answered></div>{!scheduled.length ? <EmptyState icon={CalendarClock} title="No scheduled sends" detail="Schedule an approved draft from Drafts. Due sends are processed only after explicit confirmation." /> : <div className="p-record-sections">{scheduled.map((item, index) => <article className="p-record-section" key={String(item.id ?? index)}><h4>{String(item.draft_id ?? "Draft")}</h4><p className="caption">{String(item.status ?? "status unavailable")} · scheduled for {String(item.send_at ?? "time unavailable")}</p>{Boolean(item.result && typeof item.result === "object") && <p className="caption">{recordSummary(item.result as JsonRecord, "communications")}</p>}</article>)}</div>}
    <div className="p-record-section section-space"><label className="row"><input type="checkbox" checked={allowExternal} onChange={(event) => setAllowExternal(event.target.checked)} />I explicitly authorize processing due sends, which may deliver approved messages externally.</label><button className="btn primary" type="button" disabled={!allowExternal || process.isPending || !scheduled.some((item) => item.status === "scheduled" && Date.parse(String(item.send_at ?? "")) <= Date.now())} onClick={() => { setFeedback(""); process.mutate(); }}>{process.isPending ? "Processing due sends…" : "Process due sends"}</button><p className="caption">Only backend due items are processed. If the checkbox stays off, no send request is made.</p></div>{feedback && <p role={process.isError ? "alert" : "status"} className="caption">{feedback}</p>}</section>;

  if (tab === "Connected accounts") {
    const connectors = rowsOf(data?.connectors?.connectors);
    const accounts = rowsOf(data?.accounts?.accounts);
    const providers = rowsOf(data?.providers?.providers);
    const runs = rowsOf(data?.sync_runs?.runs);
    const emailEnabled = connectors.some((item) => item.id === "email" && item.enabled === true);
    return <section className="p-card"><div className="p-card-heading"><h3>Connected accounts</h3><Answered quiet><span className="p-fixture">{accounts.length} accounts · {connectors.length} connectors</span></Answered></div>
      {!accounts.length ? <Answered><p className="muted small">No OAuth accounts are connected. Connect one below or use an app password with a provider that supports it.</p></Answered> : <div className="p-record-sections">{accounts.map((account, index) => <article className="p-record-section" key={String(account.id ?? index)}><h4>{String(account.label ?? account.provider ?? "Account")}</h4><p className="caption">{String(account.platform ?? "platform unavailable")} · {String(account.status ?? "status unavailable")} · token {account.token_present === true ? "present" : "not present"}</p></article>)}</div>}
      <div className="p-record-section section-space"><h4>Connector status</h4>{!connectors.length ? <Answered><p className="caption">No connector states returned.</p></Answered> : connectors.map((connector, index) => <p className="caption" key={String(connector.id ?? index)}>{String(connector.label ?? connector.platform ?? connector.id)} · {connector.enabled === true ? "enabled" : "disabled"} · capabilities {Array.isArray(connector.capabilities) ? connector.capabilities.map(String).join(", ") : "not reported"}</p>)}</div>
      <OAuthMailboxConnect providers={providers} />
      <EmailAccountForm key={data?.connectors ? "loaded" : "loading"} connector={connectors.find((item) => item.id === "email")} accounts={accounts} />
      <div className="p-record-section section-space"><h4>Email inbox sync</h4><p className="caption">External polling is available only when the backend email connector is enabled and configured. The backend reports the actual run state.</p><label className="row"><input type="checkbox" checked={allowExternal} onChange={(event) => setAllowExternal(event.target.checked)} />I explicitly authorize one external inbox poll now.</label><button className="btn primary" type="button" disabled={!emailEnabled || !allowExternal || sync.isPending} onClick={() => { setFeedback(""); sync.mutate(); }}>{sync.isPending ? "Polling provider…" : "Sync email inbox"}</button><Answered>{!emailEnabled && !data?.connectors?.[ADVANCED_SECTION_ERROR] && <p className="caption">Email connector is not enabled by the backend; sync is unavailable.</p>}</Answered></div>
      <div className="p-record-section section-space"><h4>Recent sync runs</h4>{!runs.length ? <Answered><p className="caption">No backend sync runs.</p></Answered> : runs.slice(0, 10).map((run, index) => <p className="caption" key={String(run.id ?? index)}>{String(run.platform ?? "connector")} · {String(run.status ?? "unknown")} · {String(run.started_at ?? "")}{run.error ? ` · ${String(run.error)}` : ""}</p>)}</div>
      {feedback && <p role={sync.isError ? "alert" : "status"} className="caption">{feedback}</p>}
    </section>;
  }
  return null;
}
