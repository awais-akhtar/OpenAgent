import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { Answered } from "../../../../components/loadState";
import { useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Check, LockKeyhole, Network, Play, Settings2, Trash2, X } from "lucide-react";
import { apiConnectionMessage, deleteDeveloperWebhook, dispatchDeveloperWebhook, updateDeveloperWebhook, type DeveloperWebhookUpdate, type JsonRecord } from "../../../../api/client";
import * as Dialog from "../../../../components/ui/dialog";

export function DeveloperWebhookLifecycle({ webhooks }: { webhooks: JsonRecord[] }) {
  const client = useQueryClient();
  const [editingId, setEditingId] = useState("");
  const [eventPattern, setEventPattern] = useState("");
  const [targetUrl, setTargetUrl] = useState("");
  const [enabled, setEnabled] = useState(true);
  const [secretHint, setSecretHint] = useState("");
  const [pendingDelete, setPendingDelete] = useState<JsonRecord | null>(null);
  const [dispatchEvent, setDispatchEvent] = useState("");
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");

  const refresh = () => client.invalidateQueries({ queryKey: advancedQueryKeys.route("developer") });
  const run = useMutation({
    mutationFn: async ({ message, operation }: { message: string; operation: () => Promise<unknown> }) => ({ message, value: await operation() }),
    onSuccess: async ({ message }) => { setError(""); setFeedback(message); await refresh(); },
    onError: cause => { setFeedback(""); setError(apiConnectionMessage(cause)); },
  });
  const start = (message: string, operation: () => Promise<unknown>, onDone?: () => void) => { setError(""); setFeedback(""); run.mutate({ message, operation }, { onSuccess: () => onDone?.() }); };
  const busy = run.isPending;

  const closeEditor = () => { setEditingId(""); setEventPattern(""); setTargetUrl(""); setSecretHint(""); setEnabled(true); };
  const openEditor = (webhook: JsonRecord) => {
    const id = String(webhook.id ?? "");
    if (!id) { setFeedback(""); setError("This webhook has no id, so the backend cannot update it."); return; }
    setError(""); setFeedback("");
    setEditingId(id);
    setEventPattern(String(webhook.event ?? "*"));
    setTargetUrl(String(webhook.target_url ?? ""));
    setEnabled(webhook.enabled !== false);
    setSecretHint(String(webhook.secret_hint ?? ""));
  };

  const submitUpdate = (formEvent: FormEvent) => {
    formEvent.preventDefault();
    if (!editingId) return;
    const update: DeveloperWebhookUpdate = { event: eventPattern.trim() || "*", enabled, secret_hint: secretHint.trim() };
    const url = targetUrl.trim();
    if (url) update.target_url = url;
    start("Webhook updated by the developer service.", () => updateDeveloperWebhook(editingId, update), closeEditor);
  };

  const confirmDelete = () => {
    const id = String(pendingDelete?.id ?? "");
    setPendingDelete(null);
    if (!id) { setFeedback(""); setError("This webhook has no id, so the backend cannot delete it."); return; }
    if (id === editingId) closeEditor();
    start("Webhook deleted. No further deliveries will be attempted for it.", () => deleteDeveloperWebhook(id));
  };

  return <section className="p-card">
    <div className="p-card-heading">
      <h3>Webhook lifecycle</h3>
      <span className="p-fixture"><LockKeyhole className="icon xs" aria-hidden="true" />developer scope</span>
    </div>
    <p className="muted small">Update or remove a registered webhook. Secret values are held by the backend and are never shown here; only the non-secret hint label can be edited.</p>
    {error && <p className="caption" role="alert">{error}</p>}
    {feedback && <p className="caption" role="status">{feedback}</p>}

    {!webhooks.length ? <Answered><p className="caption">No registered webhooks to update or delete.</p></Answered>
      : <ul className="p-list">{webhooks.map((webhook, index) => {
          const id = String(webhook.id ?? "");
          const label = String(webhook.event ?? "*");
          return <li className="p-list-row" key={id || index}>
            <span className="square-icon sm"><Network className="icon sm" aria-hidden="true" /></span>
            <div className="flex1">
              <strong>{label}</strong>
              <small className="muted">{String(webhook.target_url ?? "Target unavailable")} · {webhook.enabled === false ? "disabled" : "enabled"}{id ? ` · id ${id}` : ""}</small>
            </div>
            <span className="p-fixture">{String(webhook.secret_hint ?? "").trim() ? "secret configured" : "no secret"}</span>
            <button className="btn sm" type="button" disabled={busy} onClick={() => openEditor(webhook)} aria-label={`Edit webhook ${label}`}><Settings2 className="icon sm" aria-hidden="true" />Edit</button>
            <button className="btn sm" type="button" disabled={busy} onClick={() => { setError(""); setFeedback(""); setPendingDelete(webhook); }} aria-label={`Delete webhook ${label}`}><Trash2 className="icon sm" aria-hidden="true" />Delete</button>
          </li>;
        })}</ul>}

    {editingId && <form className="p-record-section section-space" onSubmit={submitUpdate}>
      <h4>Update webhook {editingId}</h4>
      <label className="demo-form-field">Event pattern<input className="input" value={eventPattern} onChange={event => setEventPattern(event.target.value)} placeholder="openagent.task.completed" /></label>
      <label className="demo-form-field">Target URL<input className="input" type="url" value={targetUrl} onChange={event => setTargetUrl(event.target.value)} placeholder="https://example.org/webhook" /></label>
      <label className="demo-form-field">Secret hint (label only, never the secret)<input className="input" value={secretHint} onChange={event => setSecretHint(event.target.value)} placeholder="Stored in the deployment vault" /></label>
      <label className="row" style={{ gap: 8 }}><input type="checkbox" checked={enabled} onChange={event => setEnabled(event.target.checked)} />Deliveries enabled</label>
      <div className="row" style={{ gap: 8 }}>
        <button className="btn primary" type="submit" disabled={busy}><Check className="icon sm" aria-hidden="true" />Save webhook</button>
        <button className="btn" type="button" onClick={closeEditor}>Cancel</button>
      </div>
    </form>}

    <form className="p-record-section section-space" onSubmit={formEvent => {
      formEvent.preventDefault();
      const name = dispatchEvent.trim();
      if (!name) return;
      start("Dispatch recorded by the backend. No outbound network delivery was requested.", () => dispatchDeveloperWebhook({ event: name }), () => setDispatchEvent(""));
    }}>
      <h4>Record a test dispatch</h4>
      <p className="muted small">The dispatch is recorded against matching webhooks with outbound network delivery switched off, so no request leaves this machine.</p>
      <label className="demo-form-field">Event name<input className="input" value={dispatchEvent} onChange={event => setDispatchEvent(event.target.value)} placeholder="openagent.task.completed" /></label>
      <button className="btn" type="submit" disabled={busy || !dispatchEvent.trim()}><Play className="icon sm" aria-hidden="true" />Record dispatch</button>
    </form>

    <div className="p-note section-space"><LockKeyhole className="icon sm" aria-hidden="true" /><span>MCP environment values and arbitrary command execution are intentionally not editable from this workspace.</span></div>

    <Dialog.Root open={Boolean(pendingDelete)} onOpenChange={open => { if (!open) setPendingDelete(null); }}>
      <Dialog.Portal><Dialog.Overlay /><Dialog.Content className="advanced-integration-dialog">
        <div className="advanced-integration-heading">
          <Dialog.Title className="second-app-dialog-title">Delete this webhook?</Dialog.Title>
          <Dialog.Close asChild><button className="icon-button" type="button" aria-label="Close confirmation"><X size={16} aria-hidden="true" /></button></Dialog.Close>
        </div>
        <Dialog.Description className="second-app-dialog-description">Deleting removes the registration from the developer service. Past delivery records are kept, but no further events will be sent to this target. This cannot be undone from here.</Dialog.Description>
        <p className="caption">{String(pendingDelete?.event ?? "*")} · {String(pendingDelete?.target_url ?? "target unavailable")}</p>
        <div className="advanced-integration-actions">
          <button type="button" className="btn" onClick={() => setPendingDelete(null)}>Cancel</button>
          <button type="button" className="btn primary" disabled={busy} onClick={confirmDelete}><Trash2 className="icon sm" aria-hidden="true" />Delete webhook</button>
        </div>
      </Dialog.Content></Dialog.Portal>
    </Dialog.Root>
  </section>;
}
