import { activeProject } from '../../../../api/projectContext';
import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Activity, Plus, Mail, Search as SearchIcon, X } from "lucide-react";
import { enc, apiConnectionMessage, type JsonRecord } from "../../../../api/client";
import * as Dialog from "../../../../components/ui/dialog";
import { apiGet, rowsOf, apiPost, apiDelete, EmptyState } from '../../shared';

export function CommunicationsInbox({ data, query, onTabChange }: { data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown }; onTabChange: (tab: string) => void }) {
  const queryClient = useQueryClient();
  const [search, setSearch] = useState("");
  const [allowSync, setAllowSync] = useState(false);
  const activityQuery = useQuery({
    queryKey: ["communications", "sync-runs", activeProject()],
    queryFn: ({ signal }) => apiGet<{ runs?: JsonRecord[] }>(`/api/communication/sync-runs?project=${encodeURIComponent(activeProject())}&limit=20`, signal),
    enabled: true,
    staleTime: 15_000,
    refetchInterval: 30_000,
    retry: false,
  });
  const response = data?.messages;
  const messages = rowsOf(response?.messages);
  const emailEnabled = rowsOf(data?.connectors?.connectors).some((item) => item.id === "email" && item.enabled === true);
  const sync = useMutation({
    mutationFn: () => apiPost("/api/communication/sync", { platform: "email", project: activeProject(), allow_external: true }),
    onSuccess: async () => {
      setAllowSync(false);
      setInboxFeedback("Mailbox sync finished. The inbox is refreshing.");
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: advancedQueryKeys.tab("communications", "Inbox") }),
        queryClient.invalidateQueries({ queryKey: ["communications", "sync-runs", activeProject()] }),
      ]);
    },
    onError: (error) => setInboxFeedback(apiConnectionMessage(error)),
  });
  const filteredMessages = messages.filter((message) => `${message.subject ?? ""} ${message.sender ?? ""} ${message.summary ?? ""} ${message.body ?? ""}`.toLowerCase().includes(search.trim().toLowerCase()));
  const liveInboxMessages = filteredMessages.filter(message => !["archive", "trash", "spam"].includes(String(message.folder ?? "inbox").toLowerCase()) && message.archived !== true && Number(message.archived ?? 0) !== 1);
  
  const [selectedId, setSelectedId] = useState("");
  const [editingMessageId, setEditingMessageId] = useState("");
  const [trashUndo, setTrashUndo] = useState<{ id: string; subject: string; folder: string } | null>(null);
  const [editMessageOpen, setEditMessageOpen] = useState(false);
  const [editMessageSubject, setEditMessageSubject] = useState("");
  const [editMessageSender, setEditMessageSender] = useState("");
  const [editMessageBody, setEditMessageBody] = useState("");
  const credentialEpoch = useRef(0);
  useEffect(() => {
    const clearAccountMessage = () => {
      credentialEpoch.current += 1;
      setSelectedId("");
      setEditingMessageId("");
      setEditMessageOpen(false);
      setEditMessageSubject("");
      setEditMessageSender("");
      setEditMessageBody("");
      setTrashUndo(null);
      setInboxFeedback("");
      setAllowSync(false);
    };
    window.addEventListener("openagent-api-credentials-changed", clearAccountMessage);
    return () => window.removeEventListener("openagent-api-credentials-changed", clearAccountMessage);
  }, []);
  const selected = liveInboxMessages.find((item) => String(item.id ?? "") === selectedId) ?? liveInboxMessages[0];
  const syncRuns = rowsOf(activityQuery.data?.runs);
  const stateMutation = useMutation({
    onMutate: () => ({ epoch: credentialEpoch.current }),
    mutationFn: (body: JsonRecord) => {
      const { _moveToTrash, _restoreFromTrash, _subject, _previousFolder, ...payload } = body;
      void _moveToTrash;
      void _restoreFromTrash;
      void _subject;
      void _previousFolder;
      return apiPost("/api/communication/messages/state", payload);
    },
    onSuccess: async (_result, body, context) => {
      if (context?.epoch !== credentialEpoch.current) return;
      if (body._moveToTrash === true) {
        setTrashUndo({ id: String(body.message_id ?? ""), subject: String(body._subject ?? "Message"), folder: String(body._previousFolder ?? "inbox") });
        setInboxFeedback("Message moved to trash.");
      } else if (body._restoreFromTrash === true) {
        setTrashUndo(null);
        setInboxFeedback("Message restored to the inbox.");
      } else {
        setInboxFeedback(body.archived === true ? "Message archived by the backend." : "Message state updated by the backend.");
      }
      await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.tab("communications", "Inbox") });
    },
    onError: () => {
      setInboxFeedback("Mailbox state could not be updated.");
    },
  });
  const [inboxFeedback, setInboxFeedback] = useState("");
  const replyMutation = useMutation({
    mutationFn: () => apiPost<{ draft?: JsonRecord }>("/api/communication/drafts/reply", {
      // The backend writes `instructions` into the reply body verbatim, so none are sent.
      message_id: String(selected?.id ?? ""), project: activeProject(),
    }),
    onSuccess: async result => {
      setInboxFeedback(`Reply draft ${String(result.draft?.id ?? "created")} saved by the backend. It was not sent.`);
      await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("communications") });
    },
  });
  const copyDraftMutation = useMutation({
    mutationFn: () => apiPost<{ draft?: JsonRecord }>("/api/communication/drafts", {
      platform: String(selected?.platform ?? "email"),
      recipients: Array.isArray(selected?.recipients) ? selected.recipients.map(String) : [],
      subject: String(selected?.subject ?? ""),
      body: String(selected?.body ?? selected?.summary ?? ""),
      message_id: String(selected?.id ?? ""),
      project: activeProject(),
    }),
    onSuccess: async result => {
      setInboxFeedback(`Draft copy ${String(result.draft?.id ?? "created")} saved by the backend. It was not sent.`);
      await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("communications") });
    },
  });
  const editMessageMutation = useMutation({
    mutationFn: (body: JsonRecord) => apiPost<{ message?: JsonRecord }>("/api/communication/messages/update", body),
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.tab("communications", "Inbox") });
      setEditMessageOpen(false);
      setInboxFeedback("Message changes saved by the backend.");
    },
  });
  const permanentDeleteMutation = useMutation({
    mutationFn: (messageId: string) => apiDelete(`/api/communication/messages/${enc(messageId)}?project=${encodeURIComponent(activeProject())}`),
    onSuccess: async () => {
      setInboxFeedback("Message permanently deleted.");
      await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.tab("communications", "Inbox") });
    },
    onError: () => setInboxFeedback("Permanent delete failed. The message may not exist or you may lack permission."),
  });
  const providerTrashMutation = useMutation({
    mutationFn: (messageId: string) => apiPost("/api/communication/messages/provider-trash", { message_id: messageId, project: activeProject(), allow_external: true }),
    onSuccess: async () => {
      setInboxFeedback("Message moved to Trash in the connected mailbox.");
      await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.tab("communications", "Inbox") });
    },
    onError: (error) => setInboxFeedback(apiConnectionMessage(error)),
  });
  useEffect(() => {
    if (!liveInboxMessages.some((item) => String(item.id ?? "") === selectedId)) setSelectedId(String(liveInboxMessages[0]?.id ?? ""));
  }, [liveInboxMessages, selectedId]);

  

  return <>
    <section className="p-card">
      <div className="p-card-heading"><h3>Inbox · mailbox</h3><span className="p-fixture">{messages.length} {messages.length === 1 ? "message" : "messages"}</span></div>
      <div className="communications-inbox-actions">
        <button className="btn primary sm" type="button" onClick={() => onTabChange("Drafts")}><Plus className="icon sm" aria-hidden="true" />Compose message</button>
        <span className="flex1" />
        <button className="btn sm" type="button" disabled={query.isLoading} onClick={() => queryClient.invalidateQueries({ queryKey: advancedQueryKeys.tab("communications", "Inbox") })} title="Refresh messages from the backend"><Activity className="icon sm" aria-hidden="true" />Refresh</button>
        <label className="caption communications-sync-consent"><input type="checkbox" checked={allowSync} onChange={(event) => setAllowSync(event.target.checked)} />Allow one external inbox sync</label>
        <button className="btn sm" type="button" disabled={!emailEnabled || !allowSync || sync.isPending} onClick={() => { setInboxFeedback(""); sync.mutate(); }}>{sync.isPending ? "Syncing…" : "Sync mail"}</button>
      </div>
      {inboxFeedback && <p className="caption communications-inbox-feedback" role="status">{inboxFeedback}{stateMutation.isError && <span className="communications-inbox-state-error" role="alert">{apiConnectionMessage(stateMutation.error)}</span>}{trashUndo && <button className="btn sm" type="button" disabled={stateMutation.isPending} onClick={() => { stateMutation.reset(); stateMutation.mutate({ message_id: trashUndo.id, folder: trashUndo.folder, project: activeProject(), _restoreFromTrash: true }); }}>Undo</button>}</p>}
      <label className="communications-inbox-search"><SearchIcon className="icon sm" aria-hidden="true" /><input aria-label="Search inbox messages" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search messages…" /><span className="caption">{filteredMessages.length} shown</span></label>
      <div className="p-mail-shell p-mail-live">
        <div className="p-mail-list" aria-label="Inbox messages">
          {query.isLoading && !messages.length ? <p className="communications-inbox-state" role="status">Loading messages from the backend…</p> : query.error && !messages.length ? <p className="communications-inbox-state error" role="alert">Messages are unavailable: {apiConnectionMessage(query.error)}</p> : liveInboxMessages.length ? liveInboxMessages.map((message, index) => {
            const id = String(message.id ?? index);
            const active = String(selected?.id ?? "") === id;
            return <button className={`p-item p-mail-item${active ? " active" : ""}`} type="button" key={id} aria-pressed={active} onClick={() => { setSelectedId(id); stateMutation.reset(); replyMutation.reset(); copyDraftMutation.reset(); editMessageMutation.reset(); }}>
              <span className={`p-mail-unread${message.read ? " read" : ""}`} aria-label={message.read ? "Read" : "Unread"} />
              <span className="p-item-copy"><strong>{String(message.subject ?? "(No subject)")}</strong><small>{String(message.sender ?? "Unknown sender")} · {String(message.summary ?? "")}</small></span>
              <span className="p-item-meta">{String(message.created_at ?? "")}</span>
            </button>;
          }) : filteredMessages.length || messages.length ? <p className="communications-inbox-state" role="status">{search ? `No messages match "${search}".` : "The inbox has no active messages."}</p> : <EmptyState icon={Mail} title="Inbox is empty" detail="No messages were returned by the backend for this project." />}
        </div>
        <article className="p-mail-reader" aria-live="polite">
          {selected ? <>
            <div className="p-mail-top"><div className="row between"><div><h2>{String(selected.subject ?? "(No subject)")}</h2><p className="caption">From {String(selected.sender ?? "Unknown sender")} · {String(selected.created_at ?? "")}</p></div><div className="row"><button className="btn sm" type="button" disabled={stateMutation.isPending || Boolean(selected.read)} onClick={() => stateMutation.mutate({ message_id: String(selected.id ?? ""), read: true, project: activeProject() })}>{selected.read ? "Read" : "Mark read"}</button><button className="btn sm" type="button" disabled={replyMutation.isPending || !selected.id} onClick={() => { setInboxFeedback(""); replyMutation.mutate(); }}>{replyMutation.isPending ? "Preparing…" : "Draft reply"}</button><button className="btn sm" type="button" disabled={copyDraftMutation.isPending || !selected.id} onClick={() => { setInboxFeedback(""); copyDraftMutation.mutate(); }}>{copyDraftMutation.isPending ? "Saving copy…" : "Copy to drafts"}</button><button className="btn sm" type="button" disabled={!selected.id || editMessageMutation.isPending} onClick={() => { setEditingMessageId(String(selected.id ?? "")); setEditMessageSubject(String(selected.subject ?? "")); setEditMessageSender(String(selected.sender ?? "")); setEditMessageBody(String(selected.body ?? selected.summary ?? "")); editMessageMutation.reset(); setEditMessageOpen(true); }}>Edit message</button><button className="btn sm" type="button" disabled={stateMutation.isPending || !selected.id} onClick={() => { setInboxFeedback(""); stateMutation.mutate({ message_id: String(selected.id ?? ""), archived: true, project: activeProject() }); }}>Archive</button><button className="btn sm danger" type="button" disabled={stateMutation.isPending || providerTrashMutation.isPending || !selected.id} onClick={() => { if (window.confirm(`Move "${String(selected.subject ?? "this message")}" to trash?`)) { setInboxFeedback(""); if (selected.metadata && typeof selected.metadata === "object" && (selected.metadata as JsonRecord).provider_uid) providerTrashMutation.mutate(String(selected.id)); else stateMutation.mutate({ message_id: String(selected.id ?? ""), folder: "trash", project: activeProject(), _moveToTrash: true, _subject: String(selected.subject ?? "Message"), _previousFolder: String(selected.folder ?? "inbox") }); } }}>Move to trash</button><button className="btn sm danger" type="button" disabled={permanentDeleteMutation.isPending || !selected.id} onClick={() => { if (window.confirm(`Permanently delete the local copy of "${String(selected.subject ?? "this message")}"? This does not delete provider mail.`)) { setInboxFeedback(""); permanentDeleteMutation.mutate(String(selected.id ?? "")); } }} aria-label="Delete local message permanently">Delete local copy</button></div></div></div>
            <div className="p-mail-body">{String(selected.body ?? selected.summary ?? "No message body was provided.")}</div>
            {(stateMutation.isError || replyMutation.isError || copyDraftMutation.isError || editMessageMutation.isError) && <p className="caption" role="alert">{apiConnectionMessage(stateMutation.error ?? replyMutation.error ?? copyDraftMutation.error ?? editMessageMutation.error)}</p>}
          </> : <EmptyState icon={Mail} title="Select a message" detail="Choose a message to read its backend-provided content." />}
        </article>
      </div>
    </section>
    <section className="p-card communications-activity-card" aria-label="Recent communication activity">
      <div className="p-card-heading"><h3>Recent activity</h3><span className="p-fixture">{syncRuns.length} recorded syncs</span></div>
      {activityQuery.isLoading ? <p className="caption" role="status">Loading recorded communication activity…</p> : activityQuery.isError ? <p className="caption" role="alert">Activity history unavailable: {apiConnectionMessage(activityQuery.error)}</p> : syncRuns.length ? <div className="p-record-sections">{syncRuns.slice(0, 4).map((run, index) => <article className="p-record-section" key={String(run.id ?? index)}><strong>{String(run.platform ?? "Mailbox sync")} · {String(run.status ?? "status not reported")}</strong><p className="caption">{String(run.started_at ?? run.created_at ?? run.finished_at ?? "Time not reported")}{typeof run.message === "string" ? ` · ${run.message}` : ""}</p></article>)}</div> : <p className="caption">No communication sync activity has been recorded by the backend.</p>}
    </section>
    <Dialog.Root open={editMessageOpen} onOpenChange={open => { if (!open && !editMessageMutation.isPending) setEditMessageOpen(false); }}>
      <Dialog.Portal>
        <Dialog.Overlay />
        <Dialog.Content className="advanced-integration-dialog" aria-describedby="communication-edit-description">
          <div className="advanced-integration-heading"><Dialog.Title className="second-app-dialog-title">Edit inbox message</Dialog.Title><Dialog.Close asChild><button className="icon-button" type="button" aria-label="Close edit message"><X size={16} aria-hidden="true" /></button></Dialog.Close></div>
          <Dialog.Description id="communication-edit-description" className="second-app-dialog-description">Save changes to this message in the selected local mailbox.</Dialog.Description>
          <form onSubmit={event => { event.preventDefault(); editMessageMutation.mutate({ message_id: editingMessageId, project: activeProject(), subject: editMessageSubject.trim(), sender: editMessageSender.trim(), body: editMessageBody.trim() }); }}>
            <label className="demo-form-field">Subject<input className="input" required maxLength={500} value={editMessageSubject} onChange={event => setEditMessageSubject(event.target.value)} /></label>
            <label className="demo-form-field">Sender<input className="input" required maxLength={320} value={editMessageSender} onChange={event => setEditMessageSender(event.target.value)} /></label>
            <label className="demo-form-field">Message<textarea className="textarea" required rows={6} maxLength={100000} value={editMessageBody} onChange={event => setEditMessageBody(event.target.value)} /></label>
            {editMessageMutation.isError && <p className="caption" role="alert">{apiConnectionMessage(editMessageMutation.error)}</p>}
            <div className="advanced-integration-actions"><Dialog.Close asChild><button className="btn" type="button" disabled={editMessageMutation.isPending}>Cancel</button></Dialog.Close><button className="btn primary" type="submit" disabled={editMessageMutation.isPending || !editMessageSubject.trim() || !editMessageSender.trim() || !editMessageBody.trim()}>{editMessageMutation.isPending ? "Saving…" : "Save changes"}</button></div>
          </form>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  </>;
}
