import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { FileText, Plus, X } from "lucide-react";
import { enc, apiConnectionMessage, apiDelete as backendDelete, apiGet as backendGet, apiPost as backendPost, type JsonRecord } from "../../../../api/client";
import { recordsAt } from "../../../../api/records";
import { activeProject } from "../../../../api/projectContext";
import * as Dialog from "../../../../components/ui/dialog";
import { EmptyState } from '../../shared';

export function PersonalOSRecordList({ collection, records, loading }: { collection: "signatures" | "drafts"; records: JsonRecord[]; loading: boolean }) {
  const client = useQueryClient();
  const [filter, setFilter] = useState("");
  const [editor, setEditor] = useState(false);
  const [selected, setSelected] = useState<JsonRecord | null>(null);
  const [title, setTitle] = useState("");
  const [content, setContent] = useState("");
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");
  const [versions, setVersions] = useState<JsonRecord[] | null>(null);
  const singular = collection === "signatures" ? "signature" : "draft";
  const mutation = useMutation({
    mutationFn: async ({ remove, record }: { remove?: boolean; record?: JsonRecord }) => {
      const project = activeProject();
      if (remove && record) return backendDelete(`/api/personal-os/${collection}/${enc(String(record.id))}?project=${enc(project)}`);
      const body = collection === "signatures"
        ? { label: title.trim(), content, signature_id: selected?.id ?? "", is_default: selected?.is_default ?? false, project }
        : { title: title.trim(), content, draft_id: selected?.id ?? "", status: selected?.status ?? "draft", project };
      return backendPost(`/api/personal-os/${collection}`, body);
    },
    onSuccess: async () => { setEditor(false); setSelected(null); setError(""); setVersions(null); setFeedback("Changes saved."); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("personalos") }); },
    onError: cause => setError(apiConnectionMessage(cause)),
  });
  const open = (record: JsonRecord | null) => { setSelected(record); setTitle(String(record?.label ?? record?.title ?? "")); setContent(String(record?.content ?? "")); setError(""); setVersions(null); setEditor(true); };
  const shown = records.filter(record => `${String(record.label ?? record.title ?? "")} ${String(record.content ?? "")}`.toLowerCase().includes(filter.toLowerCase()));
  return <section className="p-card"><div className="p-card-heading"><h3>{collection === "signatures" ? "Signatures" : "Drafts"}</h3><button className="btn sm primary" type="button" onClick={() => open(null)}><Plus className="icon sm"/>Create {singular}</button></div>
    <label className="demo-form-field">Search {collection}<input className="input" value={filter} onChange={event => setFilter(event.target.value)}/></label>
    {feedback && <p role="status" className="caption">{feedback}</p>}{error && !editor && <p role="alert" className="caption">{error}</p>}
    {loading ? <p className="caption">Loading…</p> : !shown.length ? <EmptyState icon={FileText} title={`No ${collection}`} detail={filter ? "No matching records." : `Create a ${singular} to get started.`}/> : <div className="p-list">{shown.map(record => <article className="p-list-row" key={String(record.id)}><div className="flex1"><strong>{String(record.label ?? record.title)}</strong><p className="small muted">{String(record.content ?? "").slice(0, 100)}</p></div><button className="btn sm" type="button" onClick={() => open(record)}>Edit</button>
      {collection === "drafts" && <button className="btn sm" type="button" onClick={async () => { try { const result = await backendGet<JsonRecord>(`/api/personal-os/drafts/${enc(String(record.id))}/versions?project=${enc(activeProject())}`); setVersions(recordsAt<JsonRecord>(result, "versions")); setError(""); } catch (cause) { setError(apiConnectionMessage(cause)); } }}>Versions</button>}
      <button className="btn sm danger" type="button" disabled={mutation.isPending} onClick={() => { if (window.confirm(`Delete this ${singular}?`)) mutation.mutate({ remove: true, record }); }}>Delete</button></article>)}</div>}
    {versions && <section className="p-record-section"><h4>Draft versions</h4>{versions.map(version => <article key={String(version.id)}><strong>Version {String(version.version)}</strong><p>{String(version.content)}</p></article>)}<button className="btn sm" type="button" onClick={() => setVersions(null)}>Close versions</button></section>}
    <Dialog.Root open={editor} onOpenChange={setEditor}><Dialog.Portal><Dialog.Overlay/><Dialog.Content><Dialog.Title>{selected ? "Edit" : "Create"} {singular}</Dialog.Title><Dialog.Description>{collection === "drafts" ? "Save locally. This does not send a message." : "Save a reusable personal signature."}</Dialog.Description><Dialog.Close className="icon-button dialog-close" aria-label="Close"><X className="icon sm"/></Dialog.Close>
      <form onSubmit={event => { event.preventDefault(); mutation.mutate({}); }}><label className="demo-form-field">{collection === "signatures" ? "Label" : "Title"}<input className="input" value={title} onChange={event => setTitle(event.target.value)} required/></label><label className="demo-form-field">Content<textarea className="input" rows={5} value={content} onChange={event => setContent(event.target.value)} required/></label>{error && <p role="alert" className="caption">{error}</p>}<div className="modal-actions"><Dialog.Close className="btn" type="button">Cancel</Dialog.Close><button className="btn primary" disabled={mutation.isPending}>{mutation.isPending ? "Saving…" : "Save"}</button></div></form>
    </Dialog.Content></Dialog.Portal></Dialog.Root>
  </section>;
}
