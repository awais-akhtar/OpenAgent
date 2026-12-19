import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useState } from 'react';
import { activeProject } from '../../../../api/projectContext';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { FileDown, Image, Plus, UserRound } from 'lucide-react';
import { enc, apiConnectionMessage, apiDelete as backendDelete, apiPut as backendPut, type JsonRecord, errorMessage } from '../../../../api/client';
import { AuthImage } from "../../../../components/AuthImage";
import { downloadBlob } from "../../../../api/files";
import { apiPost, apiGet, EmptyState } from '../../shared';
import { PersonalOSGalleryOperations } from './PersonalOSGalleryOperations';
import { PersonalOSRecordList } from './PersonalOSRecordList';

export function PersonalOSWorkspace({ tab, data, query: lq }: { tab: string; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const client = useQueryClient();
  const [noteText, setNoteText] = useState("");
  const [noteError, setNoteError] = useState("");
  const [editingNote, setEditingNote] = useState<JsonRecord | null>(null);
  const [presetName, setPresetName] = useState("");
  const [presetError, setPresetError] = useState("");
  const [editingPreset, setEditingPreset] = useState<JsonRecord | null>(null);
  const [feedback, setFeedback] = useState("");
  const [exportError, setExportError] = useState("");

  const presets = (Array.isArray((data?.presets as { presets?: unknown })?.presets) ? (data?.presets as { presets: JsonRecord[] }).presets : Array.isArray(data?.presets) ? data.presets as JsonRecord[] : []) as JsonRecord[];
  const notes = (Array.isArray((data?.notes as { notes?: unknown })?.notes) ? (data?.notes as { notes: JsonRecord[] }).notes : Array.isArray(data?.notes) ? data.notes as JsonRecord[] : []) as JsonRecord[];
  const galleryPayload = data?.gallery as { gallery?: unknown; assets?: unknown } | undefined;
  const gallery = (Array.isArray(galleryPayload?.assets) ? galleryPayload.assets : Array.isArray(galleryPayload?.gallery) ? galleryPayload.gallery : Array.isArray(data?.gallery) ? data.gallery : []) as JsonRecord[];
  const signatures = (Array.isArray((data?.signatures as { signatures?: unknown })?.signatures) ? (data?.signatures as { signatures: JsonRecord[] }).signatures : Array.isArray(data?.signatures) ? data.signatures as JsonRecord[] : []) as JsonRecord[];
  const drafts = (Array.isArray((data?.drafts as { drafts?: unknown })?.drafts) ? (data?.drafts as { drafts: JsonRecord[] }).drafts : Array.isArray(data?.drafts) ? data.drafts as JsonRecord[] : []) as JsonRecord[];
  const status = data?.status as JsonRecord | undefined;

  const addNoteMutation = useMutation({
    mutationFn: () => apiPost("/api/personal-os/notes", { ...editingNote, title: editingNote?.title ?? "Personal note", body: noteText.trim(), note_id: editingNote?.id ?? "", project: activeProject() }),
    onSuccess: async () => { setNoteText(""); setEditingNote(null); setNoteError(""); setFeedback("Note saved by the backend."); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("personalos") }); },
    onError: (e) => setNoteError(errorMessage(e, "Failed to save note")),
  });

  const deleteNoteMutation = useMutation({
    mutationFn: (id: string) => backendDelete(`/api/personal-os/notes/${enc(id)}?project=${enc(activeProject())}`),
    onSuccess: async (_result, id) => { if (String(editingNote?.id ?? "") === id) { setEditingNote(null); setNoteText(""); } setNoteError(""); setFeedback("Note deleted."); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("personalos") }); },
    onError: cause => setNoteError(apiConnectionMessage(cause)),
  });

  const addPresetMutation = useMutation({
    mutationFn: () => editingPreset
      ? backendPut(`/api/personal-os/presets/${enc(String(editingPreset.id))}`, {
          ...editingPreset, name: presetName.trim(), project: activeProject(),
        })
      : apiPost("/api/personal-os/presets", { name: presetName.trim(), project: activeProject() }),
    onSuccess: async () => { setPresetName(""); setEditingPreset(null); setPresetError(""); setFeedback("Preset saved by the backend."); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("personalos") }); },
    onError: (e) => setPresetError(errorMessage(e, "Failed to create preset")),
  });

  const deletePresetMutation = useMutation({
    mutationFn: (id: string) => backendDelete(`/api/personal-os/presets/${enc(id)}`),
    onSuccess: async (_result, id) => { if (String(editingPreset?.id ?? "") === id) { setEditingPreset(null); setPresetName(""); } setPresetError(""); setFeedback("Preset deleted."); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("personalos") }); },
    onError: (error) => setPresetError(apiConnectionMessage(error)),
  });

  const exportMutation = useMutation({
    mutationFn: () => apiGet<JsonRecord>(`/api/personal-os/export?project=${enc(activeProject())}`),
    onSuccess: (result) => {
      downloadBlob(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }), "personal-os-export.json");
      setExportError(""); setFeedback("Personal OS export downloaded from the backend.");
    },
    onError: (error) => setExportError(apiConnectionMessage(error)),
  });

  if (tab === "Presets") return <section className="p-card">
    <div className="p-card-heading"><h3>Presets</h3></div>
    <div className="row" style={{ gap: 8, marginBottom: 12 }}>
      <input className="input flex1" aria-label="Preset name" placeholder="Preset name" value={presetName} onChange={e => setPresetName(e.target.value)} />
      <button className="btn sm primary" type="button" disabled={!presetName.trim() || addPresetMutation.isPending} onClick={() => addPresetMutation.mutate()}><Plus className="icon sm"/>{editingPreset ? "Save changes" : "Add"}</button>
      {editingPreset && <button className="btn sm" type="button" onClick={() => { setEditingPreset(null); setPresetName(""); setPresetError(""); }}>Cancel edit</button>}
    </div>
    {presetError && <p className="caption" role="alert">{presetError}</p>}
    {feedback && <p className="caption" role="status">{feedback}</p>}
    {lq.isLoading ? <p className="caption">Loading…</p> : presets.length === 0
      ? <EmptyState icon={UserRound} title="No presets" detail="Create a preset to save workspace preferences." />
      : <div className="p-list">{presets.map((p, idx) => <div className="p-list-row" key={String(p.id ?? idx)}>
          <span className="square-icon sm"><UserRound className="icon sm" aria-hidden="true"/></span>
          <div className="flex1"><strong>{String(p.name ?? "Preset")}</strong><small className="muted">{String(p.created_at ?? "")}</small></div>
          <button className="btn sm" type="button" disabled={addPresetMutation.isPending || deletePresetMutation.isPending} onClick={() => { setEditingPreset(p); setPresetName(String(p.name ?? "")); setPresetError(""); }}>Edit</button>
          <button className="btn sm danger" type="button" disabled={addPresetMutation.isPending || deletePresetMutation.isPending} onClick={() => { if (window.confirm(`Delete preset "${String(p.name ?? "Preset")}"?`)) deletePresetMutation.mutate(String(p.id)); }}>Delete</button>
        </div>)}</div>}
  </section>;

  if (tab === "Notes") return <section className="p-card">
    <div className="p-card-heading"><h3>Personal notes</h3></div>
    <textarea className="input" rows={4} placeholder="Write a note…" value={noteText} onChange={e => setNoteText(e.target.value)} style={{ width: "100%", marginBottom: 8 }} />
    {noteError && <p className="caption" role="alert">{noteError}</p>}
    {feedback && <p className="caption" role="status">{feedback}</p>}
    <button className="btn sm primary" type="button" disabled={!noteText.trim() || addNoteMutation.isPending} onClick={() => addNoteMutation.mutate()}>{addNoteMutation.isPending ? "Saving…" : "Save note"}</button>
    {editingNote && <button className="btn sm" type="button" onClick={() => { setEditingNote(null); setNoteText(""); }}>Cancel edit</button>}
    {notes.length > 0 && <div style={{ marginTop: 16 }}>
      <div className="p-list">{notes.map((n, idx) => <div className="p-list-row" key={String(n.id ?? idx)}>
        <div className="flex1"><p className="small" style={{ margin: 0 }}>{String(n.body ?? n.content ?? n.text ?? "Note")}</p><small className="muted">{String(n.created_at ?? "")}</small></div><button className="btn sm" type="button" onClick={() => { setEditingNote(n); setNoteText(String(n.body ?? n.content ?? n.text ?? "")); }}>Edit</button><button className="btn sm danger" type="button" disabled={deleteNoteMutation.isPending} onClick={() => { if (window.confirm("Delete this note?")) deleteNoteMutation.mutate(String(n.id)); }}>Delete</button>
      </div>)}</div>
    </div>}
  </section>;

  if (tab === "Gallery") return <><section className="p-card">
    <div className="p-card-heading"><h3>Personal gallery</h3></div>
    {lq.isLoading ? <p className="caption">Loading…</p> : gallery.length === 0
      ? <EmptyState icon={Image} title="No gallery items" detail="Images saved to Personal OS appear here." />
      : <div className="p-gallery-grid">{gallery.map((img, idx) => {
          const thumb = typeof img.thumbnail_url === "string" ? img.thumbnail_url : null;
          return <div key={String(img.id ?? idx)} className="p-gallery-cell">
            {thumb ? <AuthImage src={thumb} alt={String(img.name ?? img.title ?? "")} className="p-gallery-thumb" placeholder={<span className="p-gallery-thumb p-gallery-placeholder"><Image className="icon" aria-hidden="true"/></span>} /> : <span className="p-gallery-thumb p-gallery-placeholder"><Image className="icon" aria-hidden="true"/></span>}
            <span className="p-gallery-label">{String(img.name ?? img.title ?? "Image")}</span>
          </div>;
        })}</div>}
  </section>
  <PersonalOSGalleryOperations gallery={gallery} />
  </>;

  if (tab === "Signatures") return <PersonalOSRecordList key="signatures" collection="signatures" records={signatures} loading={lq.isLoading}/>;
  if (tab === "Drafts") return <PersonalOSRecordList key="drafts" collection="drafts" records={drafts} loading={lq.isLoading}/>;

  // Status tab (default)
  return <section className="p-card">
    <div className="p-card-heading"><h3>Personal OS status</h3></div>
    {status && <div className="p-kv-grid" style={{ marginBottom: 16 }}>
      <div><small>Service</small><strong>{String(status.status ?? "unknown")}</strong></div>
      <div><small>Presets</small><strong>{String(status.preset_count ?? presets.length)}</strong></div>
      <div><small>Notes</small><strong>{String(status.note_count ?? notes.length)}</strong></div>
    </div>}
    <div className="row" style={{ gap: 8, marginTop: 8 }}>
      <button className="btn sm soft" type="button" disabled={exportMutation.isPending} onClick={() => { setFeedback(""); setExportError(""); exportMutation.mutate(); }}><FileDown className="icon sm"/>{exportMutation.isPending ? "Exporting…" : "Export data"}</button>
    </div>
    {exportError && <p className="caption" role="alert">{exportError}</p>}{feedback && <p className="caption" role="status">{feedback}</p>}
  </section>;
}

