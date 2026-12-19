import { activeProject } from '../../api/projectContext';
import { workspaceGet, rows, workspacePost, errorText, workspaceDelete, enc, backendNotice } from '../shared/workspaceApi';
import { Plus, Search, RefreshCw, FileText, Link2, ArrowUpRight, X } from 'lucide-react';
import { useModalDismiss } from '../../components/ui/useModalDismiss';
import { useQueryClient, useQuery, useMutation } from '@tanstack/react-query';
import { useState, useEffect } from 'react';
import { type JsonRecord } from '../../api/client';
import { Tabs } from './fileHelpers';

export function WorkspaceItemsView({ section, onSectionChange }: { section: 'Links' | 'Notes'; onSectionChange: (section: string) => void }) {
  const queryClient = useQueryClient();
  const project = activeProject();
  const workspaceItemsQueryKey = ['workspace', 'items', project, 'note'] as const;
  const refreshWorkspaceItems = () => queryClient.invalidateQueries({ queryKey: ['workspace', 'items', project, 'note'] });
  const kind = section === 'Links' ? 'link' : 'note';
  const [search, setSearch] = useState('');
  const [showArchived, setShowArchived] = useState(false);
  const [selectedId, setSelectedId] = useState('');
  const [dialogOpen, setDialogOpen] = useState(false);
  useModalDismiss(dialogOpen, () => setDialogOpen(false));
  const [title, setTitle] = useState('');
  const [content, setContent] = useState('');
  const [url, setUrl] = useState('');
  const [message, setMessage] = useState('');
  const [editTitle, setEditTitle] = useState('');
  const [editContent, setEditContent] = useState('');
  const [editUrl, setEditUrl] = useState('');
  const itemsQuery = useQuery({
    queryKey: [...workspaceItemsQueryKey, section, showArchived],
    queryFn: ({ signal }) => workspaceGet( `/api/workspace/items?project=${enc(project)}&kind=note&limit=500&include_archived=${showArchived}`, signal),
    retry: false,
  });
  const allItems = rows(itemsQuery.data, 'items');
  const items = allItems.filter(item => (item.metadata as JsonRecord | undefined)?.workspace_type === 'link' ? kind === 'link' : kind === 'note')
    .filter(item => !search.trim() || `${String(item.title ?? '')} ${String(item.content ?? '')} ${String((item.metadata as JsonRecord | undefined)?.url ?? '')}`.toLowerCase().includes(search.trim().toLowerCase()));
  const selected = items.find(item => String(item.id) === selectedId) ?? items[0];
  useEffect(() => {
    if (!selected) { setEditTitle(''); setEditContent(''); setEditUrl(''); return; }
    setEditTitle(String(selected.title ?? ''));
    setEditContent(String(selected.content ?? ''));
    setEditUrl(String((selected.metadata as JsonRecord | undefined)?.url ?? ''));
  }, [selected?.id, selected?.updated_at]);
  const createMutation = useMutation({
    mutationFn: () => {
      const normalizedUrl = url.trim();
      if (kind === 'link') {
        let parsed: URL;
        try { parsed = new URL(normalizedUrl); } catch { throw new Error('Enter a valid http or https URL.'); }
        if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error('Links must use http or https.');
      }
      return workspacePost( '/api/workspace/items', { kind: 'note', title: title.trim(), content: kind === 'link' ? content.trim() : content, project, metadata: kind === 'link' ? { workspace_type: 'link', url: normalizedUrl } : { workspace_type: 'note' } });
    },
    onSuccess: async () => { setDialogOpen(false); setTitle(''); setContent(''); setUrl(''); setMessage(`${section.slice(0, -1)} saved to workspace.`); await refreshWorkspaceItems(); },
    onError: error => setMessage(errorText(error)),
  });
  const updateMutation = useMutation({
    mutationFn: () => {
      if (!selected) throw new Error('Select a workspace item first.');
      const metadata = { ...((selected.metadata as JsonRecord | undefined) ?? {}), ...(kind === 'link' ? { url: editUrl.trim(), workspace_type: 'link' } : { workspace_type: 'note' }) };
      if (kind === 'link') { let parsed: URL; try { parsed = new URL(editUrl.trim()); } catch { throw new Error('Enter a valid http or https URL.'); } if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error('Links must use http or https.'); }
      return workspacePost( '/api/workspace/items/update', { item_id: selected.id, project, title: editTitle.trim(), content: editContent, metadata });
    },
    onSuccess: async () => { setMessage(`${section.slice(0, -1)} updated.`); await refreshWorkspaceItems(); },
    onError: error => setMessage(errorText(error)),
  });
  const deleteMutation = useMutation({
    mutationFn: () => {
      if (!selected) throw new Error('Select a workspace item first.');
      return workspaceDelete( `/api/workspace/items/${enc(String(selected.id))}?project=${enc(project)}`);
    },
    onSuccess: async () => { setSelectedId(''); setEditTitle(''); setEditContent(''); setEditUrl(''); setMessage(`${section.slice(0, -1)} deleted.`); await refreshWorkspaceItems(); },
    onError: error => setMessage(errorText(error)),
  });
  const isArchived = Boolean((selected as JsonRecord | undefined)?.archived);
  const archiveMutation = useMutation({
    mutationFn: () => {
      if (!selected) throw new Error('Select a workspace item first.');
      const action = isArchived ? 'restore' : 'archive';
      return workspacePost( `/api/workspace/items/${enc(String(selected.id))}/${action}`, { project });
    },
    onSuccess: async () => { setMessage(isArchived ? `${section.slice(0, -1)} restored.` : `${section.slice(0, -1)} archived.`); await refreshWorkspaceItems(); },
    onError: error => setMessage(errorText(error)),
  });
  const changed = !!selected && (editTitle !== String(selected.title ?? '') || editContent !== String(selected.content ?? '') || (kind === 'link' && editUrl !== String((selected.metadata as JsonRecord | undefined)?.url ?? '')));
  let openableUrl = '';
  if (kind === 'link') { try { const parsed = new URL(editUrl); if (parsed.protocol === 'http:' || parsed.protocol === 'https:') openableUrl = editUrl; } catch { /* Keep invalid legacy URLs editable, but never activate them. */ } }
  return <div className="page">
    <div className="files-shell">
      <section className="files-column">
        <div className="row between" style={{ marginBottom: 17 }}><div><h1 style={{ fontSize: 24 }}>Files &amp; knowledge</h1><p className="muted small">Workspace links and notes</p></div><button type="button" className="btn primary" onClick={() => { setMessage(''); setDialogOpen(true); }}><Plus className="icon sm"/> Add {section.slice(0, -1).toLowerCase()}</button></div>
        <Tabs items={['Documents', 'Links', 'Notes', 'Uploaded files']} value={section} onChange={onSectionChange}/>
        <div className="row" style={{ margin: '14px 0' }}><label className="search-field flex1"><Search className="icon sm"/><input placeholder={`Search ${section.toLowerCase()}…`} aria-label={`Search ${section.toLowerCase()}`} value={search} onChange={event => setSearch(event.target.value)}/></label><label className="caption row" title="Include archived items so they can be restored"><input type="checkbox" checked={showArchived} onChange={event => { setShowArchived(event.target.checked); setSelectedId(''); }}/>Show archived</label><button type="button" className="icon-btn" aria-label={`Refresh ${section.toLowerCase()}`} onClick={() => void itemsQuery.refetch()}><RefreshCw className="icon sm"/></button></div>
        {itemsQuery.error && backendNotice(itemsQuery.error)}
        {itemsQuery.isLoading ? <div className="empty"><FileText className="icon lg"/><h3>Loading {section.toLowerCase()}</h3><p>Fetching saved workspace items.</p></div> : itemsQuery.error ? null : items.length ? <div className="list" role="list" aria-label={`Workspace ${section.toLowerCase()}`}>{items.map(item => <button key={String(item.id)} type="button" className="row" aria-current={String(selected?.id) === String(item.id) ? 'true' : undefined} onClick={() => setSelectedId(String(item.id))} style={{ width: '100%', textAlign: 'left', padding: 12, border: '1px solid var(--line)', borderRadius: 10, marginBottom: 8, background: String(selected?.id) === String(item.id) ? 'var(--surface-2)' : 'var(--surface)' }}>{kind === 'link' ? <Link2 className="icon sm"/> : <FileText className="icon sm"/>}<span className="flex1"><strong className="small">{String(item.title ?? 'Untitled')}</strong>{Boolean(item.archived) && <span className="tag orange" style={{ marginLeft: 8 }}>Archived</span>}<span className="caption" style={{ display: 'block' }}>{kind === 'link' ? String((item.metadata as JsonRecord | undefined)?.url ?? '') : 'Workspace note'} · {String(item.updated_at ?? '')}</span></span></button>)}</div> : <div className="empty"><FileText className="icon lg"/><h3>{search ? `No ${section.toLowerCase()} match` : `No ${section.toLowerCase()} yet`}</h3><p>{search ? 'Try another search term.' : `Add a ${kind} to this project workspace.`}</p></div>}
        {message && !selected && !dialogOpen && <p className={updateMutation.error || deleteMutation.error || archiveMutation.error || createMutation.error ? 'note-panel' : 'caption'} role={updateMutation.error || deleteMutation.error || archiveMutation.error || createMutation.error ? 'alert' : 'status'}>{message}</p>}
        <p className="caption section-space">Workspace items are stored separately from imported documents and the knowledge index.</p>
      </section>
      <section className="preview-column">
        <div className="row between"><span className="caption">Workspace item</span>{selected && <span className="caption">Updated {String(selected.updated_at ?? '—')}</span>}</div>
        {selected ? <div className="padded" style={{ overflow: 'auto', height: 'calc(100% - 42px)' }}>
          <label className="field-label">Title<input className="input" aria-label={`${section.slice(0, -1)} title`} value={editTitle} onChange={event => setEditTitle(event.target.value)}/></label>
          {kind === 'link' && <label className="field-label section-space">URL<input className="input" aria-label="Link URL" type="url" value={editUrl} onChange={event => setEditUrl(event.target.value)}/></label>}
          <label className="field-label section-space">{kind === 'link' ? 'Description' : 'Note'}<textarea className="textarea" aria-label={kind === 'link' ? 'Link description' : 'Note content'} rows={16} value={editContent} onChange={event => setEditContent(event.target.value)}/></label>
          {kind === 'link' && openableUrl && <a className="btn sm" href={openableUrl} target="_blank" rel="noreferrer">Open link <ArrowUpRight className="icon xs"/></a>}
          <div className="row end section-space"><button className="btn danger" type="button" disabled={deleteMutation.isPending || updateMutation.isPending || archiveMutation.isPending} onClick={() => { if (window.confirm(`Delete "${String(selected.title ?? kind)}" from workspace? This removes the workspace item and its indexed workspace activity.`)) { setMessage(''); deleteMutation.mutate(); } }}>{deleteMutation.isPending ? 'Deleting…' : `Delete ${kind}`}</button><button className="btn" type="button" disabled={deleteMutation.isPending || updateMutation.isPending || archiveMutation.isPending} onClick={() => { setMessage(''); archiveMutation.mutate(); }}>{archiveMutation.isPending ? (isArchived ? 'Restoring…' : 'Archiving…') : isArchived ? `Restore ${kind}` : `Archive ${kind}`}</button><button className="btn primary" type="button" disabled={!changed || !editTitle.trim() || updateMutation.isPending || deleteMutation.isPending} onClick={() => { setMessage(''); updateMutation.mutate(); }}>{updateMutation.isPending ? 'Saving…' : `Save ${kind}`}</button></div>
          {message && <p className={updateMutation.error || deleteMutation.error || archiveMutation.error ? 'note-panel' : 'caption'} role={updateMutation.error || deleteMutation.error || archiveMutation.error ? 'alert' : 'status'}>{message}</p>}
        </div> : <div className="empty"><FileText className="icon lg"/><h3>Select a {kind}</h3><p>Choose a workspace item or create one.</p></div>}
      </section>
    </div>
    {dialogOpen && <div className="dialog-backdrop" style={{ position: 'fixed', inset: 0, zIndex: 1000, background: 'rgba(16,24,38,.42)', display: 'grid', placeItems: 'center', padding: 16 }} role="presentation" onMouseDown={event => { if (event.target === event.currentTarget) setDialogOpen(false); }}><section className="dialog-content" style={{ width: 'min(100%, 640px)', maxHeight: '90vh', overflow: 'auto', background: 'var(--surface)', border: '1px solid var(--line)', borderRadius: 14, padding: 20, boxShadow: '0 20px 60px rgba(0,0,0,.2)' }} role="dialog" aria-modal="true" aria-labelledby="workspace-item-title"><div className="section-head"><h2 id="workspace-item-title">New workspace {kind}</h2><button className="icon-btn" type="button" aria-label="Close" onClick={() => setDialogOpen(false)}><X className="icon sm"/></button></div><form onSubmit={event => { event.preventDefault(); createMutation.mutate(); }}><label className="field-label">Title<input className="input" aria-label={`${section.slice(0, -1)} title`} required value={title} onChange={event => setTitle(event.target.value)} autoFocus/></label>{kind === 'link' && <label className="field-label section-space">URL<input className="input" aria-label="New link URL" type="url" required value={url} onChange={event => setUrl(event.target.value)} placeholder="https://…"/></label>}<label className="field-label section-space">{kind === 'link' ? 'Description' : 'Note'}<textarea className="textarea" rows={8} value={content} onChange={event => setContent(event.target.value)}/></label>{createMutation.error && backendNotice(createMutation.error)}<div className="row end section-space"><button type="button" className="btn" onClick={() => setDialogOpen(false)}>Cancel</button><button type="submit" className="btn primary" disabled={!title.trim() || (kind === 'link' && !url.trim()) || createMutation.isPending}>{createMutation.isPending ? 'Saving…' : `Create ${kind}`}</button></div></form></section></div>}
  </div>;
}
