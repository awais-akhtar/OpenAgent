import { activeProject } from '../../api/projectContext';
import { loadState } from '../../components/loadState';
import { apiGetBlob, apiPost } from '../../api/client';
import { type ScreenProps, workspaceGet, enc, rows, record, workspacePost, workspacePut, errorText, workspaceDelete, backendNotice } from '../shared/workspaceApi';
import { useState, useRef, useEffect } from 'react';
import { useQueryClient, useQuery, useMutation } from '@tanstack/react-query';
import { File, Plus, Search, Filter, FileText, ArrowLeft, Download, MoreHorizontal, Minus, Layers3, X } from 'lucide-react';
import * as Dialog from '../../components/ui/dialog';
import { fileDisplaySize, fileRelativeDate, fileFormatLabel, assertSupportedUpload, fileToneForFormat, renderDocumentPreview, Tabs, WorkspaceItemsView } from './shared';
import { downloadBlob, readFileAsBase64 } from '../../api/files';

type DocumentExportFormat = 'pdf' | 'docx' | 'pptx' | 'xlsx';
const fileQueryKey = (...parts: unknown[]) => ['documents', ...parts, activeProject()] as const;

const safeFileName = (title: string) => title.replace(/[\\/:*?"<>|]/g, '_');

async function downloadDocumentArtifact(docId: string, title: string, format: DocumentExportFormat): Promise<{ format: DocumentExportFormat; filename: string }> {
  const exported = await workspacePost<Record<string, unknown>>(`/api/document/${enc(docId)}/export-${format}`, { project: activeProject() });
  const artifactId = String(record(exported, 'artifact')?.id ?? '');
  if (!artifactId) throw new Error(`The backend did not return a ${format.toUpperCase()} artifact identifier.`);
  const blob = await apiGetBlob(`/api/document/${enc(docId)}/artifacts/${enc(artifactId)}/content?project=${enc(activeProject())}`);
  const filename = `${safeFileName(title)}.${format}`;
  downloadBlob(blob, filename);
  return { format, filename };
}

async function downloadImportedSourcePdf(docId: string, title: string): Promise<string> {
  const blob = await apiGetBlob(`/api/document/${enc(docId)}/source?project=${enc(activeProject())}`);
  const filename = `${safeFileName(title)}.pdf`;
  downloadBlob(blob, filename);
  return filename;
}

async function downloadWorkspaceDocumentZip(): Promise<{ filename: string; count: number }> {
  const library = await workspaceGet<Record<string, unknown>>(`/api/documents/library?project=${enc(activeProject())}&limit=100&status=active`);
  const docIds = rows(library, 'items').map(item => String(item.doc_id ?? item.id ?? '')).filter(Boolean);
  if (!docIds.length) throw new Error('There are no active documents to export.');
  const exported = await workspacePost<Record<string, unknown>>('/api/documents/export-zip', { doc_ids: docIds, project: activeProject() });
  const artifactId = String(record(exported, 'artifact')?.id ?? '');
  if (!artifactId) throw new Error('The backend did not return a verified ZIP artifact identifier.');
  const blob = await apiGetBlob(`/api/document/${enc(docIds[0])}/artifacts/${enc(artifactId)}/content?project=${enc(activeProject())}`);
  const filename = 'openagent-documents.zip';
  downloadBlob(blob, filename);
  return { filename, count: Number(exported.count ?? docIds.length) };
}

function PdfPagePreview({ docId, title, onStatus }: { docId: string; title: string; onStatus: (message: string) => void }) {
  const queryClient = useQueryClient();
  const annotationKey = fileQueryKey('annotations', docId);
  const [pageNumber, setPageNumber] = useState(1);
  const [renderedPage, setRenderedPage] = useState<{ blob: Blob; page: number; pageCount: number } | null>(null);
  const [recognizedText, setRecognizedText] = useState('');
  const [recognizedSource, setRecognizedSource] = useState('Local vision');
  const [imageUrl, setImageUrl] = useState('');
  const [overlay, setOverlay] = useState({ x: 10, y: 10, width: 35, height: 12 });
  const [overlayText, setOverlayText] = useState('');
  const [placingOverlay, setPlacingOverlay] = useState(false);
  const requestController = useRef<AbortController | null>(null);
  const savedAnnotations = useQuery({
    queryKey: annotationKey,
    queryFn: ({ signal }) => workspaceGet(`/api/document/${enc(docId)}/annotations?project=${enc(activeProject())}`, signal),
    enabled: !!renderedPage,
    retry: false,
  });
  const validOverlay = overlay.x >= 0 && overlay.y >= 0 && overlay.width > 0 && overlay.height > 0
    && overlay.x + overlay.width <= 100 && overlay.y + overlay.height <= 100;
  const positionedOverlays = rows(savedAnnotations.data, 'annotations').flatMap(annotation => {
    if (annotation.kind !== 'ocr-overlay' || Number(annotation.page) !== Number(renderedPage?.page) - 1) return [];
    const metadata = record(annotation, 'metadata');
    return Array.isArray(metadata?.blocks) ? metadata.blocks.filter(block => block?.coordinate_space === 'page-percent') : [];
  });
  const saveOverlay = useMutation({
    mutationFn: (page: number) => workspacePost(`/api/document/${enc(docId)}/ocr-overlay`, {
      project: activeProject(),
      page: page - 1,
      text: overlayText.trim(),
      blocks: [{ ...overlay, text: overlayText.trim(), coordinate_space: 'page-percent' }],
    }),
    onSuccess: async () => {
      setPlacingOverlay(false);
      setOverlayText('');
      await queryClient.invalidateQueries({ queryKey: annotationKey });
      onStatus('Text overlay saved.');
    },
    onError: error => onStatus(errorText(error)),
  });

  useEffect(() => () => requestController.current?.abort(), [docId]);
  useEffect(() => {
    if (!renderedPage) { setImageUrl(''); return; }
    const url = URL.createObjectURL(renderedPage.blob);
    setImageUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [renderedPage]);

  const renderMutation = useMutation({
    mutationFn: async () => {
      requestController.current?.abort();
      const controller = new AbortController();
      requestController.current = controller;
      const response = await apiPost<Record<string, unknown>>(`/api/document/${enc(docId)}/render-page`, { page: pageNumber - 1, scale: 1.5, project: activeProject() }, controller.signal);
      const artifactId = String(record(response, 'artifact')?.id ?? '');
      if (!artifactId) throw new Error('The backend did not return the rendered page artifact.');
      const blob = await apiGetBlob(`/api/document/${enc(docId)}/artifacts/${enc(artifactId)}/content?project=${enc(activeProject())}`, controller.signal);
      return { blob, page: Number(response.page ?? pageNumber - 1) + 1, pageCount: Number(response.page_count ?? 0) };
    },
    onSuccess: result => {
      setRenderedPage(result);
      setPlacingOverlay(false);
      setOverlayText('');
      if (result.pageCount > 0) setPageNumber(result.page);
      onStatus(`Rendered PDF page ${result.page} of ${result.pageCount}.`);
    },
    onError: error => onStatus(errorText(error)),
  });

  const recognizeMutation = useMutation({
    mutationFn: () => apiPost<Record<string, unknown>>(`/api/document/${enc(docId)}/ocr-page`, { page: pageNumber - 1, project: activeProject() }),
    onSuccess: result => {
      const text = String(result.text ?? '').trim();
      setRecognizedText(text);
      const source = result.provider === 'local-pdf-text' ? 'PDF text layer' : 'Local vision';
      setRecognizedSource(source);
      if (text) void queryClient.invalidateQueries({ queryKey: annotationKey });
      onStatus(text
        ? `Page text read from ${source}. Review the saved annotation.`
        : 'The local vision model did not return readable page text.');
    },
    onError: error => onStatus(errorText(error)),
  });

  return <div className="section-space">
    <div className="row files-pdf-page-tools">
      <label className="field-label">PDF page<input className="input" aria-label="PDF page number" type="number" min="1" max={renderedPage?.pageCount || undefined} value={pageNumber} onChange={event => setPageNumber(Math.max(1, Number(event.target.value) || 1))}/></label>
      <button className="btn sm" type="button" disabled={renderMutation.isPending || saveOverlay.isPending} onClick={() => { onStatus(''); renderMutation.mutate(); }}>{renderMutation.isPending ? 'Rendering…' : 'Render PDF page'}</button>
      <button className="btn sm" type="button" disabled={recognizeMutation.isPending} onClick={() => { setRecognizedText(''); onStatus(''); recognizeMutation.mutate(); }}>{recognizeMutation.isPending ? 'Reading text…' : 'Recognize page text'}</button>
      {renderedPage?.pageCount ? <span className="caption" role="status">Page {renderedPage.page} of {renderedPage.pageCount}</span> : null}
    </div>
    {renderedPage && imageUrl && <figure className="card padded files-pdf-page-result">
      <div className="files-pdf-overlay-stage">
        <img src={imageUrl} alt={`Rendered page ${renderedPage.page} of ${title}`}/>
        {positionedOverlays.map((block, index) => <span key={index} role="img" className="files-pdf-overlay-region"
          title={String(block.text ?? '')} aria-label={String(block.text ?? '')}
          style={{ left: `${block.x}%`, top: `${block.y}%`, width: `${block.width}%`, height: `${block.height}%` }}>{String(block.text ?? '')}</span>)}
        {placingOverlay && validOverlay && <span className="files-pdf-overlay-region draft" aria-hidden="true"
          style={{ left: `${overlay.x}%`, top: `${overlay.y}%`, width: `${overlay.width}%`, height: `${overlay.height}%` }}/>}
      </div>
      {savedAnnotations.error && backendNotice(savedAnnotations.error)}
      {placingOverlay ? <form aria-label="Position text overlay" className="section-space" onSubmit={event => {
        event.preventDefault();
        if (validOverlay && overlayText.trim() && !saveOverlay.isPending) saveOverlay.mutate(renderedPage.page);
      }}>
        <label className="field-label">Overlay text<textarea className="textarea" required maxLength={4000} rows={2} value={overlayText} onChange={event => setOverlayText(event.target.value)}/></label>
        <div className="row files-pdf-overlay-fields">
          {([['x', 'Left'], ['y', 'Top'], ['width', 'Width'], ['height', 'Height']] as const).map(([key, label]) =>
            <label className="field-label" key={key}>{label} (%)<input className="input" required type="number" min={key === 'x' || key === 'y' ? 0 : 1} max={100} value={overlay[key]}
              onChange={event => setOverlay({ ...overlay, [key]: Number(event.target.value) })}/></label>)}
        </div>
        {!validOverlay && <p className="caption" role="status">The overlay must fit inside the page.</p>}
        <div className="row section-space">
          <button className="btn sm primary" type="submit" disabled={!validOverlay || !overlayText.trim() || saveOverlay.isPending}>{saveOverlay.isPending ? 'Saving…' : 'Save text overlay'}</button>
          <button className="btn sm" type="button" disabled={saveOverlay.isPending} onClick={() => setPlacingOverlay(false)}>Cancel</button>
        </div>
      </form> : <button className="btn sm section-space" type="button" disabled={renderMutation.isPending} onClick={() => setPlacingOverlay(true)}>Add text overlay</button>}
    </figure>}
    {recognizedText && <section className="card padded section-space" aria-label="Recognized PDF page text"><div className="row between"><strong>Recognized page text</strong><span className="caption">{recognizedSource} · review before reuse</span></div><pre style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', marginBottom: 0 }}>{recognizedText}</pre></section>}
  </div>;
}

// The document preview's tabs. Every one must be selectable: "Annotations" was
// left out of the selected-value check, so its tab showed "Preview" highlighted.
const PREVIEW_TABS = ['Preview', 'Edit', 'Summary', 'Details', 'Annotations', 'History'];

export function FilesScreen({ go }: ScreenProps = {}) {
  const [section, setSection] = useState('Documents');
  const [filterMenuOpen, setFilterMenuOpen] = useState(false);
  const [previewTab, setPreviewTab] = useState('Preview');
  const [previewZoom, setPreviewZoom] = useState(100);
  const [documentActionsOpen, setDocumentActionsOpen] = useState(false);
  const [compareOpen, setCompareOpen] = useState(false);
  const [compareTargetId, setCompareTargetId] = useState('');
  const [redactOpen, setRedactOpen] = useState(false);
  const [redactPatterns, setRedactPatterns] = useState('');
  const [redactReplacement, setRedactReplacement] = useState('[REDACTED]');
  const [annotationPage, setAnnotationPage] = useState(0);
  const [annotationText, setAnnotationText] = useState('');
  const [query, setQuery] = useState('');
  const [mobilePreview, setMobilePreview] = useState(false);
  const [selectedId, setSelectedId] = useState(''); const [createOpen, setCreateOpen] = useState(false);
  const [title, setTitle] = useState(''); const [content, setContent] = useState(''); const queryClient = useQueryClient();
  const mediaAssetsQueryKey = ['media',  'assets', activeProject()] as const;
  const refreshDocumentLibrary = () => queryClient.invalidateQueries({ queryKey: ['documents', 'library'] });
   
  const uploadInput = useRef<HTMLInputElement>(null); const importInput = useRef<HTMLInputElement>(null); const [uploadMessage, setUploadMessage] = useState('');
  const [showArchived, setShowArchived] = useState(false); const [editTitle, setEditTitle] = useState(''); const [editContent, setEditContent] = useState(''); const [editMessage, setEditMessage] = useState('');
  const showingDocuments = section === 'Documents';
  const libraryQuery = useQuery({ queryKey: fileQueryKey('library', query, showArchived), queryFn: ({ signal }) => workspaceGet<Record<string, unknown>>( `/api/documents/library?project=${enc(activeProject())}&limit=100&status=${showArchived ? 'archived' : 'active'}${query.trim() ? `&q=${enc(query.trim())}` : ''}`, signal), enabled: showingDocuments, retry: false });
  const assetsQuery = useQuery({ queryKey: mediaAssetsQueryKey, queryFn: ({ signal }) => workspaceGet( `/api/media/assets?project=${enc(activeProject())}&limit=100`, signal), enabled: section === 'Uploaded files', retry: false });
  const docs = rows(libraryQuery.data, 'items');
  const compareLibraryQuery = useQuery({ queryKey: fileQueryKey('compare-library'), queryFn: ({ signal }) => workspaceGet<Record<string, unknown>>( `/api/documents/library?project=${enc(activeProject())}&limit=100&status=active`, signal), enabled: showingDocuments && compareOpen, retry: false });
  const compareDocs = rows(compareLibraryQuery.data, 'items');
  const selectedDocId = selectedId || String(docs[0]?.doc_id ?? docs[0]?.id ?? '');
  const documentQuery = useQuery({ queryKey: fileQueryKey('document', selectedDocId), queryFn: ({ signal }) => workspaceGet( `/api/document/${enc(selectedDocId)}?project=${enc(activeProject())}`, signal), enabled: showingDocuments && !!selectedDocId, retry: false });
  const document = record(documentQuery.data, 'document');
  const versionsQuery = useQuery({ queryKey: fileQueryKey('versions', selectedDocId), queryFn: ({ signal }) => workspaceGet( `/api/document/${enc(selectedDocId)}/versions?project=${enc(activeProject())}`, signal), enabled: showingDocuments && !!selectedDocId && previewTab === 'History', retry: false });
  const annotationsQuery = useQuery({ queryKey: fileQueryKey('annotations', selectedDocId), queryFn: ({ signal }) => workspaceGet( `/api/document/${enc(selectedDocId)}/annotations?project=${enc(activeProject())}`, signal), enabled: showingDocuments && !!selectedDocId && previewTab === 'Annotations', retry: false });
  useEffect(() => { if (!document) return; setEditTitle(String(document.title ?? '')); setEditContent(String(document.content ?? '')); setEditMessage(''); }, [selectedDocId, document?.version]);
  const createMutation = useMutation({ mutationFn: (input: { title: string; content: string; format?: string }) => workspacePost( '/api/document', { title: input.title, content: input.content, project: activeProject(), format: input.format ?? 'markdown' }), onSuccess: async data => { const created = record(data, 'document'); setCreateOpen(false); setTitle(''); setContent(''); await refreshDocumentLibrary(); if (created) { const id = String(created.doc_id ?? created.id ?? ''); if (id) setSelectedId(id); setMobilePreview(true); } } });
  const saveDocumentMutation = useMutation({ mutationFn: () => workspacePut( `/api/document/${enc(docId)}`, { title: editTitle.trim(), content: editContent, if_version: Number(document?.version ?? 0), project: activeProject() }), onSuccess: async data => { const saved = record(data, 'document'); if (saved) queryClient.setQueryData(fileQueryKey('document', String(saved.doc_id ?? saved.id ?? selectedDocId)), { document: saved }); setEditMessage('Changes saved as a new document version.'); await refreshDocumentLibrary(); await queryClient.invalidateQueries({ queryKey: fileQueryKey('versions', selectedDocId) }); }, onError: error => setEditMessage(errorText(error)) });
  const archiveMutation = useMutation({ mutationFn: (archived: boolean) => workspacePost( `/api/document/${enc(docId)}/archive?project=${enc(activeProject())}`, { archived }), onSuccess: async (_data, archived) => { await refreshDocumentLibrary(); await queryClient.invalidateQueries({ queryKey: fileQueryKey('document', selectedDocId) }); setEditMessage(archived ? 'Document archived.' : 'Document restored to the active library.'); }, onError: error => setEditMessage(errorText(error)) });
  const restoreMutation = useMutation({ mutationFn: (version: number) => workspacePost( `/api/document/${enc(docId)}/restore/${version}?project=${enc(activeProject())}`, {}), onSuccess: async data => { const restored = record(data, 'document'); if (restored) queryClient.setQueryData(fileQueryKey('document', String(restored.doc_id ?? restored.id ?? selectedDocId)), { document: restored }); setEditMessage('Version restored as the current document version.'); await refreshDocumentLibrary(); await queryClient.invalidateQueries({ queryKey: fileQueryKey('versions', selectedDocId) }); setPreviewTab('Preview'); }, onError: error => setEditMessage(errorText(error)) });
  const deleteDocumentMutation = useMutation({ mutationFn: () => workspaceDelete( `/api/document/${enc(docId)}?project=${enc(activeProject())}`), onSuccess: async () => { setEditMessage('Document deleted.'); setSelectedId(''); setMobilePreview(false); await refreshDocumentLibrary(); await queryClient.removeQueries({ queryKey: fileQueryKey('document', selectedDocId) }); }, onError: error => setEditMessage(errorText(error)) });
  const compareMutation = useMutation({ mutationFn: () => workspacePost<Record<string, unknown>>( '/api/documents/compare', { left_doc_id: docId, right_doc_id: compareTargetId, project: activeProject() }) });
  const redactMutation = useMutation({ mutationFn: () => workspacePost<Record<string, unknown>>( `/api/document/${enc(docId)}/redact`, { patterns: redactPatterns.split(/\r?\n/).map(value => value.trim()).filter(Boolean), replacement: redactReplacement, project: activeProject() }), onSuccess: async data => { const updated = record(data, 'document'); if (updated) { const updatedId = String(updated.doc_id ?? updated.id ?? selectedDocId); queryClient.setQueryData(fileQueryKey('document', updatedId), { document: updated }); if (updatedId === selectedDocId) { setEditTitle(String(updated.title ?? '')); setEditContent(String(updated.content ?? '')); } } setRedactOpen(false); setRedactPatterns(''); await refreshDocumentLibrary(); await queryClient.invalidateQueries({ queryKey: fileQueryKey('document', selectedDocId) }); await queryClient.invalidateQueries({ queryKey: fileQueryKey('versions', selectedDocId) }); setPreviewTab('Preview'); setEditMessage(`${Number(data.replacements ?? 0)} matching ${Number(data.replacements ?? 0) === 1 ? 'text occurrence was' : 'text occurrences were'} redacted in a new document version.`); }, onError: error => setEditMessage(errorText(error)) });
  const annotationMutation = useMutation({ mutationFn: () => workspacePost<Record<string, unknown>>( `/api/document/${enc(docId)}/annotations`, { page: annotationPage, kind: 'note', text: annotationText.trim(), project: activeProject() }), onSuccess: async () => { setAnnotationText(''); await queryClient.invalidateQueries({ queryKey: fileQueryKey('annotations', selectedDocId) }); setEditMessage('Annotation saved.'); }, onError: error => setEditMessage(errorText(error)) });
  const exportDocumentMutation = useMutation({
    mutationFn: (format: DocumentExportFormat) => downloadDocumentArtifact(docId, String(document?.title ?? 'document'), format),
    onSuccess: ({ format, filename }) => setEditMessage(`${format.toUpperCase()} exported: ${filename}`),
    onError: error => setEditMessage(errorText(error)),
  });
  const sourcePdfMutation = useMutation({
    mutationFn: () => downloadImportedSourcePdf(docId, String(document?.title ?? 'document')),
    onSuccess: filename => setEditMessage(`Original PDF downloaded: ${filename}`),
    onError: error => setEditMessage(errorText(error)),
  });
  const exportZipMutation = useMutation({
    mutationFn: downloadWorkspaceDocumentZip,
    onSuccess: ({ filename, count }) => setEditMessage(`Exported ${count} document${count === 1 ? '' : 's'}: ${filename}`),
    onError: error => setEditMessage(errorText(error)),
  });
  const importMutation = useMutation({
    mutationFn: async (file: File) => {
      assertSupportedUpload(file);
      const endpoint = file.name.toLowerCase().endsWith('.pdf') ? '/api/documents/import-pdf' : '/api/documents/import';
      return workspacePost(endpoint, {
        filename: file.name,
        content_base64: await readFileAsBase64(file),
        project: activeProject(),
        title: file.name.replace(/\.[^.]+$/, ''),
      });
    },
    onSuccess: async data => {
      const imported = record(data, 'document');
      const id = String(imported?.doc_id ?? imported?.id ?? data.doc_id ?? '');
      await refreshDocumentLibrary();
      if (!id) {
        setEditMessage('The import response did not include a document identifier; refresh the library to inspect the result.');
        return;
      }
      setSelectedId(id);
      setMobilePreview(true);
      setPreviewTab('Preview');
      const scannedPdf = data.chars_extracted === 0 && Array.isArray(imported?.tags) && imported.tags.includes('pdf');
      setEditMessage(scannedPdf
        ? 'PDF imported. No embedded text was found. Use Recognize page text to transcribe a page.'
        : 'Document imported from the backend.');
    },
    onError: error => setEditMessage(errorText(error)),
  });
  const uploadMutation = useMutation({ mutationFn: async (file: File) => { assertSupportedUpload(file); return workspacePost( '/api/media/ingest', { data_base64: await readFileAsBase64(file), filename: file.name, project: activeProject(), title: file.name, source: 'upload', metadata: { mime_type: file.type || 'application/octet-stream' }, copy_to_store: true }); }, onSuccess: async data => { const asset = record(data, 'asset'); setUploadMessage(asset ? `${String(asset.title ?? 'File')} uploaded and stored.` : 'Upload request completed.'); await queryClient.invalidateQueries({ queryKey: mediaAssetsQueryKey }); }, onError: error => setUploadMessage(errorText(error)) });
  const deleteAssetMutation = useMutation({
    mutationFn: (id: string) => workspaceDelete( `/api/media/assets/${enc(id)}?project=${enc(activeProject())}`),
    onSuccess: async data => {
      setUploadMessage(data.cleanup_pending === true ? `${String(data.title ?? 'File')} was removed from the library; storage cleanup will retry on the next startup.`
        : `${String(data.title ?? 'File')} and its stored copy were deleted. Original source files were not changed.`);
      await queryClient.invalidateQueries({ queryKey: mediaAssetsQueryKey });
      await queryClient.invalidateQueries({ queryKey: ['media', 'analyses'] });
    },
    onError: error => setUploadMessage(errorText(error)),
  });
  const docId = String(document?.doc_id ?? selectedDocId);
  const docContent = typeof document?.content === 'string' ? document.content : '';
  const editFailed = /conflict|failed|error|unsupported|cannot|unable|not found|invalid/i.test(editMessage);
  const tabs = ['Documents', 'Links', 'Notes', 'Uploaded files'];
  const mediaAssets = rows(assetsQuery.data, 'assets');
  const editing = !!document && (editTitle !== String(document.title ?? '') || editContent !== String(document.content ?? ''));
  if (section === 'Links' || section === 'Notes') return <WorkspaceItemsView section={section} onSectionChange={setSection}/>;
  return <div className="page files-page"><div className={`files-shell ${mobilePreview ? 'preview-open' : ''}`}>
    <section className="files-column"><div className="row between" style={{ marginBottom: 17 }}><div><h1 style={{ fontSize: 24 }}>Files &amp; knowledge</h1><p className="muted small">Documents, notes and project materials</p></div><div className="row"><button type="button" className="btn primary" onClick={() => section === 'Uploaded files' ? uploadInput.current?.click() : setCreateOpen(true)} disabled={uploadMutation.isPending || createMutation.isPending} title={section === 'Uploaded files' ? 'Upload a file to the local media store' : 'Add a workspace file'}><Plus className="icon sm"/> {uploadMutation.isPending || createMutation.isPending ? 'Uploading…' : 'Add'}</button></div><input ref={uploadInput} type="file" hidden aria-label="Choose uploaded file" onChange={e => { const file = e.currentTarget.files?.[0]; e.currentTarget.value = ''; if (file) { setUploadMessage(''); uploadMutation.mutate(file); } }}/><input ref={importInput} type="file" accept=".pdf,.docx,.pptx,.xlsx,.txt,.md,.csv,.json,.html,.xml" hidden aria-label="Choose document to import" onChange={e => { const file = e.currentTarget.files?.[0]; e.currentTarget.value = ''; if (file) { setEditMessage(''); importMutation.mutate(file); } }}/></div>
      <Tabs items={tabs} value={section} onChange={setSection}/><div className="row files-search-tools" style={{ marginBottom: 15 }}><label className="search-field files-search-field"><Search className="icon sm"/><input placeholder="Search documents..." aria-label="Search documents" value={query} onChange={e => setQuery(e.target.value)}/></label><div className="files-filter-tools"><button type="button" className="icon-btn" aria-label="Document filters and actions" title="Document filters and actions" aria-expanded={filterMenuOpen} onClick={() => setFilterMenuOpen(value => !value)}><Filter className="icon sm"/></button>{filterMenuOpen && <div className="files-filter-menu"><button type="button" aria-pressed={!showArchived} onClick={() => { setShowArchived(false); setSelectedId(''); }}>Active documents</button><button type="button" aria-pressed={showArchived} onClick={() => { setShowArchived(true); setSelectedId(''); }}>Archived documents</button><button type="button" disabled={importMutation.isPending} onClick={() => importInput.current?.click()}>{importMutation.isPending ? 'Importing…' : 'Import documents'}</button><button type="button" onClick={() => void libraryQuery.refetch()}>Refresh library</button></div>}</div></div>
      {libraryQuery.error && backendNotice(libraryQuery.error)}
      {section === 'Uploaded files' ? <>{assetsQuery.error && backendNotice(assetsQuery.error)}{uploadMessage && <p className={uploadMutation.error || deleteAssetMutation.error ? 'note-panel' : 'caption'} role={uploadMutation.error || deleteAssetMutation.error ? 'alert' : 'status'}>{uploadMessage}</p>}{assetsQuery.isLoading ? <div className="empty"><FileText className="icon lg"/><h3>Loading uploaded files</h3><p>Fetching files stored by the media service.</p></div> : mediaAssets.length ? <div className="list" role="list" aria-label="Uploaded files">{mediaAssets.map((asset, i) => { const id = String(asset.id ?? ''); const name = String(asset.title ?? asset.source_path ?? 'Uploaded file'); return <article className="row card padded" key={id || i}><FileText className="icon sm"/><span className="flex1"><strong className="small">{name}</strong><span className="caption" style={{ display: 'block' }}>{String(asset.mime_type ?? 'unknown type')} · {Number(asset.size_bytes ?? 0).toLocaleString()} bytes · {String(asset.created_at ?? '')}</span></span><span className="caption">{String(asset.media_type ?? '')}</span><button className="btn sm danger" type="button" aria-label={`Delete ${name}`} title="Delete the stored copy from this project" disabled={!id || deleteAssetMutation.isPending} onClick={() => { if (window.confirm(`Delete "${name}" from this project's local media library? Its extracted analysis will also be removed. Chat message text remains, but those messages can no longer use this file. Any original source file outside OpenAgent storage is left untouched. Files still referenced by Voice are protected.`)) deleteAssetMutation.mutate(id); }}>{deleteAssetMutation.isPending ? 'Deleting…' : 'Delete'}</button></article>; })}</div> : loadState(assetsQuery) ?? <div className="empty"><FileText className="icon lg"/><h3>No uploaded files</h3><p>Choose Add to store a file in the local media library.</p></div>}</> : section !== 'Documents' ? <div className="empty"><FileText className="icon lg"/><h3>{section} aren't exposed by the document library</h3><p>The backend currently provides documents and uploaded media. Add and manage supported items in those tabs.</p></div> : libraryQuery.isLoading ? <div className="empty"><FileText className="icon lg"/><h3>Loading documents</h3><p>Fetching the current project library.</p></div> : docs.length ? <div className="files-record-list">{docs.map(doc => {
        const id = String(doc.doc_id ?? doc.id ?? '');
        const format = fileFormatLabel(doc);
        const summary = String(doc.description ?? doc.summary ?? doc.excerpt ?? '');
        const relativeDate = fileRelativeDate(doc.updated_at ?? doc.modified_at);
        const updated = relativeDate.replace(/^Updated\s+/i, '');
        const size = String(doc.size_label ?? doc.display_size ?? fileDisplaySize(doc.size_bytes ?? doc.bytes));
        const tone = fileToneForFormat(format);
        return <button key={id} className={`file-record ${selectedDocId === id ? 'active' : ''}`} type="button" aria-current={selectedDocId === id ? 'true' : undefined} onClick={() => { setSelectedId(id); setMobilePreview(true); }}>
          <span className={`square-icon ${tone} sm`}><FileText className="icon sm"/></span>
      <span className="file-record-copy"><h3>{String(doc.title ?? 'Untitled document')}</h3>{summary && <span className="caption file-record-summary">{summary}</span>}<span className="file-record-meta">{format && <span className="tag">{format}</span>}{updated && <span className="caption">{updated}</span>}</span></span>
          {size && <span className="caption nowrap file-record-size">{size}</span>}
        </button>;
      })}</div> : loadState(libraryQuery) ?? <div className="empty"><FileText className="icon lg"/><h3>{query ? 'No files match' : 'No documents yet'}</h3><p>{query ? 'Try a different search term.' : 'Files holds the documents you write here. Sources added to Knowledge are kept separately and listed in Knowledge.'}</p>{!query && go && <button className="btn sm soft" type="button" onClick={() => go('knowledge')}>Open Knowledge</button>}</div>}
      </section>
      <section className="preview-column">
        <div className="row between">
          <button type="button" className="btn sm" onClick={() => setMobilePreview(false)}><ArrowLeft className="icon sm"/> Files</button>
          <div className="row">
            {document && <button className="icon-btn" type="button" aria-label="Download document text" title="Download document text" onClick={() => { const blob = new Blob([docContent], { type: 'text/plain;charset=utf-8' }); downloadBlob(blob, `${safeFileName(String(document.title ?? 'document'))}.txt`); }}><Download className="icon sm"/></button>}
            {document && <div className="files-document-actions"><button className="icon-btn" type="button" aria-label="File options" title="File options" aria-expanded={documentActionsOpen} onClick={() => setDocumentActionsOpen(value => !value)}><MoreHorizontal className="icon sm"/></button>{documentActionsOpen && <div className="files-document-menu">
              <button type="button" disabled={restoreMutation.isPending || archiveMutation.isPending || deleteDocumentMutation.isPending} onClick={() => { setPreviewTab('Edit'); setDocumentActionsOpen(false); }}>Edit document</button>
              <button type="button" onClick={() => { setPreviewTab('History'); setDocumentActionsOpen(false); }}>Version history</button>
              <button type="button" onClick={() => { setPreviewTab('Annotations'); setDocumentActionsOpen(false); }}>Annotations</button>
              {Array.isArray(document.tags) && document.tags.includes('pdf') && <button type="button" disabled={sourcePdfMutation.isPending} onClick={() => { setEditMessage(''); sourcePdfMutation.mutate(); setDocumentActionsOpen(false); }}>{sourcePdfMutation.isPending ? 'Downloading…' : 'Download original PDF'}</button>}
              {(['pdf', 'docx', 'pptx', 'xlsx'] as const).map(format => <button key={format} type="button" disabled={editing || exportDocumentMutation.isPending} onClick={() => { setEditMessage(''); exportDocumentMutation.mutate(format); setDocumentActionsOpen(false); }}>{exportDocumentMutation.isPending ? 'Exporting…' : `Export ${format.toUpperCase()}`}</button>)}
              <button type="button" disabled={exportZipMutation.isPending} onClick={() => { setEditMessage(''); exportZipMutation.mutate(); setDocumentActionsOpen(false); }}>{exportZipMutation.isPending ? 'Exporting ZIP…' : 'Download workspace ZIP'}</button>
              <button type="button" disabled={editing} onClick={() => { setCompareTargetId(''); compareMutation.reset(); setCompareOpen(true); setDocumentActionsOpen(false); }}>Compare documents</button>
              <button type="button" disabled={editing || document.status === 'archived'} onClick={() => { setRedactPatterns(''); setEditMessage(''); setRedactOpen(true); setDocumentActionsOpen(false); }}>Redact text</button>
              <button type="button" disabled={editing || saveDocumentMutation.isPending || archiveMutation.isPending || deleteDocumentMutation.isPending} onClick={() => { archiveMutation.mutate(document.status !== 'archived'); setDocumentActionsOpen(false); }}>{archiveMutation.isPending ? 'Saving…' : document.status === 'archived' ? 'Restore to library' : 'Archive document'}</button>
              <button type="button" disabled={deleteDocumentMutation.isPending || editing} onClick={() => { if (window.confirm(`Permanently delete "${String(document.title ?? 'this document')}"? This cannot be undone.`)) { setEditMessage(''); deleteDocumentMutation.mutate(); } setDocumentActionsOpen(false); }}>{deleteDocumentMutation.isPending ? 'Deleting…' : 'Delete document'}</button>
              <button type="button" onClick={() => { void documentQuery.refetch(); setDocumentActionsOpen(false); }}>Refresh document</button>
            </div>}</div>}
          </div>
        </div>
        <div className="row section-space align-start"><span className={`square-icon ${document ? fileToneForFormat(fileFormatLabel(document)) : 'blue'}`}><FileText className="icon sm"/></span><div className="flex1"><h2>{document ? String(document.title ?? 'Untitled document') : 'Select a file'}</h2><p className="caption">{document ? [fileFormatLabel(document), String(document.size_label ?? document.display_size ?? fileDisplaySize(document.size_bytes ?? document.bytes)), fileRelativeDate(document.updated_at ?? document.modified_at)].filter(Boolean).join(' · ') : 'Choose a document from the list to inspect it.'}</p></div></div>
        <Tabs items={PREVIEW_TABS} value={PREVIEW_TABS.includes(previewTab) ? previewTab : 'Preview'} onChange={setPreviewTab}/>
        {documentQuery.error && backendNotice(documentQuery.error)}
        {editMessage && <p className={editFailed ? 'note-panel' : 'caption'} role={editFailed ? 'alert' : 'status'}>{editMessage}</p>}
        {previewTab === 'Preview' && document && <div className="row between card files-document-toolbar"><span className="small"><FileText className="icon sm"/> Document preview</span><div className="row"><button className="icon-btn" type="button" aria-label="Zoom out" title="Zoom out" disabled={previewZoom <= 50} onClick={() => setPreviewZoom(value => Math.max(50, value - 10))}><Minus className="icon sm"/></button><span className="caption" aria-live="polite">{previewZoom}%</span><button className="icon-btn" type="button" aria-label="Zoom in" title="Zoom in" disabled={previewZoom >= 150} onClick={() => setPreviewZoom(value => Math.min(150, value + 10))}><Plus className="icon sm"/></button></div></div>}
        <div id="file-preview-body" className={previewTab === 'Preview' && document ? 'document-preview' : !document ? 'empty' : ''}>
          {!document ? <><File className="icon lg"/><h3>{documentQuery.isLoading ? 'Loading document' : 'No document selected'}</h3>{documentQuery.isLoading && <p>Fetching the selected document.</p>}</>
            : previewTab === 'Preview' ? <div className="document-canvas" style={{ zoom: `${previewZoom}%` }}><div className="document-canvas-live-heading"><span className="square-icon blue sm"><Layers3 className="icon sm"/></span><strong>OpenAgent</strong></div><h2 className="document-canvas-live-title">{String(document.title ?? 'Untitled document')}</h2><p className="muted">{[fileFormatLabel(document), String(document.size_label ?? document.display_size ?? fileDisplaySize(document.size_bytes ?? document.bytes)), fileRelativeDate(document.updated_at ?? document.modified_at)].filter(Boolean).join(' · ')}</p><div className="divider section-space"/><div className="document-canvas-live-content">{renderDocumentPreview(docContent)}{Array.isArray(document.tags) && document.tags.includes('pdf') && <PdfPagePreview key={docId} docId={docId} title={String(document.title ?? 'document')} onStatus={setEditMessage}/>}</div></div>
            : previewTab === 'Edit' ? <div className="padded" style={{ overflow: 'auto', height: '100%' }}><label className="field-label">Title<input className="input" aria-label="Document title" value={editTitle} onChange={event => setEditTitle(event.target.value)}/></label><label className="field-label section-space">Content<textarea className="textarea" aria-label="Document content" rows={18} value={editContent} onChange={event => setEditContent(event.target.value)}/></label><div className="row end section-space"><button className="btn" type="button" disabled={!editing || saveDocumentMutation.isPending} onClick={() => { setEditTitle(String(document.title ?? '')); setEditContent(docContent); setEditMessage('Unsaved changes discarded.'); }}>Discard</button><button className="btn primary" type="button" disabled={!editing || !editTitle.trim() || saveDocumentMutation.isPending} onClick={() => { setEditMessage(''); saveDocumentMutation.mutate(); }}>{saveDocumentMutation.isPending ? 'Saving…' : 'Save changes'}</button></div></div>
            : previewTab === 'History' ? <div className="padded" style={{ overflow: 'auto', height: '100%' }}>{versionsQuery.error && backendNotice(versionsQuery.error)}{versionsQuery.isLoading ? <p className="caption">Loading document versions…</p> : rows(versionsQuery.data, 'versions').length ? <div className="list" aria-label="Document version history">{rows(versionsQuery.data, 'versions').map(version => { const number = Number(version.version); return <article key={number} className="row card padded"><span className="flex1"><strong>Version {number}</strong><span className="caption" style={{ display: 'block' }}>{String(version.created_at ?? '')} · {String(version.hash ?? '').slice(0, 12)}</span></span>{number !== Number(document.version) && <button className="btn sm" type="button" disabled={editing || saveDocumentMutation.isPending || restoreMutation.isPending} onClick={() => { if (window.confirm(`Restore version ${number}? This creates a new current version.`)) restoreMutation.mutate(number); }}>Restore</button>}</article>; })}</div> : loadState(versionsQuery) ?? <p className="caption">No saved versions are available.</p>}</div>
            : previewTab === 'Annotations' ? <div className="padded" style={{ overflow: 'auto', height: '100%' }}><h3>Annotations</h3><form onSubmit={event => { event.preventDefault(); annotationMutation.mutate(); }}><div className="row"><label className="field-label">Page<input className="input" aria-label="Annotation page" type="number" min="1" value={annotationPage + 1} onChange={event => setAnnotationPage(Math.max(0, (Number(event.target.value) || 1) - 1))}/></label><label className="field-label flex1">Note<textarea className="textarea" aria-label="Annotation text" rows={3} maxLength={4000} required value={annotationText} onChange={event => setAnnotationText(event.target.value)} placeholder="Add a note for this document"/></label></div><button className="btn primary sm" type="submit" disabled={!annotationText.trim() || annotationMutation.isPending}>{annotationMutation.isPending ? 'Saving…' : 'Add annotation'}</button></form>{annotationMutation.error && backendNotice(annotationMutation.error)}{annotationsQuery.error && backendNotice(annotationsQuery.error)}{annotationsQuery.isLoading ? <p className="caption" role="status">Loading annotations…</p> : rows(annotationsQuery.data, 'annotations').length ? <div className="list section-space" aria-label="Saved annotations">{rows(annotationsQuery.data, 'annotations').map(item => <article className="card padded" key={String(item.id)}><div className="row between"><strong>{String(item.kind ?? 'note')}</strong><span className="caption">Page {Number(item.page ?? 0) + 1}</span></div><p>{String(item.text ?? '')}</p><span className="caption">{String(item.created_at ?? '')}</span></article>)}</div> : loadState(annotationsQuery) ?? <p className="caption" role="status">No annotations for this document yet.</p>}</div>
            : previewTab === 'Summary' ? <div className="padded"><h3>Document content</h3><p>{docContent.slice(0, 2000) || 'This document has no content.'}</p></div>
            : <dl className="padded"><dt>Document ID</dt><dd>{docId}</dd><dt>Project</dt><dd>{String(document.project ?? activeProject())}</dd><dt>Format</dt><dd>{String(document.format ?? 'markdown')}</dd><dt>Version</dt><dd>{String(document.version ?? '1')}</dd><dt>Tags</dt><dd>{Array.isArray(document.tags) ? (document.tags as unknown[]).join(', ') : '—'}</dd><dt>Folder</dt><dd>{String(document.folder ?? '—')}</dd><dt>Created</dt><dd>{String(document.created_at ?? '—')}</dd><dt>Updated</dt><dd>{String(document.updated_at ?? '—')}</dd></dl>}
        </div>
      </section>
    </div>
    <Dialog.Root open={compareOpen} onOpenChange={open => { setCompareOpen(open); if (!open) compareMutation.reset(); }}><Dialog.Portal><Dialog.Overlay className="files-add-overlay"/><Dialog.Content className="files-add-dialog" aria-describedby="files-compare-description"><div className="row between"><Dialog.Title>Compare documents</Dialog.Title><Dialog.Close asChild><button className="icon-btn" type="button" aria-label="Close compare dialog"><X className="icon sm"/></button></Dialog.Close></div><Dialog.Description id="files-compare-description">Compare the current document with another document in this workspace. This does not change either document.</Dialog.Description><form onSubmit={event => { event.preventDefault(); compareMutation.mutate(); }}><label className="field-label">Compare with<select className="input" aria-label="Compare with document" required value={compareTargetId} onChange={event => { setCompareTargetId(event.target.value); compareMutation.reset(); }}><option value="">Choose a document</option>{compareDocs.filter(item => String(item.doc_id ?? item.id ?? '') !== selectedDocId).map(item => { const id = String(item.doc_id ?? item.id ?? ''); return <option key={id} value={id}>{String(item.title ?? 'Untitled document')}</option>; })}</select></label>{compareLibraryQuery.isLoading && <p className="caption" role="status">Loading workspace documents…</p>}{compareLibraryQuery.error && backendNotice(compareLibraryQuery.error)}{compareMutation.error && backendNotice(compareMutation.error)}{compareMutation.data && <section className="files-compare-result" aria-live="polite"><div className="row between"><strong>Similarity</strong><span>{Math.round(Number(compareMutation.data.similarity ?? 0) * 100)}%</span></div><p className="caption">Version {String(record(compareMutation.data, 'left')?.version ?? '—')} compared with version {String(record(compareMutation.data, 'right')?.version ?? '—')}</p><pre className="files-compare-diff">{Array.isArray(compareMutation.data.diff) && compareMutation.data.diff.length ? compareMutation.data.diff.map(String).join('\n') : 'No text differences found.'}</pre></section>}<div className="modal-actions"><button type="button" className="btn" onClick={() => setCompareOpen(false)}>Close</button><button type="submit" className="btn primary" disabled={!compareTargetId || compareMutation.isPending || compareLibraryQuery.isLoading || !!compareLibraryQuery.error || !document}>{compareMutation.isPending ? 'Comparing…' : 'Compare'}</button></div></form></Dialog.Content></Dialog.Portal></Dialog.Root>
    <Dialog.Root open={redactOpen} onOpenChange={setRedactOpen}><Dialog.Portal><Dialog.Overlay className="files-add-overlay"/><Dialog.Content className="files-add-dialog" aria-describedby="files-redact-description"><div className="row between"><Dialog.Title>Redact document text</Dialog.Title><Dialog.Close asChild><button className="icon-btn" type="button" aria-label="Close redaction dialog"><X className="icon sm"/></button></Dialog.Close></div><Dialog.Description id="files-redact-description">Matching text is replaced in a new document version. Review the result and use Version history to restore an earlier version if needed.</Dialog.Description><form onSubmit={event => { event.preventDefault(); redactMutation.mutate(); }}><label className="field-label">Text to redact<textarea className="textarea" aria-label="Text to redact" rows={4} required value={redactPatterns} onChange={event => setRedactPatterns(event.target.value)} placeholder="Enter one exact phrase per line"/></label><label className="field-label section-space">Replacement text<input className="input" aria-label="Replacement text" value={redactReplacement} maxLength={500} onChange={event => setRedactReplacement(event.target.value)}/></label><p className="caption">Each non-empty line is treated as a literal phrase. Matching is case-insensitive. This changes the document's text layer; it does not erase text from an imported PDF or source file.</p>{redactMutation.error && backendNotice(redactMutation.error)}<div className="modal-actions"><button type="button" className="btn" onClick={() => setRedactOpen(false)}>Cancel</button><button type="submit" className="btn primary" disabled={!redactPatterns.trim() || editing || redactMutation.isPending}>{redactMutation.isPending ? 'Redacting…' : 'Create redacted version'}</button></div></form></Dialog.Content></Dialog.Portal></Dialog.Root>
    <Dialog.Root open={createOpen} onOpenChange={setCreateOpen}>{createOpen && <Dialog.Portal><Dialog.Overlay className="files-add-overlay"/><Dialog.Content className="files-add-dialog" aria-describedby="files-add-description"><div className="row between"><Dialog.Title>{'New document'}</Dialog.Title><Dialog.Close asChild><button className="icon-btn" type="button" aria-label="Close"><X className="icon sm"/></button></Dialog.Close></div><Dialog.Description id="files-add-description">{'Create a document in the connected workspace.'}</Dialog.Description><form onSubmit={event => { event.preventDefault(); createMutation.mutate({ title: title.trim(), content, format: 'markdown' }); }}>
    {<><label className="field-label">Title<input className="input" required value={title} onChange={event => setTitle(event.target.value)} autoFocus/></label><label className="field-label section-space">Content<textarea className="textarea" rows={10} value={content} onChange={event => setContent(event.target.value)}/></label></>}
    {createMutation.error && backendNotice(createMutation.error)}<div className="modal-actions"><button type="button" className="btn" onClick={() => setCreateOpen(false)}>Cancel</button><button type="submit" className="btn primary" disabled={!title.trim() || createMutation.isPending}>{createMutation.isPending ? 'Saving…' : 'Create document'}</button></div>
  </form></Dialog.Content></Dialog.Portal>}</Dialog.Root></div>;
}





