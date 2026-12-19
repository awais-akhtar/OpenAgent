import { loadState } from '../../components/loadState';
import { type ScreenProps, workspaceGet, rows, enc, record, type ApiRow, workspacePost, readEventStream, eventStreamFailure, backendNotice } from '../shared/workspaceApi';
import { renderMarkdown } from '../../components/markdown';
import { useQueryClient, useQuery, useMutation } from '@tanstack/react-query';
import { useState, useRef, useEffect } from 'react';
import { type JsonRecord, apiConnectionMessage } from '../../api/client';
import { chatQueryKeys } from '../../api/queryKeys/chat';
import { BookOpen, FileText, Download, RefreshCw, RotateCcw, GitBranch, Archive, Trash2, MessageSquareText, Search, Info, Network } from 'lucide-react';
import { researchQueryKeys, Tabs, ResearchSideMenu } from './shared';
import { downloadBlob } from '../../api/files';
import { viewHref } from '../operations/modelsModel';
import { activeProject } from '../../api/projectContext';

export function ResearchScreen(_: ScreenProps) {
  const project = activeProject();
  const queryClient = useQueryClient(); const [tab, setTab] = useState('Summary'); const [sideTab, setSideTab] = useState('Sources');
  const [includeArchived, setIncludeArchived] = useState(false);
  const refreshResearchSession = (sessionId?: string, includeCheckpoints = false) => {
    // The whole sessions family, so a refresh started by the long-lived event stream
    // still reaches the list now on screen after "Include archived" was toggled.
    const refreshKeys: (readonly unknown[])[] = [['research', 'sessions']];
    if (sessionId) refreshKeys.push(researchQueryKeys.report( sessionId));
    if (includeCheckpoints && sessionId) refreshKeys.push(researchQueryKeys.checkpoints( sessionId));
    return Promise.all(refreshKeys.map(queryKey => queryClient.invalidateQueries({ queryKey })));
  };
  const [notes, setNotes] = useState<Record<string, string>>({}); const [queryText, setQueryText] = useState(''); const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null); const [allowExternalResearch, setAllowExternalResearch] = useState(false);
  const [actionMessage, setActionMessage] = useState(''); const [savedConversationId, setSavedConversationId] = useState(''); const [streamEpoch, setStreamEpoch] = useState(0);
  const [sourceFilter, setSourceFilter] = useState(''); const [selectedSourceKey, setSelectedSourceKey] = useState(''); const [sourceNotes, setSourceNotes] = useState<Record<string, string>>({});
  
  const [events, setEvents] = useState<JsonRecord[]>([]); const [streamError, setStreamError] = useState('');
  const researchCursor = useRef(0); const researchStreamTerminal = useRef(false);
  const sessionsQuery = useQuery({ queryKey: researchQueryKeys.sessions( includeArchived), queryFn: ({ signal }) => workspaceGet<Record<string, unknown>>( `/api/research/sessions?project=${enc(project)}&include_archived=${includeArchived}&limit=100`, signal), retry: false, refetchInterval: 10_000 });
  const sessions = rows(sessionsQuery.data, 'sessions');
  // null means follow the first available session; an empty string is the
  // user's explicit "No session" selection and must not fall back to it.
  const sessionId = selectedSessionId ?? String(sessions[0]?.id ?? '');
  const activeSessionId = useRef(sessionId);
  useEffect(() => { activeSessionId.current = sessionId; }, [sessionId]);
  const selectedSession = sessions.find(s => s.id === sessionId) ?? null;
  const resetResearchSessionActivity = () => {
    researchCursor.current = 0;
    researchStreamTerminal.current = false;
    setEvents([]);
    setStreamError('');
    setSelectedSourceKey('');
    setSourceFilter('');
  };
  const reportQuery = useQuery({ queryKey: researchQueryKeys.report( sessionId), queryFn: ({ signal }) => workspaceGet<Record<string, unknown>>( `/api/research/sessions/${enc(sessionId)}/report`, signal), enabled: !!sessionId, retry: false, refetchInterval: ['running', 'queued', 'retrying'].includes(String(selectedSession?.status ?? '')) ? 2500 : false });
  const checkpointsQuery = useQuery({ queryKey: researchQueryKeys.checkpoints( sessionId), queryFn: ({ signal }) => workspaceGet( `/api/research/sessions/${enc(sessionId)}/checkpoints`, signal), enabled: !!sessionId && ['Checkpoints', 'Activity'].includes(sideTab), retry: false, refetchInterval: ['running', 'queued', 'retrying'].includes(String(selectedSession?.status ?? '')) ? 2500 : false });
  const graphQuery = useQuery({ queryKey: ['research', 'source-graph', sessionId, project], queryFn: ({ signal }) => workspaceGet( `/api/research/sessions/${enc(sessionId)}/source-graph`, signal), enabled: !!sessionId && sideTab === 'Graph', retry: false });
  const sourceNotesQuery = useQuery({ queryKey: ['research', 'source-notes', sessionId, project], queryFn: ({ signal }) => workspaceGet<Record<string, unknown>>( `/api/research/sessions/${enc(sessionId)}/source-notes?project=${enc(project)}`, signal), enabled: !!sessionId && sideTab === 'Notes', retry: false });
  const report = reportQuery.data; const sources = rows(report, 'sources'); const reportText = String(report?.report ?? selectedSession?.report ?? '');
  const persistedActivity = rows(checkpointsQuery.data, 'checkpoints').map(checkpoint => ({ type: 'checkpoint', cursor: checkpoint.id, checkpoint }));
  const activityEvents = (() => {
    const merged = new Map<string, JsonRecord>();
    for (const event of persistedActivity) merged.set(String(event.cursor ?? merged.size), event);
    for (const event of events) {
      if (event.type === 'session' && !record(event, 'checkpoint')) continue;
      const checkpoint = record(event, 'checkpoint');
      const key = String(checkpoint?.id ?? event.cursor ?? event.id ?? `event-${merged.size}`);
      merged.set(key, event);
    }
    return [...merged.values()].sort((left, right) => Number(left.cursor ?? 0) - Number(right.cursor ?? 0));
  })();
  const safeSourceUrl = (value: unknown): string | undefined => {
    if (typeof value !== 'string') return undefined;
    try { const url = new URL(value); return ['http:', 'https:'].includes(url.protocol) ? url.href : undefined; } catch { return undefined; }
  };
  const sourceKey = (source: ApiRow, index: number) => String(source.id ?? source.url ?? `${sessionId}-source-${index}`);
  const sourceNoteStorageKey = `${sessionId}:${selectedSourceKey}`;
  const selectedSource = sources.find((source, index) => sourceKey(source, index) === selectedSourceKey) ?? null;
  useEffect(() => {
    
    const saved = rows(sourceNotesQuery.data, 'notes');
    if (!saved.length) return;
    setSourceNotes(current => {
      const next = { ...current };
      for (const item of saved) {
        const key = `${sessionId}:${String(item.source_key ?? '')}`;
        if (item.source_key && next[key] === undefined) next[key] = String(item.content ?? '');
      }
      return next;
    });
  }, [ sessionId, sourceNotesQuery.data]);
  const sourceNoteSaveMutation = useMutation({
    mutationFn: ({ content, targetId, sourceKey: key }: { content: string; targetId: string; sourceKey: string }) => workspacePost( `/api/research/sessions/${enc(targetId)}/source-notes/${enc(key)}`, { project, content }),
    onSuccess: async (response, variables) => {
      const saved = record(response, 'note');
      setSourceNotes(current => ({ ...current, [`${variables.targetId}:${variables.sourceKey}`]: String(saved?.content ?? '') }));
      setActionMessage(String(saved?.content ?? '') ? 'Source note saved to this Research session.' : 'Source note cleared from this Research session.');
      await queryClient.invalidateQueries({ queryKey: ['research', 'source-notes', variables.targetId] });
    },
    onError: error => setActionMessage(apiConnectionMessage(error)),
  });
  const filteredSources = sources.map((source, index) => ({ source, index })).filter(({ source }) => `${String(source.title ?? '')} ${String(source.url ?? '')} ${String(source.snippet ?? '')}`.toLowerCase().includes(sourceFilter.trim().toLowerCase()));
  const runMutation = useMutation({ mutationFn: ({ query, allowExternal }: { query: string; allowExternal: boolean }) => workspacePost( '/api/research/sessions', { query, project, max_iterations: 3, max_attempts: 3, allow_external: allowExternal }), onSuccess: async data => { const session = record(data, 'session'); if (session?.id) { resetResearchSessionActivity(); researchStreamTerminal.current = false; setSelectedSessionId(String(session.id)); } setEvents([]);  await refreshResearchSession(); } });
  const cancelMutation = useMutation({
    mutationFn: (targetId: string) => workspacePost( `/api/research/sessions/${enc(targetId)}/cancel`, {}),
    onSuccess: async (response, targetId) => {
      const cancelledSession = record(response, 'session');
      if (cancelledSession?.cancel_requested && activeSessionId.current === targetId) {
        try {
          const checkpointResponse = await workspaceGet<Record<string, unknown>>( `/api/research/sessions/${enc(targetId)}/checkpoints`);
          const cancellationCheckpoints = rows(checkpointResponse, 'checkpoints').filter(checkpoint => ['cancel-requested', 'cancelled'].includes(String(checkpoint.stage)));
          const cancellationCheckpoint = cancellationCheckpoints[cancellationCheckpoints.length - 1];
          if (cancellationCheckpoint && activeSessionId.current === targetId) {
            const cursor = Number(cancellationCheckpoint.id);
            if (Number.isFinite(cursor)) researchCursor.current = Math.max(researchCursor.current, cursor);
            setEvents(current => current.some(event => Number(event.cursor ?? record(event, 'checkpoint')?.id ?? 0) === cursor)
              ? current
              : [...current, { type: 'checkpoint', cursor, checkpoint: cancellationCheckpoint }].slice(-200));
          }
        } catch {
          // The authenticated event stream remains the source of later updates.
        }
      }
      await refreshResearchSession(targetId, true);
    },
  });
  const lifecycleMutation = useMutation({
    mutationFn: ({ targetId, action, body = {} }: { targetId: string; action: 'archive' | 'retry' | 'branch' | 'delete'; body?: JsonRecord }) => workspacePost( `/api/research/sessions/${enc(targetId)}/${action}`, body),
    onSuccess: async (data, variables) => {
      if (activeSessionId.current !== variables.targetId) {
        await refreshResearchSession(variables.targetId);
        return;
      }
      setActionMessage(variables.action === 'delete' ? 'Research session deleted.' : variables.action === 'archive' ? (variables.body?.archived ? 'Research session archived.' : 'Research session restored.') : variables.action === 'branch' ? 'Branch created from the selected research session.' : 'Research retry queued.');
      if (variables.action === 'delete') {
        // A deleted session can be replaced by the next session in the list. Clear
        // its event cursor and source selection before that session's queries run.
        resetResearchSessionActivity();
        setSelectedSessionId(null);
      }
      const nextSession = record(data, 'session');
      if (variables.action === 'retry' || (nextSession?.id && variables.action === 'branch')) { resetResearchSessionActivity(); if (nextSession?.id) setSelectedSessionId(String(nextSession.id)); setStreamEpoch(value => value + 1); }
      await refreshResearchSession(variables.action === 'delete' ? undefined : variables.targetId);
    },
    onError: (error, variables) => {
      if (activeSessionId.current === variables.targetId) setActionMessage(apiConnectionMessage(error));
    },
  });
  const saveToChatMutation = useMutation({
    mutationFn: () => workspacePost( '/api/chat/research-record', { query: String(selectedSession?.query ?? ''), report: reportText, project: String(selectedSession?.project ?? project), sources, research_session_id: sessionId }),
    onSuccess: async result => {
      const conversationId = String(record(result, 'conversation')?.id ?? result.conversation_id ?? '');
      setActionMessage(conversationId ? ('Research report saved to chat history.') : 'The backend recorded this research exchange.'); setSavedConversationId(conversationId);
      await queryClient.invalidateQueries({ queryKey: chatQueryKeys.conversations() });
    },
    onError: error => setActionMessage(apiConnectionMessage(error)),
  });
  const sessionStatus = String(selectedSession?.status ?? report?.status ?? '');
  const saveSelectedSourceNote = () => {
    const content = String(sourceNotes[sourceNoteStorageKey] ?? '');
    
    sourceNoteSaveMutation.mutate({ content, targetId: sessionId, sourceKey: selectedSourceKey });
  };
  // The default selection can move to another session without a user choice, so
  // the previous session's cursor, terminal flag and events must not carry over.
  const streamSessionId = useRef(sessionId);
  useEffect(() => {
    if (streamSessionId.current !== sessionId) {
      streamSessionId.current = sessionId;
      resetResearchSessionActivity();
    }
    if (!sessionId || ['completed', 'failed', 'cancelled', 'archived'].includes(sessionStatus)) return;
    const controller = new AbortController();
    void (async () => {
      let retryMs = 300;
      while (!controller.signal.aborted && !researchStreamTerminal.current) {
        try {
          await readEventStream(`/api/research/sessions/${enc(sessionId)}/stream?after_id=${researchCursor.current}&timeout=120`, event => {
            const cursor = Number(event.cursor ?? record(event, 'checkpoint')?.id ?? 0);
            if (Number.isFinite(cursor)) researchCursor.current = Math.max(researchCursor.current, cursor);
            if (event.type === 'complete') researchStreamTerminal.current = true;
            setStreamError('');
            setEvents(current => {
              const duplicate = Number.isFinite(cursor) && cursor > 0
                ? current.some(item => Number(item.cursor ?? record(item, 'checkpoint')?.id ?? 0) === cursor)
                : Boolean(event.id) && current.some(item => String(item.id) === String(event.id));
              return duplicate ? current : [...current, event].slice(-200);
            });
            void refreshResearchSession(sessionId);
          }, controller.signal);
          retryMs = 300;
          if (!researchStreamTerminal.current && !controller.signal.aborted) await new Promise(resolve => window.setTimeout(resolve, 400));
        } catch (error) {
          if (controller.signal.aborted) break;
          const failure = eventStreamFailure(error, 'research');
          setStreamError(failure.message);
          if (failure.terminal) break;
          await new Promise(resolve => window.setTimeout(resolve, retryMs));
          retryMs = Math.min(retryMs * 2, 5000);
        }
      }
    })();
    return () => controller.abort();
  }, [sessionId, sessionStatus, queryClient, streamEpoch]);
  const tabs = ['Summary', 'Findings', 'Sources', 'Notes'];
  const sideTabs = ['Sources', 'Notes', 'Activity', 'Checkpoints', 'Graph'];
  const descriptions: Record<string, string> = {
    Summary: 'A research report and its evidence will appear here after a connected run completes.',
    Findings: 'Findings are shown with their source references and supporting evidence.',
    Sources: 'Sources discovered and reviewed during the selected research run.',
    Notes: 'Review notes saved alongside the selected report.',
  };
  
  const mainContent = tab === 'Notes'
    ? <section className="card padded"><div className="section-head"><h2>Research notes</h2><span className="caption">Local draft · not saved</span></div><textarea className="textarea" rows={7} value={notes[sessionId] ?? ''} onChange={event => setNotes(current => ({ ...current, [sessionId]: event.target.value }))} placeholder="Write a private review note…" aria-label="Research note draft"/><p className="caption section-space">This draft stays in this screen and is not sent or persisted.</p></section>
    : tab === 'Sources' ? <section className="card padded"><h2>Sources</h2>{sources.length ? <div className="list section-space">{sources.map((source, i) => <article key={sourceKey(source, i)} className="card padded"><button type="button" className="btn sm" aria-pressed={selectedSourceKey === sourceKey(source, i)} onClick={() => { setSelectedSourceKey(sourceKey(source, i)); setSideTab('Notes'); }}><strong>{String(source.title ?? source.url ?? `Source ${i + 1}`)}</strong></button>{safeSourceUrl(source.url) && <a href={safeSourceUrl(source.url)} target="_blank" rel="noreferrer">{String(source.url)}</a>}{typeof source.snippet === 'string' && <p>{source.snippet}</p>}</article>)}</div> : loadState(reportQuery) ?? <div className="empty"><BookOpen className="icon lg"/><h3>No sources returned</h3><p>This research session has not returned sources.</p></div>}</section>
    : <section className="card research-summary"><h2>{sessionId ? tab === 'Summary' ? String(report?.title ?? selectedSession?.query ?? 'Research report') : `Findings · ${String(selectedSession?.query ?? '')}` : 'No report selected'}</h2>{reportQuery.isLoading && <p>Loading report…</p>}{reportQuery.error && backendNotice(reportQuery.error)}{reportText ? <article className="message-body" aria-label="Research report" style={{ overflow: 'auto', maxHeight: '60vh', marginTop: 12 }}>{renderMarkdown(reportText, { numberedLists: true })}</article> : <><p style={{ marginTop: 9 }}>{sessionId ? selectedSession?.error ? String(selectedSession.error) : descriptions[tab] : descriptions[tab]}</p><div className="research-empty-indicator"><FileText className="icon lg"/><span>{sessionId ? `Research status: ${sessionStatus || 'loading'}` : 'No research session available'}</span></div></>}</section>;
  return <div className="page research-page"><div className="research-shell"><section className="research-article"><div className="row between align-start">
  <div className="row align-start"><span className="square-icon blue"><FileText className="icon sm"/></span><div><h1 className="research-title">{'Research'}</h1><div className="row section-space" style={{ marginTop: 8 }}>{<span className="muted small">{selectedSession ? `${String(selectedSession.query ?? '')} · ${sessionStatus}` : sessionsQuery.isLoading ? 'Loading research sessions…' : 'No report selected'}</span>}</div></div></div>
  <div className={'row'} style={undefined}>
    {selectedSession && ['queued', 'running', 'retrying', 'waiting'].includes(sessionStatus) && <button className="btn sm" type="button" disabled={cancelMutation.isPending} onClick={() => cancelMutation.mutate(sessionId)}>{cancelMutation.isPending ? 'Cancelling…' : 'Cancel run'}</button>}
    <button className="btn sm" type="button" disabled={!reportText} title={!reportText ? 'Export becomes available when a report is loaded' : 'Download the selected report'} onClick={() => { downloadBlob(new Blob([reportText], { type: 'text/markdown' }), 'research-report.md'); }}><Download className="icon sm"/>Export</button>
    
  </div>
</div><p className="intro">{'Research questions, findings and sources stay together for review.'}</p>{<details className="research-run-controls"><summary className="btn sm">New research</summary><div className="research-run-popover"><form className="row section-space" onSubmit={e => { e.preventDefault(); if (queryText.trim() && !runMutation.isPending) { runMutation.mutate({ query: queryText.trim(), allowExternal: allowExternalResearch }); setAllowExternalResearch(false); } }}><input className="input flex1" aria-label="Research question" placeholder="Ask a research question…" value={queryText} onChange={e => { setQueryText(e.target.value); setAllowExternalResearch(false); }} /><button className="btn primary" type="submit" disabled={!queryText.trim() || runMutation.isPending}>{runMutation.isPending ? 'Starting…' : 'Run research'}</button></form><label className="row caption section-space"><input type="checkbox" aria-label="Allow external research sources" checked={allowExternalResearch} onChange={event => setAllowExternalResearch(event.target.checked)}/>Allow external research sources</label><p className="caption">Off by default. When enabled, the backend may contact external sources for this research run.</p>{runMutation.error && backendNotice(runMutation.error)}{cancelMutation.error && backendNotice(cancelMutation.error)}{sessionsQuery.error && backendNotice(sessionsQuery.error)}{streamError && <p className="note-panel" role="alert">{streamError}</p>}<div className="row section-space"><label className="caption" htmlFor="research-session">Session</label><select id="research-session" className="input flex1" value={sessionId} onChange={e => { resetResearchSessionActivity(); setSelectedSessionId(e.target.value); setActionMessage(''); setSavedConversationId(''); setStreamEpoch(value => value + 1); }}><option value="">No session</option>{sessions.map(s => <option key={String(s.id)} value={String(s.id)}>{String(s.query ?? s.id)} · {String(s.status ?? '')}{s.archived ? ' · archived' : ''}</option>)}</select><label className="caption"><input type="checkbox" checked={includeArchived} onChange={e => setIncludeArchived(e.target.checked)}/> Include archived</label><span className="caption" title="Historical sessions without verified ownership remain inaccessible">Legacy sessions require owner attribution</span><button type="button" className="icon-btn" aria-label="Refresh research sessions" onClick={() => void sessionsQuery.refetch()}><RefreshCw className="icon sm"/></button></div>
{selectedSession && <div className="row section-space" aria-label="Research session actions">{['failed', 'cancelled'].includes(sessionStatus) && <button className="btn sm" type="button" disabled={lifecycleMutation.isPending} onClick={() => lifecycleMutation.mutate({ targetId: sessionId, action: 'retry' })}><RotateCcw className="icon xs"/>Retry</button>}<button className="btn sm" type="button" disabled={lifecycleMutation.isPending} onClick={() => lifecycleMutation.mutate({ targetId: sessionId, action: 'branch', body: { label: 'Research branch' } })}><GitBranch className="icon xs"/>Branch</button><button className="btn sm" type="button" disabled={lifecycleMutation.isPending} onClick={() => lifecycleMutation.mutate({ targetId: sessionId, action: 'archive', body: { archived: !Boolean(selectedSession.archived) } })}><Archive className="icon xs"/>{selectedSession.archived ? 'Restore' : 'Archive'}</button><button className="btn sm" type="button" disabled={lifecycleMutation.isPending || sessionStatus === 'running'} title={sessionStatus === 'running' ? 'Cancel a running session before deleting it' : 'Delete this saved session'} onClick={() => { if (window.confirm('Delete this research session and its sources?')) lifecycleMutation.mutate({ targetId: sessionId, action: 'delete' }); }}><Trash2 className="icon xs"/>Delete</button>{sessionStatus === 'completed' && reportText && <button className="btn sm" type="button" disabled={saveToChatMutation.isPending} onClick={() => saveToChatMutation.mutate()}><MessageSquareText className="icon xs"/>{saveToChatMutation.isPending ? 'Saving…' : 'Save to chat'}</button>}</div>}
{actionMessage && <p className="note-panel" role={lifecycleMutation.isError || saveToChatMutation.isError ? 'alert' : 'status'}>{actionMessage}{savedConversationId && <a className="section-space" href={viewHref('chat', { conversation_id: savedConversationId })}>Open conversation</a>}</p>}
 </div></details>}<Tabs items={tabs} value={tab} onChange={setTab}/>{mainContent}</section><aside className="research-side">
  <Tabs items={sideTabs.slice(0, 3)} value={sideTab} onChange={setSideTab}/>
  {sideTab === 'Sources' ? <>
    <div className="section-head"><h3>{'Sources'}</h3><ResearchSideMenu value={sideTab} onChange={setSideTab}/></div>
    <label className="search-field"><Search className="icon sm"/><input aria-label="Find a source" placeholder="Find a source…" value={sourceFilter} onChange={e => setSourceFilter(e.target.value)}/></label>
    {filteredSources.length ? <div className="research-source-list">{filteredSources.map(({ source, index }) => <button type="button" className="timeline-row" aria-pressed={selectedSourceKey === sourceKey(source, index)} key={sourceKey(source, index)} onClick={() => { setSelectedSourceKey(sourceKey(source, index)); setSideTab('Notes'); }}><BookOpen className="icon xs"/><span className="truncate">{String(source.title ?? source.url ?? `Source ${index + 1}`)}</span></button>)}</div> : loadState(reportQuery) ?? <div className="empty"><BookOpen className="icon sm"/><h3>{sources.length ? 'No matching sources' : 'No sources loaded'}</h3><p>{sources.length ? 'Change the source filter to see other results.' : 'Sources appear when the selected session returns them.'}</p></div>}
  </> : sideTab === 'Notes' ? <div className="card padded"><div className="section-head"><h3>Source notes</h3><ResearchSideMenu value={sideTab} onChange={setSideTab}/></div><p className="muted small" style={{ margin: '8px 0 12px' }}>Keep notes next to the report while reviewing evidence.</p>{selectedSource ? <p className="muted small">{String(selectedSource.title ?? selectedSource.url ?? 'Selected source')}</p> : null}{sourceNotesQuery.isLoading && <p className="caption" role="status">Loading notes for this research session…</p>}{sourceNotesQuery.error && backendNotice(sourceNotesQuery.error)}<textarea className="textarea" aria-label="Local source note" rows={6} value={sourceNotes[sourceNoteStorageKey] ?? ''} onChange={event => setSourceNotes(current => ({ ...current, [sourceNoteStorageKey]: event.target.value }))} placeholder="Add a note…"/>{<p className="caption section-space">Notes are saved with this research session and selected source.</p>}<div className="row end section-space"><button type="button" className="btn sm" disabled={!selectedSourceKey || !sessionId || sourceNoteSaveMutation.isPending || (sourceNotesQuery.isLoading) || (sourceNotesQuery.isError && sourceNotes[sourceNoteStorageKey] === undefined)} onClick={saveSelectedSourceNote}>{sourceNoteSaveMutation.isPending ? 'Saving…' : 'Save source note'}</button></div>{sourceNoteSaveMutation.error && backendNotice(sourceNoteSaveMutation.error)}{actionMessage && <p className="caption" role={sourceNoteSaveMutation.isError ? 'alert' : 'status'}>{actionMessage}</p>}</div>
  : sideTab === 'Checkpoints' ? <><div className="section-head"><h3>Backend checkpoints</h3><ResearchSideMenu value={sideTab} onChange={setSideTab}/><button type="button" className="icon-btn" aria-label="Refresh checkpoints" onClick={() => void checkpointsQuery.refetch()}><RefreshCw className="icon xs"/></button></div>{checkpointsQuery.error ? backendNotice(checkpointsQuery.error) : rows(checkpointsQuery.data, 'checkpoints').length ? <div className="timeline" role="log" aria-label="Research checkpoints">{rows(checkpointsQuery.data, 'checkpoints').map((checkpoint, i) => <div className="timeline-row" key={String(checkpoint.id ?? i)}><Info className="icon xs"/><span><strong>{String(checkpoint.stage ?? 'checkpoint')}</strong><br/>{String(checkpoint.message ?? '')}{checkpoint.progress !== undefined && ` · ${String(checkpoint.progress)}%`}</span></div>)}</div> : loadState(checkpointsQuery) ?? <p className="caption">No checkpoints have been recorded for this session.</p>}</>
  : sideTab === 'Graph' ? <><div className="section-head"><h3>Source graph</h3><ResearchSideMenu value={sideTab} onChange={setSideTab}/><Network className="icon sm"/></div>{graphQuery.error ? backendNotice(graphQuery.error) : graphQuery.isLoading ? <p className="caption">Loading source graph…</p> : <><div className="list">{rows(graphQuery.data, 'nodes').map((node, i) => <div className="timeline-row" key={String(node.id ?? i)}><span className="timeline-mark"><Network className="icon xs"/></span><span><strong>{String(node.label ?? node.id ?? 'Node')}</strong><br/><small>{String(node.kind ?? 'node')}</small></span></div>)}</div><div className="list">{rows(graphQuery.data, 'edges').map((edge, i) => <div className="timeline-row" key={String(edge.to ?? i)}><GitBranch className="icon xs"/><span>{String(edge.from ?? 'research')} → {String(edge.to ?? 'source')} · {String(edge.relation ?? 'related')}</span></div>)}</div><p className="caption">{rows(graphQuery.data, 'edges').length} source relationship(s) reported by the backend.</p></>}</>
  : <><div className="section-head"><h3>Research activity</h3><ResearchSideMenu value={sideTab} onChange={setSideTab}/></div><div className="timeline" role="log" aria-live="polite">{activityEvents.length ? activityEvents.map((event, i) => { const checkpoint = record(event, 'checkpoint'); return <div className="timeline-row" key={String(event.cursor ?? i)}><span className="timeline-mark"><Info className="icon xs"/></span><span><strong>{String(checkpoint?.stage ?? event.type ?? 'event')}</strong><br/>{String(checkpoint?.message ?? event.status ?? '')}{checkpoint?.progress !== undefined && ` · ${String(checkpoint.progress)}%`}</span></div>; }) : <div className="timeline-row"><span className="timeline-mark"><Info className="icon xs"/></span><span>{checkpointsQuery.isLoading ? 'Loading recorded run activity' : checkpointsQuery.error ? `Activity history unavailable: ${apiConnectionMessage(checkpointsQuery.error)}` : !sessionId ? 'No run events received' : ['completed', 'failed', 'cancelled', 'archived'].includes(sessionStatus) ? 'No backend run events were recorded for this session.' : 'Waiting for backend run events'}</span></div>}</div></>}
  
  {<><div className="divider section-space"/><div className="section-head section-space"><h3>Run details</h3></div>{selectedSession ? <dl><dt>Status</dt><dd>{sessionStatus}</dd><dt>Provider</dt><dd>{String(selectedSession.provider ?? 'auto')}</dd><dt>Started</dt><dd>{String(selectedSession.created_at ?? '—')}</dd><dt>External providers</dt><dd>{selectedSession.allow_external ? 'Allowed' : 'Disabled'}</dd></dl> : <div className="empty"><Info className="icon sm"/><p>Select or start a session to see run details.</p></div>}</>}
</aside></div></div>;
}





