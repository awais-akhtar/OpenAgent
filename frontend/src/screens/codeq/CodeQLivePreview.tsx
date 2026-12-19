import { useEffect, useState, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { RefreshCw } from 'lucide-react';
import { enc, record, rows, workspaceGet, workspacePost, errorText } from '../shared/workspaceApi';
import { commandArguments } from './commandArguments';
import { isUntrustedFilesError, untrustedFilesReason } from './untrustedFiles';
const PREVIEW_ISOLATION: Record<string, string> = {
  blocked: 'Contained: this preview runs as the restricted preview account in a Windows container. It can read only this project, copies of the Python and Node.js runtimes and Windows system files, and it cannot open network connections. Name lookups can still leak through the Windows print service, and a preview page opened in your browser can still send data out.',
  guarded: 'Not contained: this preview runs with your account’s access to files. Only Node.js and Python connections to other computers are blocked, and other programs or deliberate code can get around that. A preview page opened in your browser can still send data out.',
};

export function CodeQLivePreview({ projectId }: { projectId: string }) {
  const queryClient = useQueryClient();
  const [command, setCommand] = useState('npm run dev -- --host 127.0.0.1');
  const [confirmed, setConfirmed] = useState(false);
  const [message, setMessage] = useState('');
  // An ended preview stays visible (with why it ended) until the owner chooses to start another.
  const [dismissedId, setDismissedId] = useState('');
  const previewUrl = `/api/codebase/projects/${enc(projectId)}/preview`;
  const toolsUrl = `/api/codebase/projects/${enc(projectId)}/tools`;
  const sessionKey = ['codeq', 'preview', projectId] as const;
  const processQuery = useQuery({
    queryKey: sessionKey,
    queryFn: ({ signal }) => workspaceGet( previewUrl, signal),
    enabled: Boolean(projectId), retry: false,
    refetchInterval: query => String(record(query.state.data, 'preview')?.status ?? '') === 'running' ? 1500 : false,
  });
  const session = record(processQuery.data, 'preview');
  const sessionId = String(session?.id ?? '');
  const processStatus = String(session?.status ?? '');
  const processId = String(session?.process_id ?? '');
  const showSession = Boolean(session) && dismissedId !== sessionId;
  const logsQuery = useQuery({
    queryKey: ['codeq', 'preview-logs', projectId, sessionId, processStatus],
    queryFn: ({ signal }) => workspaceGet( `${previewUrl}/logs?limit=20000`, signal),
    enabled: showSession, retry: false,
    refetchInterval: processStatus === 'running' ? 1500 : false,
  });
  const startMutation = useMutation({
    mutationFn: (acceptUntrusted: boolean) => workspacePost(previewUrl, { command: commandArguments(command), approved: true, ...(acceptUntrusted ? { accept_untrusted_files: true } : {}) }),
    onSuccess: async () => {
      setMessage('Preview starting. Waiting for its local address.');
      setConfirmed(false); setDismissedId('');
      await queryClient.invalidateQueries({ queryKey: sessionKey });
    },
    // A refused start may already have stopped the earlier preview.
    onError: () => { void queryClient.invalidateQueries({ queryKey: sessionKey }); },
  });
  const needsAcceptance = isUntrustedFilesError(startMutation.error);
  const stopMutation = useMutation({
    mutationFn: () => workspacePost( `${previewUrl}/stop`, {}),
    onSuccess: async () => { setMessage('Preview stopped.'); await queryClient.invalidateQueries({ queryKey: sessionKey }); },
    onError: error => setMessage(errorText(error)),
  });
  const output = `${String(logsQuery.data?.stdout ?? '')}${String(logsQuery.data?.stderr ?? '')}`.trim();
  const localUrl = String(session?.url ?? '') || undefined;
  const readinessQuery = useQuery({
    queryKey: ['codeq', 'preview-readiness', projectId, processId, localUrl],
    queryFn: async () => workspacePost( toolsUrl, { tool: 'probe_local_url', arguments: { url: localUrl, process_id: processId }, approved: false }),
    enabled: Boolean(processId && localUrl && processStatus === 'running'), retry: false,
    refetchInterval: query => record(query.state.data, 'result')?.reachable === true || query.state.dataUpdateCount >= 8 ? false : 2000,
  });
  const readiness = record(readinessQuery.data, 'result');
  useEffect(() => { if (localUrl) setMessage(''); }, [localUrl]);
  const ended = processStatus === 'stopped' || processStatus === 'failed';
  const endedNotice = ended
    ? `${processStatus === 'failed' ? `Preview process failed${session?.exit_code != null ? ` with code ${String(session.exit_code)}` : ''}.` : 'Preview process stopped.'} ${String(session?.stop_message ?? '')}`.trim()
    : '';
  const processError = processQuery.error ? errorText(processQuery.error) : endedNotice;
  const startPreview = (event: FormEvent) => {
    event.preventDefault();
    if (!confirmed || !command.trim()) return;
    if (!window.confirm('Run this command in the selected CodeQ project workspace? Project scripts can perform actions permitted to this local application account.')) return;
    setMessage(''); startMutation.mutate(false);
  };
  const ports = rows(session, 'urls');
  const isolation = PREVIEW_ISOLATION[String(session?.network ?? '')];
  return <section className="codeq-live-preview-session" aria-label="Live CodeQ preview session">
    {!showSession ? <form onSubmit={startPreview}>
      <p className="caption">Start a local preview process inside the selected CodeQ workspace. Nothing starts until you review and confirm the command.</p>
      <label className="field-label">Preview command<input className="input" aria-label="Preview command" value={command} onChange={event => { setCommand(event.target.value); startMutation.reset(); }} required maxLength={500}/></label>
      <label className="row caption section-space"><input type="checkbox" checked={confirmed} onChange={event => setConfirmed(event.target.checked)}/> I reviewed this command and approve running project code locally.</label>
      <button className="btn primary" type="submit" disabled={!confirmed || !command.trim() || startMutation.isPending}>{startMutation.isPending ? 'Starting preview…' : 'Start preview'}</button>
      {needsAcceptance ? <div className="note-panel" role="alert"><p>{untrustedFilesReason(startMutation.error)} This preview would run without containment.</p><div className="row end"><button className="btn sm" type="button" onClick={() => startMutation.reset()}>Do not run</button><button className="btn sm primary" type="button" disabled={!confirmed || !command.trim() || startMutation.isPending} onClick={() => startMutation.mutate(true)}>Accept untrusted files and start</button></div></div> : startMutation.error && <p className="caption" role="alert">{errorText(startMutation.error)}</p>}
      {message && <p className="caption" role="status">{message}</p>}
    </form> : <>
      <div className="row between"><span className={`tag ${processStatus === 'running' ? 'green' : ended || processQuery.error ? 'red' : 'orange'}`}>{processQuery.isLoading ? 'Checking process…' : processStatus || 'Status unavailable'}</span><div className="row"><button className="icon-btn" type="button" aria-label="Refresh preview status" disabled={processQuery.isFetching} onClick={() => void processQuery.refetch()}><RefreshCw className="icon sm"/></button>{ended ? <button className="btn sm" type="button" onClick={() => { setMessage('The previous preview ended. Review and confirm a command to start another.'); setDismissedId(sessionId); }}>Start another preview</button> : <button className="btn sm danger" type="button" disabled={stopMutation.isPending || !processStatus || processQuery.isLoading || Boolean(processQuery.error)} onClick={() => stopMutation.mutate()}>{stopMutation.isPending ? 'Stopping…' : 'Stop preview'}</button>}</div></div>
      {processQuery.isLoading && <p className="caption" role="status">Reading process status and output from the backend…</p>}
      {processError && <p className="note-panel" role="alert">{processError}</p>}
      {!processError && processStatus === 'running' && (localUrl ? <div className="row between" role="status"><p className="caption">{readiness?.reachable === true ? 'Preview is ready' : readiness?.error ? 'Local preview is not responding yet' : readinessQuery.error ? 'Local preview readiness could not be checked' : readiness?.http_status ? `Preview responded with HTTP ${String(readiness.http_status)}` : 'Checking local preview readiness…'} · <a href={localUrl} target="_blank" rel="noreferrer">{localUrl}</a></p><button className="icon-btn" type="button" aria-label="Retry preview readiness check" disabled={readinessQuery.isFetching} onClick={() => void readinessQuery.refetch()}><RefreshCw className="icon xs"/></button></div> : <p className="caption" role="status">Process is running; waiting for a loopback URL in its output.</p>)}
      {!processError && processStatus === 'running' && ports.length > 1 && <ul className="caption" aria-label="Other preview addresses">{ports.slice(1).map(item => <li key={String(item.url)}>Port {String(item.reported_port)}: <a href={String(item.url)} target="_blank" rel="noreferrer">{String(item.url)}</a></li>)}</ul>}
      {!processError && processStatus === 'running' && session?.network === 'blocked' && ports.filter(item => item.same_port === true).map(item => <p className="caption" role="note" key={`same-${String(item.reported_port)}`}>Port {String(item.reported_port)} keeps its number here as localhost only. A page that calls 127.0.0.1:{String(item.reported_port)} will not reach this preview.</p>)}
      {!processError && processStatus === 'running' && ports.filter(item => item.same_port === false).map(item => <p className="caption" role="note" key={`moved-${String(item.reported_port)}`}>Port {String(item.reported_port)} of the preview is served on port {String(item.port)} here, because OpenAgent could not or does not take the same number. A page that calls port {String(item.reported_port)} directly will not reach this preview.</p>)}
      {processStatus === 'running' && isolation && <p className="caption" role="note">{isolation}</p>}
      {readinessQuery.error && <p className="caption" role="alert">Readiness check failed: {errorText(readinessQuery.error)}</p>}
      {output && <pre className="terminal-window" aria-label="Preview process output" style={{ maxHeight: 190, overflow: 'auto', whiteSpace: 'pre-wrap' }}>{output.slice(-12000)}</pre>}
      {processQuery.error && <button className="btn sm" type="button" disabled={processQuery.isFetching} onClick={() => void processQuery.refetch()}>Retry status</button>}
      {message && <p className="caption" role={startMutation.isError || stopMutation.isError ? 'alert' : 'status'}>{message}</p>}
    </>}
  </section>;
}

