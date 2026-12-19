import { useEffect, useRef, useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Play, Terminal as TerminalIcon, X } from 'lucide-react';
import { Terminal } from '@xterm/xterm';
import { FitAddon } from '@xterm/addon-fit';
import '@xterm/xterm/css/xterm.css';
import { ApiError, errorMessage } from '../../api/client';
import { enc, record, workspaceDelete, workspaceGet, workspacePost } from '../shared/workspaceApi';
import { isUntrustedFilesError, untrustedFilesReason } from './untrustedFiles';

// Output is polled quickly while it is arriving and slowly while the shell is idle.
const BUSY_POLL_MS = 100;
const IDLE_POLL_MS = 800;

export function CodeQTerminal({ cwd, projectId }: { cwd: string; projectId: string }) {
  const [approved, setApproved] = useState(false);
  const [sessionId, setSessionId] = useState('');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const viewport = useRef<HTMLDivElement>(null);
  const currentProject = useRef(projectId);
  currentProject.current = projectId;
  const mounted = useRef(true);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  const start = useMutation({
    mutationFn: async (acceptUntrusted: boolean) => {
      const created = await workspacePost('/api/terminal/sessions', { codebase_project_id: projectId, cwd, approved, ...(acceptUntrusted ? { accept_untrusted_files: true } : {}) });
      const id = String(record(created, 'session')?.id ?? '');
      if (!id) throw new Error('The backend did not create a restricted terminal session.');
      if (!mounted.current || currentProject.current !== projectId) {
        await workspaceDelete(`/api/terminal/sessions/${enc(id)}`);
        return;
      }
      setError(''); setSessionId(id); setRunning(true);
    },
  });
  const resetStart = start.reset;
  useEffect(() => { setSessionId(''); setApproved(false); setError(''); resetStart(); }, [projectId, resetStart]);
  useEffect(() => {
    if (!sessionId || !viewport.current) return;
    const endpoint = `/api/terminal/sessions/${enc(sessionId)}`;
    const terminal = new Terminal({ cursorBlink: true, fontSize: 13, fontFamily: 'Consolas, monospace', scrollback: 5000, theme: { background: '#1e1e1e', foreground: '#d4d4d4' } });
    const fit = new FitAddon();
    terminal.loadAddon(fit);
    terminal.open(viewport.current);
    let stopped = false;
    let polling = false;
    let exited = false;
    let offset = 0;
    let delay = BUSY_POLL_MS;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let pending = '';
    let sending = false;
    const failure = (reason: unknown) => { if (!stopped) setError(errorMessage(reason, String(reason))); };
    const poll = async () => {
      if (polling || stopped || exited) return;
      polling = true;
      clearTimeout(timer);
      try {
        const value = await workspaceGet(`${endpoint}?offset=${offset}`);
        if (stopped) return;
        const output = record(value, 'output');
        if (Number(output?.dropped_chars ?? 0) > 0) terminal.write('\r\n[Older output discarded]\r\n');
        const text = String(output?.output ?? '');
        terminal.write(text);
        offset = Number(output?.next_offset ?? offset);
        delay = text ? BUSY_POLL_MS : Math.min(delay * 2, IDLE_POLL_MS);
        setError('');
        const alive = output?.running !== false;
        setRunning(alive);
        if (!alive) { exited = true; clearTimeout(timer); return; }
      } catch (reason) {
        failure(reason);
        // A session the backend no longer has cannot come back.
        if (reason instanceof ApiError && reason.status === 404) {
          exited = true;
          setRunning(false);
          return;
        }
        delay = IDLE_POLL_MS;
      } finally { polling = false; }
      if (!stopped) { clearTimeout(timer); timer = setTimeout(() => { void poll(); }, delay); }
    };
    // One request at a time keeps keystroke order; what is typed meanwhile goes in the next one.
    const send = async () => {
      if (sending) return;
      sending = true;
      try {
        while (pending && !stopped) {
          const text = pending;
          pending = '';
          await workspacePost(`${endpoint}/input`, { owner: 'local', text });
          delay = BUSY_POLL_MS;
          clearTimeout(timer);
          if (!exited) timer = setTimeout(() => { void poll(); }, delay);
        }
      } catch (reason) { failure(reason); } finally { sending = false; }
    };
    const input = terminal.onData(text => { pending += text; void send(); });
    const resize = () => {
      if (stopped || !viewport.current?.clientWidth || !viewport.current.clientHeight) return;
      fit.fit();
      void workspacePost(`${endpoint}/resize`, { owner: 'local', cols: terminal.cols, rows: terminal.rows }).catch(failure);
    };
    const observer = new ResizeObserver(resize);
    observer.observe(viewport.current);
    resize();
    terminal.focus();
    void poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
      observer.disconnect(); input.dispose(); terminal.dispose();
      void workspaceDelete(endpoint).catch(() => undefined);
    };
  }, [sessionId]);
  const needsAcceptance = isUntrustedFilesError(start.error);
  const message = error || (!needsAcceptance && start.error instanceof Error ? start.error.message : '');
  return <section className="codeq-terminal-panel" aria-label="Terminal">
    <header className="codeq-terminal-panel-head"><TerminalIcon size={15}/><strong>Terminal</strong><span className="codeq-terminal-kind">cmd</span><span className="caption codeq-terminal-cwd" title={cwd}>{cwd || 'Select a project workspace'}</span>
      {sessionId && <><span className={`codeq-terminal-status${running ? ' is-running' : ''}`}>{running ? 'Running' : 'Exited'}</span><button className="icon-btn" type="button" aria-label="Close terminal session" onClick={() => { setSessionId(''); setError(''); }}><X size={14}/></button></>}
    </header>
    <div className="codeq-terminal-viewport">
      {sessionId ? <div className="codeq-terminal-emulator" ref={viewport}/> : <div className="codeq-terminal-empty">Start cmd in this project’s restricted workspace. Workspace writes are allowed; external network access is blocked.</div>}
    </div>
    {!sessionId && <form className="codeq-terminal-start" onSubmit={event => { event.preventDefault(); if (approved && projectId) start.mutate(false); }}>
      <label><input type="checkbox" checked={approved} onChange={event => setApproved(event.target.checked)}/><span>I approve starting a local command shell in this restricted workspace</span></label>
      <button className="btn sm primary" type="submit" disabled={!projectId || !approved || start.isPending}><Play size={12}/>{start.isPending ? 'Starting…' : 'Start cmd'}</button>
    </form>}
    {!sessionId && needsAcceptance && <div className="note-panel" role="alert"><p>{untrustedFilesReason(start.error)}</p><div className="row end"><button className="btn sm" type="button" onClick={() => start.reset()}>Do not run</button><button className="btn sm primary" type="button" disabled={!approved || start.isPending} onClick={() => start.mutate(true)}>Accept untrusted files and start</button></div></div>}
    {message && <p className="codeq-terminal-error" role="alert">{message}</p>}
  </section>;
}
