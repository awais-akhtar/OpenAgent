import { loadState } from '../../components/loadState';
import { useState, useRef, useEffect } from 'react';
import { useQueryClient, useQuery, useMutation } from '@tanstack/react-query';
import { enc, apiGet, ApiError, apiPost, apiConnectionMessage } from '../../api/client';
import { asRecords } from '../../api/records';
import { motion } from 'motion/react';
import { LockKeyhole, Shield, Search, Bot, Workflow, MoreHorizontal, Clock3, FileClock, Database } from 'lucide-react';
import { handleTabListKeyDown, tabIndex } from '../../components/tabKeyboard';
import { mergeAgentEventPage, pageMotion, Icon, Disconnected, activeProject } from './shared';
import { useEventStream } from '../../api/useEventStream';

export function AgentsScreen() {
  const project = activeProject();
  const [view, setView] = useState<"Workspace" | "Directory" | "Access">("Workspace");
  const [mobilePane, setMobilePane] = useState("Coordinator");
  const [query, setQuery] = useState("");
  const [goal, setGoal] = useState("");
  const [agentId, setAgentId] = useState("executive");
  const [fromAgentId, setFromAgentId] = useState("executive");
  const [runMode, setRunMode] = useState<"run" | "delegate">("run");
  const [requestedApprovalId, setRequestedApprovalId] = useState("");
  const [requestedApprovalStatus, setRequestedApprovalStatus] = useState("");
  const [permissionAgent, setPermissionAgent] = useState("executive");
  const [permissionScope, setPermissionScope] = useState("agent.run");
  const [permissionMessage, setPermissionMessage] = useState("");
  const [approvalMessage, setApprovalMessage] = useState("");
  const [selectedRunId, setSelectedRunId] = useState("");
  const [selectedJobId, setSelectedJobId] = useState("");
  const [showAllRuns, setShowAllRuns] = useState(false);
  const queryClient = useQueryClient();
  const agentQuery = useQuery({ queryKey: ["agents"], queryFn: ({ signal }) => apiGet<{ agents?: unknown[] }>("/api/agents", signal), retry: false });
  const runQuery = useQuery({ queryKey: ["agent-runs", project], queryFn: async ({ signal }) => {
    
    try { return await apiGet<{ runs?: unknown[] }>(`/api/agent-runs?project=${enc(project)}&limit=50`, signal); }
    catch (error) { if (error instanceof ApiError && error.status === 404) return { runs: [] }; throw error; }
  }, retry: false });
  const jobsQuery = useQuery({
    queryKey: ["agent-jobs", project],
    queryFn: ({ signal }) => apiGet<{ jobs?: Record<string, unknown>[] }>(`/api/agents/jobs?project=${enc(project)}&limit=50`, signal),
    enabled: true,
    retry: false,
    refetchInterval: query => (query.state.data?.jobs ?? []).some(job => ["queued", "running", "cancelling"].includes(String(job.status ?? "").toLowerCase())) ? 1200 : false,
  });
  const permissionsQuery = useQuery({ queryKey: ["agent-permissions", project], queryFn: ({ signal }) => apiGet<{ permissions?: Record<string, unknown>[] }>(`/api/agents/permissions?project=${enc(project)}`, signal), enabled: view === "Access", retry: false });
  const approvalsQuery = useQuery({ queryKey: ["agent-approvals", project], queryFn: ({ signal }) => apiGet<{ approvals?: Record<string, unknown>[] }>(`/api/agents/approvals?project=${enc(project)}`, signal), enabled: view === "Access", retry: false });
  const agentQueryKeys = {
    runs: ["agent-runs", project],
    jobs: ["agent-jobs", project],
    approvals: ["agent-approvals", project],
    permissions: ["agent-permissions", project],
  } as const;
  const refreshAgentData = (...sections: Array<keyof typeof agentQueryKeys>) =>
    Promise.all(sections.map(section => queryClient.invalidateQueries({ queryKey: agentQueryKeys[section] })));
  const agents = asRecords<Record<string, unknown>>(agentQuery.data?.agents);
  const runs = asRecords<Record<string, unknown>>(runQuery.data?.runs);
  const jobs = asRecords<Record<string, unknown>>(jobsQuery.data?.jobs);
  const permissions = asRecords<Record<string, unknown>>(permissionsQuery.data?.permissions);
  const approvals = asRecords<Record<string, unknown>>(approvalsQuery.data?.approvals);
  const [runError, setRunError] = useState("");
  const [runNotice, setRunNotice] = useState("");
  const runMutation = useMutation<{ run?: Record<string, unknown>; verification?: Record<string, unknown>; job?: Record<string, unknown> }, Error, void>({
    mutationFn: () => apiPost<{ job?: Record<string, unknown> }>("/api/agents/jobs", { agent: agentId, goal: goal.trim(), project, require_approval: requestedApprovalStatus === "approved", ...(requestedApprovalStatus === "approved" ? { approval_id: requestedApprovalId } : {}) }),
    onSuccess: async result => { const newRunId = String(result.run?.id ?? ""); const newJobId = String(result.job?.id ?? ""); if (newRunId) setSelectedRunId(newRunId); if (newJobId) setSelectedJobId(newJobId); setGoal(""); setRunError(""); setRequestedApprovalId(""); setRequestedApprovalStatus(""); await refreshAgentData("runs", "jobs", "approvals"); },
    onError: error => setRunError(apiConnectionMessage(error)),
  });
  const jobActionMutation = useMutation({
    mutationFn: ({ id, action }: { id: string; action: "cancel" | "retry" }) => apiPost<{ job?: Record<string, unknown> }>(`/api/agents/jobs/${enc(id)}/${action}`, {}),
    onSuccess: async result => { if (result.job?.id) setSelectedJobId(String(result.job.id)); setRunError(""); await refreshAgentData("jobs", "runs"); },
    onError: error => setRunError(apiConnectionMessage(error)),
  });
  const delegateMutation = useMutation({
    mutationFn: () => apiPost<Record<string, unknown>>("/api/agents/delegate", { from_agent: fromAgentId, to_agent: agentId, goal: goal.trim(), project }),
    onSuccess: async () => { setGoal(""); setRunError(""); await refreshAgentData("runs"); },
    onError: error => setRunError(apiConnectionMessage(error)),
  });
  const requestApprovalMutation = useMutation({
    mutationFn: () => apiPost<{ approval?: Record<string, unknown> }>("/api/agents/approvals/request", { requested_by: "user", action: "agent.run", reason: `Run ${agentId} for the submitted task`, project, payload: { agent: agentId, goal: goal.trim() } }),
    onSuccess: async result => { setRequestedApprovalId(String(result.approval?.id ?? "")); setRequestedApprovalStatus(String(result.approval?.status ?? "pending")); setRunError(""); setApprovalMessage("Approval request recorded by the backend."); await refreshAgentData("approvals"); },
    onError: error => setRunError(apiConnectionMessage(error)),
  });
  const resolveApprovalMutation = useMutation({
    mutationFn: ({ id, approved }: { id: string; approved: boolean }) => apiPost<{ approval?: Record<string, unknown> }>("/api/agents/approvals/resolve", { approval_id: id, approved }),
    onSuccess: async result => { const nextStatus = String(result.approval?.status ?? "updated"); if (String(result.approval?.id ?? "") === requestedApprovalId) setRequestedApprovalStatus(nextStatus); setApprovalMessage(`Backend approval status: ${nextStatus}.`); await refreshAgentData("approvals"); },
    onError: error => setApprovalMessage(apiConnectionMessage(error)),
  });
  const grantPermissionMutation = useMutation({
    mutationFn: () => apiPost<{ permission?: Record<string, unknown> }>("/api/agents/permissions/grant", { agent: permissionAgent, scope: permissionScope, project, granted_by: "user" }),
    onSuccess: async result => { setPermissionMessage(`Backend permission recorded: ${String(result.permission?.agent_id ?? permissionAgent)} · ${String(result.permission?.scope ?? permissionScope)}.`); await refreshAgentData("permissions"); },
    onError: error => setPermissionMessage(apiConnectionMessage(error)),
  });
  const displayedAgents = agents.filter(agent => !query || `${agent.name ?? ""} ${agent.id ?? ""} ${agent.description ?? ""}`.toLowerCase().includes(query.toLowerCase()));
  const activeJob = selectedJobId
    ? jobs.find(job => String(job.id ?? "") === selectedJobId)
    : selectedRunId ? undefined : jobs[0];
  const activeJobResult = activeJob?.result && typeof activeJob.result === "object" ? activeJob.result as Record<string, unknown> : undefined;
  const activeJobRun = activeJobResult?.run && typeof activeJobResult.run === "object" ? activeJobResult.run as Record<string, unknown> : undefined;
  const mutationRun = runMutation.data?.run ?? activeJobRun;
  const selectedRun = selectedJobId || activeJob ? activeJobRun
    : selectedRunId
      ? runs.find(run => String(run.id ?? "") === selectedRunId) ?? (String(mutationRun?.id ?? "") === selectedRunId ? mutationRun : undefined)
      : mutationRun ?? runs[0];
  const loadApprovalTask = (approval: Record<string, unknown>) => {
    const payload = approval.payload && typeof approval.payload === "object" ? approval.payload as Record<string, unknown> : {};
    const approvedAgent = String(payload.agent ?? "");
    const approvedGoal = String(payload.goal ?? "");
    if (!approvedAgent || !approvedGoal) return;
    setAgentId(approvedAgent);
    setGoal(approvedGoal);
    setRequestedApprovalId(String(approval.id ?? ""));
    setRequestedApprovalStatus(String(approval.status ?? "pending"));
    setRunError("");
    openRunPanelPending.current = true;
    setView("Workspace");
  };
  const panes = ["Coordinator", "Researcher", "Developer", "Tasks"];
  const laneMatchers: Record<string, RegExp> = {
    Coordinator: /executive|planning|coordinat|orchestrat|operation|automation/,
    Researcher: /research|knowledge|scientific|science|writing/,
    Developer: /coding|code|developer|security|communication|voice/,
  };
  const laneProfiles = (pane: string) => displayedAgents.filter(agent => laneMatchers[pane]?.test(`${String(agent.id ?? "")} ${String(agent.name ?? "")} ${String(agent.description ?? "")}`.toLowerCase()));
  const selectedRunAgent = String(selectedRun?.agent ?? "").toLowerCase();
  const selectedRunResponse = String(selectedRun?.response ?? selectedRun?.result ?? selectedRun?.message ?? "").trim();
  const activeJobStatus = String(activeJob?.status ?? "").toLowerCase();
  const activeJobId = activeJob ? String(activeJob.id ?? "") : "";
  const jobEventsCursor = useRef<string>("");
  // Choosing a profile card fills the agent in "Run or delegate"; the panel is a
  // collapsed <details>, so it is opened and the goal focused, or the choice is invisible.
  const runPanelRef = useRef<HTMLDetailsElement>(null);
  const goalRef = useRef<HTMLTextAreaElement>(null);
  // An approval record loads its task into that same panel, which only mounts once the workspace view is back.
  const openRunPanelPending = useRef(false);
  useEffect(() => { if (view !== "Workspace" || !openRunPanelPending.current || !runPanelRef.current) return; openRunPanelPending.current = false; runPanelRef.current.open = true; }, [view]);
  const jobEventsAccum = useRef<Record<string, unknown>[]>([]);
  const prevJobId = useRef<string>("");
  if (prevJobId.current !== activeJobId) { prevJobId.current = activeJobId; jobEventsCursor.current = ""; jobEventsAccum.current = []; }
  const jobIsActive = ["queued", "running", "cancelling"].includes(activeJobStatus);
  // Events arrive over a live stream while the job runs; this counter re-renders for each one.
  const [streamedEvents, setStreamedEvents] = useState({ jobId: "", count: 0 });
  const jobStream = useEventStream({
    path: activeJobId ? `/api/agents/jobs/${enc(activeJobId)}/events/stream` : "",
    active: jobIsActive,
    getCursor: () => jobEventsCursor.current,
    onEvent: event => {
      const merged = mergeAgentEventPage(jobEventsAccum.current, [event], jobEventsCursor.current);
      jobEventsAccum.current = merged.events;
      jobEventsCursor.current = merged.cursor;
      setStreamedEvents(current => ({ jobId: activeJobId, count: current.jobId === activeJobId ? current.count + 1 : 1 }));
    },
    onEnd: () => { void refreshAgentData("jobs", "runs"); },
  });
  const jobEventsQuery = useQuery({
    // The cursor is read inside queryFn; keeping it out of the key means a streamed event does not trigger a refetch.
    queryKey: ["agent-job-events", activeJobId],
    queryFn: async ({ signal }) => {
      const cursor = jobEventsCursor.current;
      const url = `/api/agents/jobs/${enc(activeJobId)}/events?limit=50${cursor ? `&after=${enc(cursor)}` : ""}`;
      const page = await apiGet<{ events?: Record<string, unknown>[]; next?: string }>(url, signal);
      if (signal.aborted || prevJobId.current !== activeJobId) return { events: [], hasMore: false };
      const newEvents = asRecords<Record<string, unknown>>(page.events);
      const merged = mergeAgentEventPage(jobEventsAccum.current, newEvents, cursor);
      jobEventsAccum.current = merged.events;
      jobEventsCursor.current = merged.cursor;
      return { events: jobEventsAccum.current, hasMore: Boolean(page.next) };
    },
    enabled: !!activeJobId,
    // The live stream replaces polling while it is connected; if it cannot open or drops, polling resumes.
    refetchInterval: jobIsActive && !jobStream.connected ? 1500 : false,
    retry: false,
  });
  const followedJob = useRef("");
  const refetchJobEvents = jobEventsQuery.refetch;
  useEffect(() => {
    if (jobIsActive) { followedJob.current = activeJobId; return; }
    if (!activeJobId || followedJob.current !== activeJobId) return;
    followedJob.current = "";
    void refetchJobEvents();
  }, [activeJobId, jobIsActive, refetchJobEvents]);
  const pageEvents = jobEventsQuery.data?.events;
  const jobEvents = jobIsActive && streamedEvents.jobId === activeJobId && streamedEvents.count > 0
    ? asRecords<Record<string, unknown>>(jobEventsAccum.current)
    : Array.isArray(pageEvents)
    ? asRecords<Record<string, unknown>>(pageEvents)
    : jobEventsAccum.current;
  const resultDetail = (() => {
    if (activeJobStatus === "failed") {
      return String(activeJob?.error ?? "Failed");
    }
    if (activeJobStatus === "cancelled") {
      return "Cancelled";
    }
    // Check for degraded/fallback status from backend
    const runMetadata = selectedRun && typeof selectedRun === "object" && "metadata" in selectedRun ? (selectedRun as Record<string, any>).metadata : null;
    if (runMetadata && runMetadata.degraded === true) {
      const fallback = runMetadata.fallback ?? "fallback";
      return `Response received (degraded: ${String(fallback)})`;
    }
    return selectedRunResponse ? "Response received" : "Awaiting result";
  })();

  const runStages = [
    { label: "Task submitted", detail: activeJob ? String(activeJob.created_at ?? "Queued by backend") : selectedRun ? String(selectedRun.created_at ?? "Recorded by backend") : "No job submitted", state: activeJob || selectedRun ? "complete" : "" },
    { label: "Agent execution", detail: activeJob ? String(activeJob.current_step ?? activeJob.status ?? "Status not reported") : selectedRun ? "Completed before lifecycle tracking" : "Awaiting a task", state: ["completed"].includes(activeJobStatus) || (!activeJob && selectedRun) ? "complete" : ["running", "queued", "cancelling"].includes(activeJobStatus) ? "active" : "" },
    { label: "Result", detail: resultDetail, state: selectedRunResponse ? "complete" : "" },
    { label: "Next actions", detail: Array.isArray(selectedRun?.next_actions) ? `${selectedRun.next_actions.length} returned` : "None returned", state: Array.isArray(selectedRun?.next_actions) && selectedRun.next_actions.length ? "complete" : "" },
  ];

  

  if (view === "Access") {
    return (
      <motion.div className="page" {...pageMotion}>
        <div className="page-heading"><div><h1>Agent access</h1><p>Review permission records and pending approvals · {project}.</p></div><button className="btn sm" type="button" onClick={() => setView("Workspace")}>Workspace</button></div>
        <section className="card padded section-space" aria-labelledby="grant-agent-permission">
          <h2 id="grant-agent-permission" className="small">Grant a scoped permission</h2>
          <div className="row section-space" style={{ flexWrap: "wrap" }}>
            <label className="caption">Agent<select className="select" aria-label="Permission agent" value={permissionAgent} onChange={event => setPermissionAgent(event.target.value)} disabled={!agents.length}><option value="">Choose agent</option>{agents.map(agent => <option key={String(agent.id)} value={String(agent.id)}>{String(agent.name ?? agent.id)}</option>)}</select></label>
            <label className="caption">Permission scope<select className="select" aria-label="Permission scope" value={permissionScope} onChange={event => setPermissionScope(event.target.value)}>{["agent.run", "agent.delegate", "agent.verify", "memory.read", "memory.write", "workflow.plan"].map(scope => <option key={scope}>{scope}</option>)}</select></label>
            <button className="btn primary" type="button" disabled={!permissionAgent || grantPermissionMutation.isPending} onClick={() => grantPermissionMutation.mutate()}>{grantPermissionMutation.isPending ? "Saving…" : "Grant permission"}</button>
          </div>
          {agentQuery.isError && <p role="alert" className="caption">Agent list unavailable: {apiConnectionMessage(agentQuery.error)}</p>}
          {permissionMessage && <p role="status" className="caption section-space">{permissionMessage}</p>}
          <h3 className="small section-space">Effective permission records</h3>
          {permissionsQuery.isLoading ? <p role="status" className="caption">Loading permissions…</p> : permissionsQuery.isError ? <p role="alert">{apiConnectionMessage(permissionsQuery.error)}</p> : permissions.length ? permissions.map((permission, index) => <div className="list-row" key={String(permission.id ?? index)}><Icon icon={LockKeyhole}/><span className="flex1">{String(permission.agent_id)} · {String(permission.scope)}</span><span className="caption">{String(permission.project)} · {String(permission.granted_by)}</span></div>) : loadState(permissionsQuery) ?? <Disconnected icon={LockKeyhole} title="No permissions returned" detail="The backend returned no effective permission records for this project." />}
        </section>
        <section className="card padded section-space" aria-labelledby="agent-approval-records">
          <div className="row between"><h2 id="agent-approval-records" className="small">Approval records</h2><button className="btn sm" type="button" disabled={approvalsQuery.isFetching} onClick={() => void approvalsQuery.refetch()}>Refresh</button></div>
          {approvalsQuery.isLoading ? <p role="status" className="caption section-space">Loading approvals…</p> : approvalsQuery.isError ? <p role="alert" className="section-space">{apiConnectionMessage(approvalsQuery.error)}</p> : approvals.length ? approvals.map((approval, index) => { const payload = approval.payload && typeof approval.payload === "object" ? approval.payload as Record<string, unknown> : {}; const hasAgentTask = Boolean(payload.agent && payload.goal); return <article className="list-row" key={String(approval.id ?? index)}><Icon icon={Shield}/><span className="flex1"><strong>{String(approval.action)}</strong><span className="caption" style={{ display: "block" }}>{String(approval.reason)} · {String(approval.status)}</span>{Boolean(payload.agent || payload.goal) && <span className="caption" style={{ display: "block" }}>Requested task: {String(payload.agent ?? "agent")} · {String(payload.goal ?? "No goal recorded")}</span>}</span>{hasAgentTask && approval.status === "pending" && <button className="btn sm" type="button" onClick={() => loadApprovalTask(approval)}>Load task</button>}{hasAgentTask && approval.status === "approved" && <button className="btn sm primary" type="button" onClick={() => loadApprovalTask(approval)}>Run approved task</button>}{approval.status === "pending" && <div className="row"><button className="btn sm" type="button" disabled={resolveApprovalMutation.isPending} onClick={() => resolveApprovalMutation.mutate({ id: String(approval.id), approved: false })}>Reject</button><button className="btn sm primary" type="button" disabled={resolveApprovalMutation.isPending} onClick={() => resolveApprovalMutation.mutate({ id: String(approval.id), approved: true })}>Approve</button></div>}</article>; }) : loadState(approvalsQuery) ?? <Disconnected icon={Shield} title="No approval records" detail="Approval requests and their statuses are loaded from the backend." />}
          {approvalMessage && <p role="status" className="caption section-space">{approvalMessage}</p>}
        </section>
      </motion.div>
    );
  }

  if (view === "Directory") {
    return (
      <motion.div className="page" {...pageMotion}>
        <div className="page-heading">
          <div><h1>AI agents</h1><p>Choose a specialist for a task.</p></div>
          <div className="row"><button className="btn sm" type="button" onClick={() => setView("Access")}>Access & approvals</button><button className="btn sm" type="button" onClick={() => setView("Workspace")}>Workspace</button></div>
        </div>
        <label className="search-field">
          <Icon icon={Search} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search agents..." aria-label="Search agents" />
        </label>
        {agentQuery.isLoading ? <div className="section-space caption" role="status">Loading agents…</div> : agentQuery.isError ? <div className="section-space" role="alert">{apiConnectionMessage(agentQuery.error)}</div> : <div className="section-space agent-directory">{displayedAgents.length ? displayedAgents.map(agent => <article className="card directory-card" key={String(agent.id)}><span className="avatar blue"><Icon icon={Bot}/></span><div className="flex1"><div className="row between"><strong>{String(agent.name ?? agent.id)}</strong></div><p className="muted small" style={{ margin: '7px 0 15px' }}>{String(agent.description ?? "")}</p></div></article>) : loadState(agentQuery) ?? <Disconnected icon={Bot} title={query ? "No agents found" : "No agents available"} detail="The backend returned no agent profiles." />}</div>}
      </motion.div>
    );
  }

  return (
    <motion.div className="split-main agent-workspace-screen" {...pageMotion}>
      <header className="agent-top">
        <div className="row between">
          <div className="row" style={{ gap: 15 }}>
            <div className="square-icon"><Icon icon={Workflow} /></div>
            <div><h1 style={{ fontSize: 24 }}>{selectedRun ? String(selectedRun.goal ?? "Agent workspace") : activeJob ? String(activeJob.goal ?? "Agent workspace") : "Agent workspace"}</h1><p className="muted small">{selectedRun ? `${String(selectedRun.agent ?? "Agent")} · backend run ${String(selectedRun.id ?? "recorded")}` : activeJob ? `${String(activeJob.agent ?? "Agent")} · ${String(activeJob.status ?? "queued")} job ${String(activeJob.id ?? "recorded")}` : "Coordinate work across specialist agents."}</p></div>
          </div>
          <div className="row agent-header-actions"><button className="btn sm" type="button" onClick={() => setView("Access")}>Access & approvals</button><button className="btn sm" type="button" onClick={() => setView("Directory")}>Agent directory</button><details className="agent-run-panel" ref={runPanelRef}><summary className="btn sm primary">Run or delegate</summary>
            <form className="card padded agent-run-form" onSubmit={event => { event.preventDefault(); if (!goal.trim()) return; runMode === "run" ? runMutation.mutate() : delegateMutation.mutate(); }}>
              <div className="row section-space" role="group" aria-label="Agent execution mode"><button className={`btn sm ${runMode === "run" ? "soft" : ""}`} type="button" aria-pressed={runMode === "run"} onClick={() => setRunMode("run")}>Checked run</button><button className={`btn sm ${runMode === "delegate" ? "soft" : ""}`} type="button" aria-pressed={runMode === "delegate"} onClick={() => setRunMode("delegate")}>Delegate</button></div>
              <label className="demo-form-field">Task goal<textarea ref={goalRef} className="textarea" rows={2} value={goal} onChange={event => { setGoal(event.target.value); setRequestedApprovalId(""); setRequestedApprovalStatus(""); }} placeholder="Describe the task for an agent…" required /></label>
              <div className="row between" style={{ flexWrap: "wrap" }}>{runMode === "delegate" && <label className="caption">From <select className="select" aria-label="Delegating agent" value={fromAgentId} onChange={event => setFromAgentId(event.target.value)} disabled={!agents.length || delegateMutation.isPending}>{agents.map(agent => <option key={String(agent.id)} value={String(agent.id)}>{String(agent.name ?? agent.id)}</option>)}</select></label>}<label className="caption">{runMode === "delegate" ? "To agent" : "Agent"}<select className="select" aria-label={runMode === "delegate" ? "Target agent" : "Select agent"} value={agentId} onChange={event => { setAgentId(event.target.value); setRequestedApprovalId(""); setRequestedApprovalStatus(""); }} disabled={!agents.length || runMutation.isPending || delegateMutation.isPending}><option value="">Choose agent</option>{agents.map(agent => <option key={String(agent.id)} value={String(agent.id)}>{String(agent.name ?? agent.id)}</option>)}</select></label><div className="row">{runMode === "run" && <button className="btn" type="button" disabled={!goal.trim() || !agentId || requestApprovalMutation.isPending || runMutation.isPending || Boolean(requestedApprovalId)} onClick={() => requestApprovalMutation.mutate()}>{requestApprovalMutation.isPending ? "Requesting…" : requestedApprovalId ? "Request recorded" : "Request approval"}</button>}{runMode === "run" && requestedApprovalId && <button className="btn sm" type="button" onClick={() => { setRequestedApprovalId(""); setRequestedApprovalStatus(""); }}>Clear approval</button>}<button className="btn primary" type="submit" disabled={!goal.trim() || !agentId || runMutation.isPending || delegateMutation.isPending || (runMode === "run" && Boolean(requestedApprovalId) && requestedApprovalStatus !== "approved")}>{runMutation.isPending || delegateMutation.isPending ? "Submitting…" : runMode === "delegate" ? "Delegate task" : requestedApprovalId ? requestedApprovalStatus === "approved" ? "Run with approval" : "Approval pending" : "Run agent"}</button></div></div>
              {requestedApprovalId && <p className="caption section-space" role="status">Approval {requestedApprovalId}: {requestedApprovalStatus}. {requestedApprovalStatus === "approved" ? "This backend-approved task can now be submitted." : "Resolve it in Access & approvals before submitting."}</p>}
              {agentQuery.isError && <p className="caption" role="alert">{apiConnectionMessage(agentQuery.error)}</p>}{runError && <p className="caption" role="alert">{runError}</p>}
            </form>
          </details></div>
        </div>
        {(runMutation.isPending || delegateMutation.isPending) && <p className="caption section-space" role="status">Submitting the request to the backend…</p>}
        {activeJob && <div className="card padded section-space" role="status" aria-live="polite"><div className="row between"><div><strong>{String(activeJob.agent ?? "Agent")} · {String(activeJob.status ?? "queued")}</strong><p className="caption">{String(activeJob.current_step ?? "Waiting for backend status")}</p></div><span className="caption">{activeJob.progress == null ? "Progress unavailable" : `${String(activeJob.progress)}%`}</span></div><div className="progress section-space" aria-label="Agent job progress"><span style={{ width: `${Math.max(0, Math.min(100, Number(activeJob.progress ?? 0)))}%` }} /></div><div className="row section-space">{["queued", "running", "cancelling"].includes(activeJobStatus) && <button className="btn sm danger" type="button" disabled={jobActionMutation.isPending || activeJobStatus === "cancelling"} onClick={() => jobActionMutation.mutate({ id: String(activeJob.id), action: "cancel" })}>{activeJobStatus === "cancelling" ? "Cancelling…" : "Cancel run"}</button>}{["failed", "cancelled"].includes(activeJobStatus) && <button className="btn sm primary" type="button" disabled={jobActionMutation.isPending} onClick={() => jobActionMutation.mutate({ id: String(activeJob.id), action: "retry" })}>Retry run</button>}</div>{Boolean(activeJob.error) && <p className="caption" role="alert">{String(activeJob.error)}</p>}{jobEvents.length > 0 && <details className="agent-job-events" open={["running","queued"].includes(activeJobStatus)}><summary className="caption">Execution events · {jobEvents.length} · {jobStream.connected ? "live stream" : "backend polling"}</summary><ol aria-label="Agent job execution events" className="agent-job-event-list">{jobEvents.map((ev, i) => <li key={String(ev.id ?? i)} className="caption"><span className="agent-job-event-type">{String(ev.event_type ?? "event")}</span>{ev.step ? ` · ${String(ev.step)}` : ""}{ev.created_at ? <span className="muted"> · {String(ev.created_at)}</span> : null}</li>)}</ol></details>}</div>}
        <div className="steps-line" aria-label="Backend run record activity">{runStages.map(stage => <div className={`step ${stage.state}`} key={stage.label}><strong>{stage.label}</strong><span>{stage.detail}</span></div>)}</div>
        <div className="agent-mobile-tabs" role="tablist" aria-label="Agent panels" onKeyDown={handleTabListKeyDown}>
          {panes.map((pane) => <button className={`btn sm ${mobilePane === pane ? "soft" : ""}`} type="button" role="tab" aria-selected={mobilePane === pane} tabIndex={tabIndex(mobilePane === pane)} key={pane} onClick={() => setMobilePane(pane)}>{pane}</button>)}
        </div>
      </header>
      {/* Actual backend run records are rendered in the workspace below. */}
      <div className="agent-board">
        {panes.slice(0, 3).map((pane) => (
          <section className={`agent-lane ${mobilePane === pane ? "mobile-selected" : ""}`} key={pane}>
            <header className="lane-head"><div className="row"><span className="avatar blue"><Icon icon={Bot} /></span><div className="flex1"><h3>{pane}</h3><p className="caption">{agentQuery.isLoading ? "Loading backend profiles" : agentQuery.isError ? "Unavailable" : `${laneProfiles(pane).length} matching profiles`}</p></div><Icon icon={MoreHorizontal} /></div></header>
            <div className="lane-body">{agentQuery.isError ? <Disconnected icon={Bot} title="Agent service unavailable" offline detail={apiConnectionMessage(agentQuery.error)} /> : agentQuery.isLoading ? <div className="caption" role="status">Loading agent profiles…</div> : laneProfiles(pane).length ? laneProfiles(pane).map(agent => <button className="list-row agent-profile-row" type="button" key={String(agent.id)} aria-pressed={agentId === String(agent.id ?? "")} onClick={() => { setAgentId(String(agent.id ?? "")); setGoal(current => current || String(selectedRun?.goal ?? "")); if (runPanelRef.current) runPanelRef.current.open = true; requestAnimationFrame(() => goalRef.current?.focus()); }} title="Select this backend agent in Run or delegate"><span className="avatar blue"><Icon icon={Bot}/></span><span className="flex1"><strong>{String(agent.name ?? agent.id)}</strong><small className="caption">{String(agent.description ?? "")}</small></span><span className="caption">{agentId === String(agent.id ?? "") ? "Selected" : "Select"}</span></button>) : <div className="empty agent-lane-empty" role="status"><Icon icon={Bot} size="lg"/><h3>No {pane.toLowerCase()} profiles</h3><p>Matching roles from the backend agent directory appear here.</p></div>}
              {selectedRun && (selectedRunAgent === pane.toLowerCase() || laneProfiles(pane).some(agent => String(agent.id ?? "").toLowerCase() === selectedRunAgent)) && (() => {
                const runMeta = typeof selectedRun === "object" && "metadata" in selectedRun ? (selectedRun as Record<string, any>).metadata : null;
                const isDegraded = runMeta?.degraded === true;
                return <article className="lane-message"><div className="row"><span className="avatar blue"><Icon icon={Bot}/></span><strong>{String(selectedRun.agent ?? "Agent")}</strong><span className="caption">Backend run{isDegraded ? " (degraded)" : ""}</span></div>{selectedRunResponse ? <p>{selectedRunResponse}</p> : <p className="caption">The selected run record contains no response text.</p>}{isDegraded && <div className="lane-note"><strong>Status</strong><p className="small">This response was generated using {String(runMeta?.fallback ?? "a fallback strategy")}.</p></div>}{Array.isArray(selectedRun.next_actions) && selectedRun.next_actions.length > 0 && <div className="lane-note"><h3>Next actions from backend</h3>{selectedRun.next_actions.slice(0, 4).map((action, index) => <p key={`${String(action)}-${index}`}>• {String(action)}</p>)}</div>}</article>;
              })()}
              {!(selectedRun && (selectedRunAgent === pane.toLowerCase() || laneProfiles(pane).some(agent => String(agent.id ?? "").toLowerCase() === selectedRunAgent))) && !agentQuery.isError && !agentQuery.isLoading && <div className="lane-activity-empty" role="status"><strong>No activity recorded</strong><p>{selectedRun ? "The selected run has no output for this specialist." : "Backend run messages appear here when recorded."}</p></div>}
            </div>
          </section>
        ))}
        <aside className={`agent-context ${mobilePane === "Tasks" ? "mobile-selected" : ""}`}>
          <div className="section-head"><div><h3>Tasks</h3><span className="caption">{runMutation.isPending || delegateMutation.isPending ? "Submitting request" : runQuery.isLoading ? "Loading run history" : runQuery.isError ? "Run history unavailable" : `${runs.length} backend runs`}</span></div><button className="btn sm" type="button" title={"Refresh authorized project run history."} disabled={runQuery.isFetching} onClick={() => void runQuery.refetch().then(result => setRunNotice(result.isError ? apiConnectionMessage(result.error) : asRecords(result.data?.runs).length ? "Run history refreshed." : "Run history checked. No runs recorded yet."))}>Refresh</button></div>
          {runNotice && <p className="caption" role="status">{runNotice}</p>}
          {runMutation.data?.run && <div className="card padded section-space"><div className="row between"><strong>Latest checked run</strong><span className="caption">{String(runMutation.data.run.status ?? "Returned by backend")}</span></div><p className="small section-space" style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{String(runMutation.data.run.response ?? runMutation.data.run.result ?? runMutation.data.run.message ?? "The backend returned no response text.")}</p>{runMutation.data.verification && <p className="caption">Verification: {String(runMutation.data.verification.status ?? "returned")}{Array.isArray(runMutation.data.verification.findings) ? ` · ${(runMutation.data.verification.findings as unknown[]).map(String).join("; ")}` : ""}</p>}{runMutation.data.run.id != null && <p className="caption">Run ID {String(runMutation.data.run.id)}</p>}</div>}
          {delegateMutation.data && (() => { const result = delegateMutation.data.result && typeof delegateMutation.data.result === "object" ? delegateMutation.data.result as Record<string, unknown> : {}; const delegatedRun = result.run && typeof result.run === "object" ? result.run as Record<string, unknown> : result; const verification = result.verification && typeof result.verification === "object" ? result.verification as Record<string, unknown> : null; return <div className="card padded section-space"><div className="row between"><strong>Delegation result</strong><span className="caption">{String(delegateMutation.data.id ?? "Returned by backend")}</span></div><p className="small section-space" style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{String(delegatedRun.response ?? delegatedRun.message ?? "The backend returned no response text.")}</p>{verification && <p className="caption">Verification: {String(verification.status ?? "returned")}{Array.isArray(verification.findings) ? ` · ${(verification.findings as unknown[]).map(String).join("; ")}` : ""}</p>}</div>; })()}
          {jobs.length > 0 && <details className="agent-run-history" open><summary>Execution jobs · {jobs.length}</summary>{jobs.slice(0, 12).map(job => <button className="list-row" type="button" aria-pressed={String(activeJob?.id ?? "") === String(job.id ?? "")} key={String(job.id)} onClick={() => { setSelectedRunId(""); setSelectedJobId(String(job.id ?? "")); }}><Icon icon={Clock3}/><span className="flex1">{String(job.goal ?? "Agent task")}</span><span className="caption">{String(job.status ?? "queued")} · {job.progress == null ? "—" : `${String(job.progress)}%`}</span></button>)}</details>}
          {selectedRun && <section className="agent-selected-task"><h4>Selected task</h4><p>{String(selectedRun.goal ?? "Goal not reported")}</p><span className="caption">{String(selectedRun.status ?? "Backend run record")}{selectedRun.created_at ? ` · ${String(selectedRun.created_at)}` : ""}</span>{typeof selectedRun.confidence === "number" && Number.isFinite(selectedRun.confidence) && <div className="settings-line"><span className="flex1">Confidence</span><strong>{String(selectedRun.confidence)}</strong></div>}</section>}
          {Array.isArray(selectedRun?.next_actions) && selectedRun.next_actions.length > 0 && <section className="task-list"><h4>Next actions returned</h4>{selectedRun.next_actions.slice(0, 8).map((action, index) => <div className="agent-task-item" key={`${String(action)}-${index}`}><span className="task-number">{index + 1}</span><span>{String(action)}</span></div>)}</section>}
          {runQuery.isLoading ? <div className="caption" role="status">Loading {"backend"} run history…</div> : runQuery.isError ? <div className="caption" role="alert">{runQuery.error instanceof ApiError && runQuery.error.status === 403 ? "Run history needs the explicit agents:read scope. Ask your administrator to issue a least-privilege token with that scope; existing sessions and tokens are not changed automatically." : apiConnectionMessage(runQuery.error)}</div> : runs.length ? <details className="agent-run-history"><summary>Run history · {runs.length}</summary>{runs.slice(0, showAllRuns ? runs.length : 8).map((run, index) => <button className="list-row" type="button" aria-pressed={String(selectedRun?.id ?? "") === String(run.id ?? "")} key={String(run.id ?? index)} onClick={() => { setSelectedJobId(""); setSelectedRunId(String(run.id ?? "")); }}><Icon icon={FileClock}/><span className="flex1">{String(run.goal ?? run.task ?? run.agent ?? "Agent run")}</span><span className="caption">{String(run.status ?? "Recorded")}</span></button>)}{runs.length > 8 && <button className="btn sm section-space" type="button" onClick={() => setShowAllRuns(value => !value)}>{showAllRuns ? "Show recent only" : `Show all ${runs.length} returned runs`}</button>}</details> : loadState(runQuery) ?? <div className="empty agent-task-empty" role="status"><Icon icon={FileClock} size="lg"/><h3>No tasks yet</h3><p>No agent runs are recorded for this project.</p></div>}
          <section className="task-list" aria-label="Shared context"><h4>Shared context</h4>{selectedRun && Array.isArray(selectedRun.context_used) && selectedRun.context_used.length > 0 ? selectedRun.context_used.slice(0, 8).map((context, index) => <div className="agent-task-item" key={`${String(context)}-${index}`}><Icon icon={Database}/><span>{String(context)}</span></div>) : <p className="caption">{selectedRun ? "No context references were returned by the backend for this run." : "Context references appear after a backend run is recorded."}</p>}</section>
        </aside>
      </div>
    </motion.div>
  );
}





