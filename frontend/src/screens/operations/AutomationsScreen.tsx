import { loadState } from '../../components/loadState';
import { useRef, useState, type Dispatch, type SetStateAction, type FormEvent } from 'react';
import { useQueryClient, useQuery, useMutation } from '@tanstack/react-query';
import { enc, apiGet, apiPost, apiConnectionMessage, apiPut, apiDelete } from '../../api/client';
import { asRecords } from '../../api/records';
import { Check, FileClock, Plus, Search, Workflow, Clock3, MoreHorizontal, CalendarDays, Info } from 'lucide-react';
import { motion } from 'motion/react';
import { pageMotion, Icon, Tabs, Disconnected, automationTabs, automationActionFields, initialAutomationStep, automationIcons, stepFieldText, normalizeStepDrafts, stepResultRows, activeProject } from './shared';
import { useEventStream } from '../../api/useEventStream';
import { mergeEventPage } from '../../api/eventPages';

export function AutomationsScreen() {
  const project = activeProject();
  const [tab, setTab] = useState("Overview");
  const [query, setQuery] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const selectedIdRef = useRef(selectedId);
  selectedIdRef.current = selectedId;
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [editName, setEditName] = useState("");
  const [editDescription, setEditDescription] = useState("");
  const [triggerType, setTriggerType] = useState("manual");
  const [intervalSeconds, setIntervalSeconds] = useState("3600");
  const [eventName, setEventName] = useState("");
  const [editSteps, setEditSteps] = useState<Record<string, unknown>[]>([initialAutomationStep()]);
  const [createSteps, setCreateSteps] = useState<Record<string, unknown>[]>([initialAutomationStep()]);
  const [allowNetworkConsent, setAllowNetworkConsent] = useState(false);
  const [expandedRunId, setExpandedRunId] = useState("");
  const [pendingWorkflowId, setPendingWorkflowId] = useState("");
  const [automationError, setAutomationError] = useState("");
  const [latestRun, setLatestRun] = useState<Record<string, unknown> | null>(null);
  
  const [automationMenuOpen, setAutomationMenuOpen] = useState(false);
  const queryClient = useQueryClient();
  const workflowListQueryKey = ["workflows", project] as const;
  const workflowRunsQueryKey = ["workflow-runs", project] as const;
  const refreshWorkflowList = () => queryClient.invalidateQueries({ queryKey: workflowListQueryKey });
  const refreshWorkflowRuns = () => queryClient.invalidateQueries({ queryKey: workflowRunsQueryKey });
  const workflowsQuery = useQuery({ queryKey: workflowListQueryKey, queryFn: ({ signal }) => apiGet<{ workflows?: unknown[] }>(`/api/workflows?project=${enc(project)}&limit=100`, signal), retry: false });
  const workflowRunsQuery = useQuery({ queryKey: workflowRunsQueryKey, queryFn: ({ signal }) => apiGet<{ runs?: unknown[] }>(`/api/workflow-runs?project=${enc(project)}&limit=100`, signal), retry: false, refetchInterval: pendingWorkflowId ? 750 : false });
  const builderQuery = useQuery({ queryKey: ["workflow-builder-schema"], queryFn: ({ signal }) => apiGet<{ actions?: Record<string, { label?: string; category?: string; requires_network?: boolean }> }>("/api/workflows/builder", signal), retry: false });
  const workflows = asRecords<Record<string, unknown>>(workflowsQuery.data?.workflows);
  const runs = asRecords<Record<string, unknown>>(workflowRunsQuery.data?.runs);
  const pendingRun = runs.find(run => String(run.workflow_id ?? "") === pendingWorkflowId && String(run.status ?? "") === "running") ?? null;
  const eventRunId = pendingRun ? String(pendingRun.id ?? "") : expandedRunId;
  const eventRunStatus = runs.find(run => String(run.id ?? "") === eventRunId)?.status;
  const eventState = useRef<{ runId: string; cursor: string; events: Record<string, unknown>[] }>({ runId: "", cursor: "", events: [] });
  if (eventState.current.runId !== eventRunId) eventState.current = { runId: eventRunId, cursor: "", events: [] };
  const runIsRunning = String(eventRunStatus ?? "") === "running" || Boolean(pendingRun);
  // Events arrive over a live stream while the run is going; this counter re-renders for each one.
  const [streamedRunEvents, setStreamedRunEvents] = useState({ runId: "", count: 0 });
  const runStream = useEventStream({
    path: eventRunId ? `/api/workflows/runs/${enc(eventRunId)}/events/stream?project=${enc(project)}` : "",
    active: runIsRunning,
    getCursor: () => eventState.current.cursor,
    onEvent: event => {
      const id = String(event.id ?? "");
      if (!id || eventState.current.events.some(item => String(item.id ?? "") === id)) return;
      eventState.current.events = [...eventState.current.events, event];
      eventState.current.cursor = id;
      setStreamedRunEvents(current => ({ runId: eventRunId, count: current.runId === eventRunId ? current.count + 1 : 1 }));
    },
    onEnd: () => { void queryClient.invalidateQueries({ queryKey: workflowRunsQueryKey }); },
  });
  const workflowRunEventsQuery = useQuery({
    // The cursor is read inside queryFn; keeping it out of the key means a streamed event does not trigger a refetch.
    queryKey: ["workflow-run-events", project, eventRunId],
    queryFn: async ({ signal }) => {
      const state = eventState.current;
      const cursor = state.cursor;
      const after = cursor ? `&after=${enc(cursor)}` : "";
      const page = await apiGet<{ events?: unknown[]; cursor?: string; next?: string; has_more?: boolean }>(
        `/api/workflows/runs/${enc(eventRunId)}/events?project=${enc(project)}&limit=100${after}`, signal,
      );
      if (signal.aborted || state !== eventState.current) return { events: [], hasMore: false };
      const merged = mergeEventPage(state.events, asRecords<Record<string, unknown>>(page.events), cursor);
      state.events = merged.events;
      state.cursor = merged.cursor;
      return { events: state.events, hasMore: Boolean(page.has_more ?? page.next) };
    },
    enabled: Boolean(eventRunId),
    retry: false,
    // The live stream replaces polling while it is connected; if it cannot open or drops, polling resumes.
    refetchInterval: query => (String(eventRunStatus ?? "") === "running" && !runStream.connected) || query.state.data?.hasMore ? 750 : false,
  });
  const filteredWorkflows = workflows.filter(workflow => !query || `${workflow.name ?? ""} ${workflow.description ?? ""}`.toLowerCase().includes(query.toLowerCase()));
  const selected = workflows.find(workflow => String(workflow.id) === selectedId) ?? null;
  const latestRunIsPreview = Boolean(latestRun && (latestRun.dry_run === true || (latestRun.result !== null && typeof latestRun.result === "object" && (latestRun.result as Record<string, unknown>).dry_run === true)));
  const liveOverviewRun = latestRun ?? runs.find(run => !selected || String(run.workflow_id ?? "") === String(selected.id));
  const allowedActions = Object.entries(builderQuery.data?.actions ?? {}).filter(([action]) => Boolean(automationActionFields[action]));
  const createStepPayload = () => normalizeStepDrafts(createSteps);
  // Saved steps may carry settings the editor has no field for (for example an
  // "if" condition); keep them so saving does not delete them.
  const editStepPayload = () => normalizeStepDrafts(editSteps).map((step, index) => {
    const editable = new Set((automationActionFields[String(step.action)] ?? []).map(field => field.key));
    return { ...Object.fromEntries(Object.entries(editSteps[index]).filter(([key]) => !editable.has(key))), ...step };
  });
  const changeStep = (setter: Dispatch<SetStateAction<Record<string, unknown>[]>>, index: number, key: string, value: string) => setter(previous => previous.map((step, position) => position === index ? { ...step, [key]: value } : step));
  const renderStepEditor = (steps: Record<string, unknown>[], setter: Dispatch<SetStateAction<Record<string, unknown>[]>>, prefix: string) => (
    <div className="section-space">
      <div className="row between"><strong>Workflow steps</strong><button className="btn sm" type="button" onClick={() => setter(previous => [...previous, initialAutomationStep()])}>Add step</button></div>
      {steps.map((step, index) => {
        const action = String(step.action ?? "");
        const fields = automationActionFields[action] ?? [];
        return <fieldset className="card padded section-space" key={`${prefix}-${index}`}><legend className="caption">Step {index + 1}</legend><div className="row between"><label className="demo-form-field flex1">Action<select className="select" aria-label={`${prefix} step ${index + 1} action`} value={action} onChange={event => setter(previous => previous.map((item, position) => position === index ? { action: event.target.value } : item))}><option value="">Select action</option>{allowedActions.map(([key, metadata]) => <option value={key} key={key}>{metadata.label ?? key}{metadata.requires_network ? " · network" : ""}</option>)}</select></label><button className="btn danger sm" type="button" aria-label={`Remove ${prefix} step ${index + 1}`} disabled={steps.length === 1} onClick={() => setter(previous => previous.filter((_, position) => position !== index))}>Remove</button></div>{fields.map(field => <label className="demo-form-field" key={field.key}>{field.label}{field.multiline ? <textarea className="textarea" rows={field.key === "content" || field.key === "message" ? 3 : 2} aria-label={`${prefix} step ${index + 1} ${field.label}`} value={stepFieldText(step[field.key])} onChange={event => changeStep(setter, index, field.key, event.target.value)} /> : <input className="input" type={field.type ?? "text"} aria-label={`${prefix} step ${index + 1} ${field.label}`} value={stepFieldText(step[field.key])} onChange={event => changeStep(setter, index, field.key, event.target.value)} />}</label>)}{builderQuery.data?.actions?.[action]?.requires_network && <p className="caption">This step needs network access. A live run keeps network disabled unless you explicitly consent at run time.</p>}</fieldset>;
      })}
    </div>
  );
  const createMutation = useMutation({
    mutationFn: async () => {
      const payload = { name: name.trim(), description: description.trim(), project, trigger_type: "manual", trigger: {}, steps: createStepPayload(), enabled: true };
      return apiPost<{ workflow?: Record<string, unknown> }>("/api/workflows", payload);
    },
    onSuccess: async result => { setCreating(false); setName(""); setDescription(""); setCreateSteps([initialAutomationStep()]); setAutomationError(""); if (result.workflow?.id) selectWorkflow(result.workflow); await refreshWorkflowList(); },
    onError: error => setAutomationError(apiConnectionMessage(error)),
  });
  const updateMutation = useMutation({
    mutationFn: async ({ id, patch }: { id: string; patch: Record<string, unknown> }) => {
      return apiPut<{ workflow?: Record<string, unknown> }>(`/api/workflows/${enc(id)}`, patch);
    },
    onSuccess: async (result, { id, patch }) => {
      if (result.workflow && id === selectedId && "name" in patch) {
        setEditName(String(result.workflow.name ?? ""));
        setEditDescription(String(result.workflow.description ?? ""));
      }
      setAutomationError("");
      await refreshWorkflowList();
    },
    onError: error => setAutomationError(apiConnectionMessage(error)),
  });
  const deleteMutation = useMutation({
    mutationFn: async (id: string) => {
      return apiDelete(`/api/workflows/${enc(id)}`);
    },
    onSuccess: async (_result, deletedId) => {
      if (selectedIdRef.current === deletedId) {
        selectedIdRef.current = ""; setSelectedId(""); setLatestRun(null); setPendingWorkflowId(""); setAutomationError("");
      }
      await refreshWorkflowList();
    },
    onError: error => setAutomationError(apiConnectionMessage(error)),
  });
  const selectWorkflow = (workflow: Record<string, unknown>) => {
    selectedIdRef.current = String(workflow.id); setSelectedId(selectedIdRef.current);
    setLatestRun(null); setPendingWorkflowId(""); setAutomationError("");
    setEditName(String(workflow.name ?? ""));
    setEditDescription(String(workflow.description ?? ""));
    setTriggerType(String(workflow.trigger_type ?? "manual"));
    const trigger = workflow.trigger && typeof workflow.trigger === "object" ? workflow.trigger as Record<string, unknown> : {};
    const config = trigger.config && typeof trigger.config === "object" ? trigger.config as Record<string, unknown> : {};
    setIntervalSeconds(String(config.interval_seconds ?? 3600));
    setEventName(String(config.event_name ?? ""));
    setEditSteps(asRecords<Record<string, unknown>>(workflow.steps).map(step => ({ ...step })));
    setAllowNetworkConsent(false);
  };
  const saveWorkflow = (event: FormEvent) => {
    event.preventDefault();
    if (!selected || !editName.trim()) return;
    const interval = Number(intervalSeconds);
    if (triggerType === "scheduled" && (!Number.isInteger(interval) || interval < 60)) {
      setAutomationError("Scheduled interval must be at least 60 seconds.");
      return;
    }
    if (triggerType === "event" && !eventName.trim()) {
      setAutomationError("Enter the event name that should trigger this workflow.");
      return;
    }
    let steps: Record<string, unknown>[];
    try { steps = editStepPayload(); } catch (error) { setAutomationError(apiConnectionMessage(error)); return; }
    updateMutation.mutate({ id: String(selected.id), patch: {
      name: editName.trim(), description: editDescription.trim(), trigger_type: triggerType,
      trigger: triggerType === "scheduled" ? { interval_seconds: interval } : triggerType === "event" ? { event_name: eventName.trim() } : {},
      steps,
    } });
  };
  const runMutation = useMutation({
    mutationFn: async ({ id, dryRun, allowNetwork = false }: { id: string; dryRun: boolean; allowNetwork?: boolean }) => {
      return apiPost<{ run?: Record<string, unknown> }>(`/api/workflows/${enc(id)}/run`, { allow_network: !dryRun && allowNetwork, dry_run: dryRun });
    },
    onSuccess: async (result, variables) => {
      const run = result.run ?? result as Record<string, unknown>;
      if (selectedIdRef.current === variables.id) {
        setLatestRun(run); setPendingWorkflowId(""); setExpandedRunId(String(run.id ?? "")); setAllowNetworkConsent(false);
      }
      await refreshWorkflowRuns();
    },
    onError: (error, variables) => {
      if (selectedIdRef.current !== variables.id) return;
      setPendingWorkflowId(""); setAutomationError(apiConnectionMessage(error));
    },
  });
  const renderRunEvents = () => {
    if (workflowRunEventsQuery.isLoading) return <p className="caption" role="status">Loading recorded execution events…</p>;
    if (workflowRunEventsQuery.isError) return <p className="caption" role="alert">{apiConnectionMessage(workflowRunEventsQuery.error)}</p>;
    const events = streamedRunEvents.runId === eventRunId && streamedRunEvents.count > 0 ? eventState.current.events : workflowRunEventsQuery.data?.events ?? [];
    if (!events.length) return <p className="caption">No execution events were recorded for this run.</p>;
    return <div aria-label="Recorded execution events">{events.map((item, index) => { const data = item.data && typeof item.data === "object" ? item.data as Record<string, unknown> : {}; const step = Number(data.step_index); const label = String(data.action ?? item.event_type ?? "Workflow event").replaceAll("_", " "); return <article className="list-row" key={String(item.id ?? index)}><span className="flex1"><strong>{label}</strong>{Number.isInteger(step) && step > 0 && <span className="caption"> · Step {step}</span>}<span className="caption" style={{ display: "block" }}>{String(item.event_type ?? "event")} · {String(item.timestamp ?? "")}</span>{typeof data.error === "string" && data.error.length > 0 && <span className="caption" role="alert">{data.error}</span>}</span><span className="caption">{String(item.status ?? "recorded")}</span></article>; })}</div>;
  };
  const renderStepResults = (steps: ReturnType<typeof stepResultRows>, keyPrefix: string) => steps.map((step, index) => <article className="list-row" key={`${keyPrefix}-${index}`}><span className="flex1">{String(step.action ?? `Step ${index + 1}`)}</span><span className="caption">{String(step.status ?? "returned")}</span>{Boolean(step.error) && <span className="caption" role="alert">{String(step.error)}</span>}</article>);
  const renderRunHistory = () => {
    if (workflowRunsQuery.isLoading) return <div className="caption" role="status">Loading run history…</div>;
    if (workflowRunsQuery.isError) return <div role="alert">{apiConnectionMessage(workflowRunsQuery.error)}</div>;
    
    const matchingRuns = runs.filter(run => !selected || run.workflow_id === selected.id);
    if (!matchingRuns.length) return loadState(workflowRunsQuery) ?? <Disconnected icon={FileClock} title="No run history" detail="The backend returned no workflow runs."/>;
    return matchingRuns.map((run, index) => {
      const runId = String(run.id ?? index);
      const result = run.result && typeof run.result === "object" ? run.result : {};
      const steps = stepResultRows(result);
      return <article className="card padded section-space" key={runId}><button className="row between" type="button" aria-expanded={expandedRunId === runId} onClick={() => setExpandedRunId(value => value === runId ? "" : runId)} style={{ width: "100%", textAlign: "left" }}><span><strong>{String(run.workflow_id ?? "Workflow run")}</strong><span className="caption" style={{ display: "block" }}>{String(run.created_at ?? "")}</span></span><span className="caption">{String(run.status ?? "recorded")}</span></button>{expandedRunId === runId && <div className="section-space"><strong className="small">Execution events</strong>{renderRunEvents()}{steps.length ? <div className="section-space">{renderStepResults(steps, runId)}</div> : <p className="caption">No step details were included in this backend run record.</p>}</div>}</article>;
    });
  };
  return (
    <motion.div className="automations-shell" {...pageMotion}>
      <section className="automation-list">
        <div className="row between" style={{ marginBottom: 15 }}>
          <div><h1 style={{ fontSize: 24 }}>Automations</h1><p className="muted small">Scheduled work, clearly monitored</p></div>
          <button className="btn primary" type="button" onClick={() => { setCreating(value => !value); setAutomationError(""); }}>{creating ? "Close" : <><Plus className="icon sm"/> New</>}</button>
        </div>
        <label className="search-field"><Icon icon={Search} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search automations..." aria-label="Search automations" /></label>
        
        {creating && <form className="card padded section-space" onSubmit={event => { event.preventDefault(); if (name.trim() && allowedActions.length && !builderQuery.isError) createMutation.mutate(); }}><strong>New automation</strong><label className="demo-form-field">Name<input className="input" value={name} onChange={event => setName(event.target.value)} required maxLength={120} /></label><label className="demo-form-field">Description<textarea className="textarea" rows={2} value={description} onChange={event => setDescription(event.target.value)} /></label>{builderQuery.isLoading ? <p className="caption" role="status">Loading supported workflow actions…</p> : builderQuery.isError ? <p className="caption" role="alert">Builder schema unavailable: {apiConnectionMessage(builderQuery.error)}</p> : allowedActions.length ? renderStepEditor(createSteps, setCreateSteps, "New") : <p className="caption" role="alert">No supported workflow step types are available.</p>}<p className="caption">{"Steps are validated by the backend. Creation saves the definition; it does not execute it."}</p><button className="btn primary" type="submit" disabled={!name.trim() || !allowedActions.length || createMutation.isPending}>{createMutation.isPending ? "Saving…" : "Save automation"}</button></form>}
        {automationError && <div className="card padded small section-space" role="alert">{automationError}</div>}
        <div className="section-space">{workflowsQuery.isLoading ? <div className="caption" role="status">Loading automations…</div> : workflowsQuery.isError ? <Disconnected icon={Workflow} title="Automation service unavailable" offline detail={apiConnectionMessage(workflowsQuery.error)} /> : filteredWorkflows.length ? filteredWorkflows.map(workflow => { const id = String(workflow.id ?? ""); const IconComponent = automationIcons[String(workflow.icon ?? "")] ?? Workflow; const schedule = String(workflow.schedule ?? (workflow.trigger_type === "scheduled" ? "Scheduled interval" : workflow.trigger_type === "event" ? "Event triggered" : "Manual run")); const next = String(workflow.next ?? (workflow.enabled === false ? "Paused" : "Ready when requested")); return <div key={id} role="button" tabIndex={0} aria-current={selectedId === id ? "true" : undefined} onKeyDown={event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); selectWorkflow(workflow); } }} onClick={() => selectWorkflow(workflow)} className={`automation-record ${selectedId === id ? "active" : ""}`}><span className="square-icon blue"><IconComponent size={17}/></span><div className="flex1"><div className="row between"><h3>{String(workflow.name ?? workflow.id)}</h3><input type="checkbox" className="toggle" checked={workflow.enabled !== false} aria-label={`Toggle ${String(workflow.name ?? "automation")}`} onClick={event => event.stopPropagation()} onChange={event => updateMutation.mutate({ id, patch: { enabled: event.currentTarget.checked } })}/></div><p className="small muted" style={{ margin: "5px 0" }}>{String(workflow.description ?? "")}</p><div className="row between caption"><Clock3 className="icon sm"/>{schedule}</div><p className="caption">Next: {next}</p></div></div>; }) : loadState(workflowsQuery) ?? <Disconnected icon={Workflow} title={query ? "No matching automations" : "No automations"} detail="The backend returned no workflows for this project." />}</div>
      </section>
      <section className="automation-detail">
        <div className="row between automation-detail-heading" style={{ position: "relative" }}><div className="row align-start">{selected && <span className="square-icon blue"><Icon icon={automationIcons[String(selected.icon ?? "")] ?? Workflow}/></span>}<div>{selected ? <><h2 style={{ fontSize: 21, fontWeight: 700 }}>{String(selected.name ?? selected.id)}</h2><p className="muted small">{String(selected.description ?? "")}</p><div style={{ marginTop: 6 }}><span className={`tag ${selected.enabled === false ? "orange" : "green"}`}>{selected.enabled === false ? "Paused" : "Enabled"}</span></div></> : <><h2 style={{ fontSize: 21 }}>Automation details</h2><p className="muted small">Select an automation to inspect its configuration and run history.</p></>}</div></div>{selected && <div className="row"><button className="btn sm automation-back" type="button" onClick={() => { selectedIdRef.current = ""; setSelectedId(""); setLatestRun(null); setPendingWorkflowId(""); }}>← Back</button><button className="icon-button" type="button" aria-label="Automation options" aria-expanded={automationMenuOpen} onClick={() => setAutomationMenuOpen(value => !value)}><MoreHorizontal size={18}/></button>{automationMenuOpen && <div className="card" style={{ position: "absolute", top: 36, right: 0, zIndex: 5, display: "grid", gap: 6, padding: 10 }}><button className="btn sm" type="button" disabled={updateMutation.isPending} onClick={() => { updateMutation.mutate({ id: String(selected.id), patch: { enabled: selected.enabled === false } }); setAutomationMenuOpen(false); }}>{selected.enabled === false ? "Enable automation" : "Pause automation"}</button><button className="btn danger sm" type="button" disabled={deleteMutation.isPending} onClick={() => { setAutomationMenuOpen(false); if (window.confirm(`Delete “${String(selected.name ?? selected.id)}”? This cannot be undone.`)) deleteMutation.mutate(String(selected.id)); }}>Delete automation</button></div>}</div>}</div>
        <div className="section-space"><Tabs items={automationTabs} selected={tab} onSelect={setTab} /></div>
        
        {selected && tab === "Configuration" && <form className="card padded section-space" onSubmit={saveWorkflow}><label className="demo-form-field">Name<input className="input" value={editName} onChange={event => setEditName(event.target.value)} required maxLength={120}/></label><label className="demo-form-field">Description<textarea className="textarea" rows={3} value={editDescription} onChange={event => setEditDescription(event.target.value)}/></label><label className="demo-form-field">Trigger<select className="select" value={triggerType} onChange={event => setTriggerType(event.target.value)}><option value="manual">Manual</option><option value="scheduled">Scheduled interval</option><option value="event">Event</option></select></label>{triggerType === "scheduled" && <label className="demo-form-field">Run every (seconds)<input className="input" type="number" min="60" step="1" value={intervalSeconds} onChange={event => setIntervalSeconds(event.target.value)} required/><span className="caption">{"The backend scheduler stores this interval; it does not guarantee an exact start time."}</span></label>}{triggerType === "event" && <label className="demo-form-field">Event name<input className="input" value={eventName} onChange={event => setEventName(event.target.value)} required maxLength={120} placeholder="e.g. document.created"/><span className="caption">{"The workflow runs when the backend receives this event name."}</span></label>}{builderQuery.isError ? <p className="caption" role="alert">Builder schema unavailable: {apiConnectionMessage(builderQuery.error)}</p> : renderStepEditor(editSteps, setEditSteps, "Edit")}<div className="row between"><span className="caption">{"Saving changes the backend definition. No workflow runs until requested."}</span><button className="btn primary" type="submit" disabled={!editName.trim() || updateMutation.isPending || builderQuery.isLoading}>{updateMutation.isPending ? "Saving…" : "Save configuration"}</button></div></form>}
        {selected && tab === "Overview" && <><div className="metric-strip"><div><Clock3 className="icon sm"/><strong>Schedule</strong><p className="muted small">{String(selected.schedule ?? (selected.trigger_type === "scheduled" ? "Scheduled interval" : "Manual run"))}</p></div><div>{String(liveOverviewRun?.status ?? "").toLowerCase() === "completed" ? <Check className="icon sm"/> : <FileClock className="icon sm"/>}<strong>Last run</strong><p className="muted small">{liveOverviewRun ? String(liveOverviewRun.status ?? "Status unavailable") : workflowRunsQuery.isSuccess ? "No runs reported" : workflowRunsQuery.isError ? "Unavailable" : "Loading…"}</p></div><div><CalendarDays className="icon sm"/><strong>Next run</strong><p className="muted small">{String(selected.next ?? (selected.enabled === false ? "Paused" : "When requested"))}</p></div></div><div className="card padded"><h3>Instructions</h3><p className="muted small" style={{ marginTop: 9 }}>{String(selected.instruction || selected.description || "No instructions have been configured.")}</p><div className="row" style={{ marginTop: 13, flexWrap: "wrap" }}>{asRecords(selected.steps).map((step, index) => { const action = String(step.action ?? ""); return <span className="tag" key={`${index}-${action}`}>{builderQuery.data?.actions?.[action]?.label ?? action}</span>; })}</div></div><div className="card padded section-space row between"><div><h3>Test run</h3><p className="caption">Preview the running animation and status layout.</p></div><button className="btn sm primary" type="button" disabled={runMutation.isPending || selected.enabled === false} onClick={() => { setAutomationError(""); setPendingWorkflowId(String(selected.id)); runMutation.mutate({ id: String(selected.id), dryRun: true }); }}>{runMutation.isPending ? "Requesting preview…" : "Preview run"}</button></div>{pendingWorkflowId && <div className="card padded section-space" role="status"><div className="row between"><strong>{pendingRun ? `Workflow ${String(pendingRun.status)}` : "Starting workflow run"}</strong><span className="caption">{String(pendingRun?.id ?? "Waiting for backend run record")}</span></div>{pendingRun && <div className="section-space"><strong className="small">Recorded execution events · backend polling</strong>{renderRunEvents()}</div>}</div>}</>}
        {selected && tab === "Settings" && <div className="card padded section-space"><h3>Schedule and status</h3><div className="settings-line"><span className="flex1">Automation</span><strong>{String(selected.enabled === false ? "Disabled" : "Enabled")}</strong></div><div className="settings-line"><span className="flex1">Trigger</span><strong>{String(selected.trigger_type ?? "manual")}</strong></div>{Boolean(selected.trigger && typeof selected.trigger === "object" && (selected.trigger as Record<string, unknown>).next_run_at) && <div className="settings-line"><span className="flex1">Next scheduled run</span><strong>{new Date(String((selected.trigger as Record<string, unknown>).next_run_at)).toLocaleString()}</strong></div>}<p className="caption section-space">Change schedule details in Configuration. Disable an automation to prevent scheduled execution.</p></div>}
        {latestRun && <div className="card padded section-space" role="status"><div className="row between"><strong>{latestRunIsPreview ? "Preview result" : "Run result"}</strong><span className="caption">{String(latestRun.status ?? "Response received")}</span></div><p className="caption section-space">Run {String(latestRun.id ?? "recorded by backend")}{latestRun.created_at ? ` · ${String(latestRun.created_at)}` : ""}</p>{renderStepResults(stepResultRows(latestRun.result), String(latestRun.id ?? "latest"))}{latestRunIsPreview && <div className="section-space"><p className="caption">{"Live execution is a separate request and can create side effects. Network access stays disabled by default."}</p>{<><label className="settings-line"><input type="checkbox" checked={allowNetworkConsent} onChange={event => setAllowNetworkConsent(event.target.checked)} />Allow network access for this live run</label><button className="btn danger sm section-space" type="button" disabled={runMutation.isPending} onClick={() => { const message = allowNetworkConsent ? "Run these workflow steps now with network access enabled? This may create external side effects." : "Run these workflow steps now with network access disabled? This may create side effects in configured services or workflow files."; if (window.confirm(message)) { const workflowId = String(latestRun?.workflow_id ?? selected?.id ?? ""); setAutomationError(""); setPendingWorkflowId(workflowId); runMutation.mutate({ id: workflowId, dryRun: false, allowNetwork: allowNetworkConsent }); } }}>Confirm live run</button></>}</div>}</div>}
        {tab === "Runs" && renderRunHistory()}
        {!selected && tab !== "Runs" && <Disconnected icon={Workflow} title="No automation selected" detail="Choose an automation from the backend list." />}
        <div className="row caption section-space"><Info className="icon sm" aria-hidden="true" />{"Runs and progress shown here come from backend responses."}</div>
      </section>
    </motion.div>
  );
}





