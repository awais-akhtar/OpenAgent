import { activeProject } from "../../../../api/projectContext";
import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { Answered } from "../../../../components/loadState";
import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { CalendarClock, CheckCircle2, X } from 'lucide-react';
import { enc, apiConnectionMessage, type JsonRecord } from '../../../../api/client';
import * as Dialog from '../../../../components/ui/dialog';
import { apiPatch, apiPost, apiDelete, EmptyState } from '../../shared';

// A datetime-local field holds local time, so the stored instant is shifted before slicing.
function toLocalInput(value: unknown): string {
  const date = new Date(String(value || ""));
  return Number.isNaN(date.getTime()) ? "" : new Date(date.getTime() - date.getTimezoneOffset() * 60_000).toISOString().slice(0, 16);
}

export function AssistantWorkspace({ tab, data, query }: { tab: string; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const queryClient = useQueryClient();
  const [title, setTitle] = useState("");
  const [priority, setPriority] = useState("normal");
  const [dueAt, setDueAt] = useState("");
  const [goalId, setGoalId] = useState("");
  const [editingTaskId, setEditingTaskId] = useState("");
  const [showGoalForm, setShowGoalForm] = useState(false);
  const [editingGoalId, setEditingGoalId] = useState("");
  const [goalTitle, setGoalTitle] = useState("");
  const [goalDescription, setGoalDescription] = useState("");
  const [goalHorizon, setGoalHorizon] = useState("short");
  const [feedback, setFeedback] = useState("");
  const tasksResponse = data?.tasks ?? {};
  const brief = data?.brief ?? {};
  const tasks = (Array.isArray(tasksResponse.tasks) ? tasksResponse.tasks : Array.isArray(brief.open_tasks) ? brief.open_tasks : [])
    .filter((item): item is JsonRecord => Boolean(item) && typeof item === "object" && !Array.isArray(item));
  const goalsResponse = data?.goals ?? {};
  const goals = (Array.isArray(goalsResponse.goals) ? goalsResponse.goals : Array.isArray(brief.active_goals) ? brief.active_goals : [])
    .filter((item): item is JsonRecord => Boolean(item) && typeof item === "object" && !Array.isArray(item));
  const recommended = Array.isArray(brief.recommended_focus) ? brief.recommended_focus.filter((item): item is JsonRecord => Boolean(item) && typeof item === "object" && !Array.isArray(item)) : [];
  const refresh = () => queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("assistant") });
  const createTask = useMutation({
    mutationFn: () => editingTaskId ? apiPatch(`/api/assistant/tasks/${enc(editingTaskId)}?project=${enc(activeProject())}`, {
      title: title.trim(), priority, due_at: dueAt ? new Date(dueAt).toISOString() : "", goal_id: goalId,
    }) : apiPost("/api/assistant/tasks", {
      project: activeProject(), title: title.trim(), priority,
      due_at: dueAt ? new Date(dueAt).toISOString() : "", goal_id: goalId,
    }),
    onSuccess: async (result) => {
      const task = result.task as JsonRecord | undefined;
      const wasEditing = Boolean(editingTaskId);
      setEditingTaskId(""); setTitle(""); setDueAt(""); setGoalId(""); if (wasEditing) setPriority("normal");
      setFeedback(`${wasEditing ? "Task updated" : "Task saved"} by the backend${task?.id ? ` (${String(task.id)})` : ""}.`);
      await refresh();
    },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const deleteTask = useMutation({
    mutationFn: (taskId: string) => apiDelete(`/api/assistant/tasks/${enc(taskId)}?project=${enc(activeProject())}`),
    onSuccess: async () => { setFeedback("Task deleted by the backend."); await refresh(); },
    onError: error => setFeedback(apiConnectionMessage(error)),
  });
  const saveGoal = useMutation({
    mutationFn: () => editingGoalId
      ? apiPatch(`/api/assistant/goals/${enc(editingGoalId)}?project=${enc(activeProject())}`, { title: goalTitle.trim(), description: goalDescription.trim(), horizon: goalHorizon })
      : apiPost("/api/assistant/goals", { project: activeProject(), title: goalTitle.trim(), description: goalDescription.trim(), horizon: goalHorizon }),
    onSuccess: async result => { const wasEditing = Boolean(editingGoalId); setShowGoalForm(false); setEditingGoalId(""); setGoalTitle(""); setGoalDescription(""); setFeedback(`${wasEditing ? "Goal updated" : "Goal created"} by the backend${result.goal && typeof result.goal === "object" && (result.goal as JsonRecord).id ? ` (${String((result.goal as JsonRecord).id)})` : ""}.`); await refresh(); },
    onError: error => setFeedback(apiConnectionMessage(error)),
  });
  const deleteGoal = useMutation({
    mutationFn: (goalIdValue: string) => apiDelete(`/api/assistant/goals/${enc(goalIdValue)}?project=${enc(activeProject())}`),
    onSuccess: async () => { setFeedback("Goal deleted by the backend. Linked tasks remain and are unlinked."); await refresh(); },
    onError: error => setFeedback(apiConnectionMessage(error)),
  });
  const completeTask = useMutation({
    mutationFn: (taskId: string) => apiPost("/api/assistant/tasks/complete", { project: activeProject(), task_id: taskId }),
    onSuccess: async (result) => {
      const task = result.task as JsonRecord | undefined;
      setFeedback(`Backend task status: ${String(task?.status ?? "response received")}.`);
      await refresh();
    },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const fail = query.error ? apiConnectionMessage(query.error) : "";
  const taskForm = <form className="p-record-sections" onSubmit={(event) => { event.preventDefault(); setFeedback(""); createTask.mutate(); }}>
    <label className="demo-form-field">{editingTaskId ? "Edit task" : "Task"}<input className="input" value={title} onChange={(event) => setTitle(event.target.value)} maxLength={240} required /></label>
    <div className="row">
      <label className="demo-form-field">Priority<select className="select" value={priority} onChange={(event) => setPriority(event.target.value)}><option value="normal">Normal</option><option value="low">Low</option><option value="high">High</option><option value="urgent">Urgent</option></select></label>
      <label className="demo-form-field">Due date<input className="input" type="datetime-local" value={dueAt} onChange={(event) => setDueAt(event.target.value)} /></label>
    </div>
    <label className="demo-form-field">Related goal<select className="select" value={goalId} onChange={(event) => setGoalId(event.target.value)}><option value="">No goal</option>{goals.map((goal, index) => <option key={String(goal.id ?? index)} value={String(goal.id ?? "")}>{String(goal.title ?? goal.id ?? "Goal")}</option>)}</select></label>
    {!goals.length && <Answered><p className="caption">No active goals are available to link. Create a goal in the Goals tab first.</p></Answered>}
    <div className="row">{editingTaskId && <button className="btn" type="button" onClick={() => { setEditingTaskId(""); setTitle(""); setPriority("normal"); setDueAt(""); setGoalId(""); }}>Cancel edit</button>}<button className="btn primary" type="submit" disabled={!title.trim() || createTask.isPending}>{createTask.isPending ? "Saving task…" : editingTaskId ? "Save changes" : "Add task"}</button></div>
  </form>;
  const taskList = (records: JsonRecord[], showComplete: boolean) => records.length ? <div className="p-record-sections">{records.map((task, index) => {
    const id = String(task.id ?? "");
    const linkedGoal = goals.find((goal) => String(goal.id ?? "") === String(task.goal_id ?? ""));
    return <article className="p-record-section" key={id || index}><div className="row between"><strong>{String(task.title ?? "Untitled task")}</strong><span className="p-fixture">{String(task.status ?? "status unavailable")}</span></div><p className="caption">{String(task.priority ?? "priority unreported")} priority{task.due_at ? ` · due ${String(task.due_at)}` : " · no due date"}{linkedGoal ? ` · goal: ${String(linkedGoal.title ?? linkedGoal.id)}` : task.goal_id ? ` · goal ${String(task.goal_id)}` : ""}</p><div className="row">{showComplete && task.status !== "completed" && id && <button type="button" className="btn" disabled={completeTask.isPending} onClick={() => { setFeedback(""); completeTask.mutate(id); }}>{completeTask.isPending ? "Updating…" : "Mark complete"}</button>}{id && tab !== "Daily brief" && <button type="button" className="btn" onClick={() => { setEditingTaskId(id); setTitle(String(task.title ?? "")); setPriority(String(task.priority ?? "normal")); setDueAt(toLocalInput(task.due_at)); setGoalId(String(task.goal_id ?? "")); window.scrollTo({ top: 0, behavior: "smooth" }); }}>Edit</button>}{id && <button type="button" className="btn" disabled={deleteTask.isPending} onClick={() => { if (window.confirm(`Delete task "${String(task.title ?? "Untitled task") }"?`)) deleteTask.mutate(id); }}>Delete</button>}</div></article>;
  })}</div> : <EmptyState icon={CheckCircle2} title="No tasks returned" detail="The backend has not returned any assistant tasks for this project." />;

  if (tab === "Goals") return <div className="p-record-sections">{fail && <section className="p-card" role="alert"><p>{fail}</p></section>}<section className="p-card"><div className="p-card-heading"><h3>Goals</h3><Answered quiet><span className="p-fixture">{goals.length} backend records</span></Answered><button className="btn primary sm" type="button" onClick={() => { setEditingGoalId(""); setGoalTitle(""); setGoalDescription(""); setGoalHorizon("short"); setShowGoalForm(true); }}>Add goal</button></div>{query.isLoading ? <p className="caption" role="status">Loading goals…</p> : fail ? null : goals.length ? <div className="p-record-sections">{goals.map((goal, index) => { const id = String(goal.id ?? ""); return <article className="p-record-section" key={id || index}><div className="row between"><strong>{String(goal.title ?? "Untitled goal")}</strong><span className="p-fixture">{String(goal.status ?? "status unavailable")}</span></div><p className="caption">{String(goal.horizon ?? "horizon not reported")}{goal.description ? ` · ${String(goal.description)}` : ""}</p><div className="row">{id && <button className="btn" type="button" onClick={() => { setEditingGoalId(id); setGoalTitle(String(goal.title ?? "")); setGoalDescription(String(goal.description ?? "")); setGoalHorizon(String(goal.horizon ?? "short")); setShowGoalForm(true); }}>Edit</button>}{id && <button className="btn" type="button" disabled={deleteGoal.isPending} onClick={() => { if (window.confirm(`Delete goal "${String(goal.title ?? "Untitled goal") }"? Linked tasks will remain unlinked.`)) deleteGoal.mutate(id); }}>Delete</button>}</div></article>; })}</div> : <EmptyState icon={CheckCircle2} title="No goals returned" detail="Create a goal to organize related tasks." />}{feedback && <p role={saveGoal.isError || deleteGoal.isError ? "alert" : "status"} className="caption">{feedback}</p>}</section><Dialog.Root open={showGoalForm} onOpenChange={setShowGoalForm}><Dialog.Portal><Dialog.Overlay/><Dialog.Content className="advanced-integration-dialog"><div className="advanced-integration-heading"><Dialog.Title className="second-app-dialog-title">{editingGoalId ? "Edit goal" : "New goal"}</Dialog.Title><Dialog.Close asChild><button className="icon-button" type="button" aria-label="Close goal form"><X size={16} aria-hidden="true"/></button></Dialog.Close></div><Dialog.Description className="second-app-dialog-description">Changes are saved to the current project.</Dialog.Description><form onSubmit={event => { event.preventDefault(); setFeedback(""); saveGoal.mutate(); }}><label className="demo-form-field">Name<input className="input" value={goalTitle} onChange={event => setGoalTitle(event.target.value)} required maxLength={160}/></label><label className="demo-form-field">Description<textarea className="textarea" rows={3} value={goalDescription} onChange={event => setGoalDescription(event.target.value)} maxLength={500}/></label><label className="demo-form-field">Horizon<select className="select" value={goalHorizon} onChange={event => setGoalHorizon(event.target.value)}><option value="short">Short term</option><option value="medium">Medium term</option><option value="long">Long term</option></select></label><div className="advanced-integration-actions"><button className="btn" type="button" onClick={() => setShowGoalForm(false)}>Cancel</button><button className="btn primary" type="submit" disabled={!goalTitle.trim() || saveGoal.isPending}>{saveGoal.isPending ? "Saving…" : editingGoalId ? "Save changes" : "Create goal"}</button></div></form></Dialog.Content></Dialog.Portal></Dialog.Root></div>;

  if (tab === "Daily brief") return <section className="p-card"><div className="p-card-heading"><h3>Daily brief</h3><CalendarClock className="icon sm" aria-hidden="true" /></div>{query.isLoading && <p role="status" className="caption">Loading the backend daily brief…</p>}{fail && <p role="alert" className="caption">{fail}</p>}{!query.isLoading && !fail && <>
    <p className="caption">Project: {String(brief.project ?? "not reported")}</p><p className="caption">{String(brief.priority_count ?? 0)} high or urgent open task(s)</p>
    <h4>Recommended focus</h4>{taskList(recommended, false)}
    <h4 className="section-space">Open tasks</h4>{taskList(Array.isArray(brief.open_tasks) ? brief.open_tasks.filter((item): item is JsonRecord => Boolean(item) && typeof item === "object" && !Array.isArray(item)) : [], false)}
    <h4 className="section-space">Active goals</h4>{goals.length ? <div className="p-record-sections">{goals.map((goal, index) => <article className="p-record-section" key={String(goal.id ?? index)}><strong>{String(goal.title ?? "Goal")}</strong><p className="caption">{String(goal.status ?? "status unavailable")} · {String(goal.horizon ?? "horizon unreported")}{goal.description ? ` · ${String(goal.description)}` : ""}</p></article>)}</div> : <Answered><p className="caption">No active goals returned.</p></Answered>}
    <p className="caption section-space">Productivity coaching and meeting briefs are not enabled here: no user-facing workflow is included in this workspace slice.</p>
  </>}</section>;
  if (tab === "Today") {
    const activityEvents = (Array.isArray((data?.activity as { events?: unknown })?.events) ? (data?.activity as { events: JsonRecord[] }).events : []) as JsonRecord[];
    return <div className="p-record-sections">
      {fail && <section className="p-card" role="alert"><p>{fail}</p></section>}
      <section className="p-card">
        <div className="p-card-heading"><h3>Today</h3><span className="p-fixture">Backend daily brief</span></div>
        {query.isLoading ? <p role="status" className="caption">Loading current tasks and priorities…</p> : fail ? null : <>
          <p className="caption">{String(brief.priority_count ?? 0)} high or urgent open task(s) · {goals.length} active goal(s)</p>
          <h4>Recommended focus</h4>{taskList(recommended, true)}
        </>}
      </section>
      <section className="p-card">
        <div className="p-card-heading"><h3>Add a task</h3></div>{taskForm}
      </section>
      <section className="p-card">
        <div className="p-card-heading"><h3>Recent activity</h3><Answered quiet><span className="p-fixture">{activityEvents.length} task/goal events</span></Answered></div>
        {query.isLoading ? <p className="caption" role="status">Loading project activity…</p> : fail ? null : activityEvents.length ? <div className="p-list">{activityEvents.slice(0, 10).map((event, idx) => <div className="p-list-row" key={String(event.id ?? idx)}>
          <span className="status-dot" aria-hidden="true"/>
          <div className="flex1">
            <strong>{String(event.action ?? event.name ?? "Assistant event")}</strong>
            <small className="muted">{String(event.resource ?? event.route ?? "")} · {String(event.created_at ?? event.time ?? "")}</small>
          </div>
        </div>)}</div> : <Answered><p className="caption">No task or goal activity has been recorded for this project yet.</p></Answered>}
      </section>
      {feedback && <p role={createTask.isError || completeTask.isError ? "alert" : "status"} className="caption">{feedback}</p>}
    </div>;
  }
  return <div className="p-record-sections">{fail && <section className="p-card" role="alert"><p>{fail}</p></section>}<section className="p-card"><div className="p-card-heading"><h3>Tasks</h3><Answered quiet><span className="p-fixture">{fail ? "unavailable" : `${tasks.length} backend records`}</span></Answered></div>{query.isLoading ? <p role="status" className="caption">Loading tasks…</p> : fail ? null : taskList(tasks, true)}</section><section className="p-card"><div className="p-card-heading"><h3>Add a task</h3></div>{taskForm}</section>{feedback && <p role={createTask.isError || completeTask.isError ? "alert" : "status"} className="caption">{feedback}</p>}</div>;
}

