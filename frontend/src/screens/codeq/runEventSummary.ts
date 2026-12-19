import type { JsonRecord } from '../../api/client';

export function codeQRunEventSummary(event: JsonRecord): string {
  const payload = event.payload && typeof event.payload === 'object' ? event.payload as JsonRecord : event;
  const type = String(event.type ?? '').toLowerCase();
  const value = (...keys: string[]) => keys.map(key => payload[key]).find(item => item !== undefined && item !== null && String(item).trim()) as string | number | undefined;
  const name = value('name', 'agent', 'role', 'task_title', 'title');
  const path = value('path', 'file');
  const projectMap = payload.project_map && typeof payload.project_map === 'object' ? payload.project_map as JsonRecord : {};
  const count = value('file_count', 'count') ?? projectMap.file_count;
  if (type === 'run.created' || type === 'run.queued') return 'Run queued';
  if (type === 'agent.started' || type === 'agent.thinking') return `${type === 'agent.thinking' ? 'Agent working' : 'Agent started'}${name ? ` · ${name}` : ''}`;
  if (type === 'repository.analysed' || type === 'repository.analyzed') return `Repository analyzed${count !== undefined ? ` · ${count} files` : ''}`;
  if (type === 'plan.created') return 'Plan created';
  if (type === 'task.created') return `Task added${name ? ` · ${name}` : ''}`;
  if (type === 'task.completed') return `Task completed${name ? ` · ${name}` : ''}`;
  if (type === 'task.repairing' || type === 'repair.requested') return `Repair in progress${path ? ` · ${path}` : ''}`;
  if (type === 'task.blocked') return `Task blocked${name ? ` · ${name}` : ''}`;
  if (type === 'run.awaiting_approval' || type === 'approval.required') return `Waiting for approval${name ? ` · ${name}` : ''}`;
  if (type === 'run.paused') return 'Run paused';
  if (type === 'environment.preflight.completed') return 'Environment checks completed';
  if (type === 'specialists.parallel.started') return 'Specialist review started';
  if (type === 'completion.audit.completed') return 'Completion review completed';
  if (type === 'source.publish.started') return 'Publishing verified changes';
  if (type === 'source.publish.completed') return 'Verified changes published';
  if (type === 'run.completed') return 'Run completed';
  if (type === 'run.failed' || type === 'run.blocked' || type === 'run.cancelled') return `Run ${type.slice('run.'.length)}`;
  return '';
}
