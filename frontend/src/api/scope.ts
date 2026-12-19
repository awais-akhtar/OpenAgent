import { activeProject } from './projectContext';

// ── Project scope helpers ──────────────────────────────────────────────────
/** Build the `project`/`owner` query string every scoped backend GET expects. */
export function scopeQuery(project = activeProject(), owner = '', extra: Record<string, string> = {}): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(extra)) params.set(key, value);
  params.set('project', project);
  // Writes that name no owner are stored as the local account, so a read must not invent one.
  if (owner) params.set('owner', owner);
  return params.toString();
}

