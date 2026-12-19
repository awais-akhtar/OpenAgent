import { apiGet, apiPost, apiPut, apiDelete, enc, type JsonRecord } from '../transport';
import { activeProject } from '../projectContext';
import { scopeQuery } from '../scope';

// ── Account-scoped voice personas, sandbox profiles and scheduler tasks ─────
// The backend derives the account from the bearer token, so none of these send
// an owner. A persona id that is unknown or belongs to another account answers
// 404 for both reads and writes, and the built-in persona refuses changes (403).
export type VoicePersonaUpdate = {
  name?: string;
  language?: string;
  style?: string;
  voiceprint_asset_id?: string;
  metadata?: JsonRecord;
};

export const getVoicePersona = (personaId: string, signal?: AbortSignal) =>
  apiGet(`/api/voice/personas/${enc(personaId)}`, signal);

export const updateVoicePersona = (personaId: string, body: VoicePersonaUpdate) =>
  apiPut(`/api/voice/personas/${enc(personaId)}`, body);

export const deleteVoicePersona = (personaId: string) =>
  apiDelete(`/api/voice/personas/${enc(personaId)}`);

/** GET /api/production/sandbox/profiles — the caller's own and shared profiles. */
export const listSandboxProfiles = (signal?: AbortSignal) =>
  apiGet('/api/production/sandbox/profiles', signal);

/** POST /api/production/sandbox/profiles — an account profile can never open the network. */
export const createSandboxProfile = (body: { name: string; permissions?: string[]; shared?: boolean }) =>
  apiPost('/api/production/sandbox/profiles', body);

/** GET /api/tasks/{id}/runs — a per-task lookup is checked against the project named here. */
export const listSchedulerTaskRuns = (taskId: string, project = activeProject(), limit = 20, signal?: AbortSignal) =>
  apiGet(`/api/tasks/${enc(taskId)}/runs?${scopeQuery(project, '', { limit: String(limit) })}`, signal);
