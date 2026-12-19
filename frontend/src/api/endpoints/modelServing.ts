import { apiGet, apiPost, enc } from '../transport';
import { activeProject } from '../projectContext';
import { scopeQuery } from '../scope';

// ── Model serving ──────────────────────────────────────────────────────────
export const createModelServePlan = (body: { model_id: string; model_path: string; host: string; port: number; project?: string }) =>
  apiPost('/api/model-serve/plans', { project: activeProject(), ...body });

export const startModelServeSession = (sessionId: string, project = activeProject()) =>
  apiPost(`/api/model-serve/sessions/${enc(sessionId)}/start`, { project });

export const stopModelServeSession = (sessionId: string, project = activeProject()) =>
  apiPost(`/api/model-serve/sessions/${enc(sessionId)}/stop`, { project });

export const getModelServeSession = (sessionId: string, signal?: AbortSignal) =>
  apiGet(`/api/model-serve/sessions/${enc(sessionId)}?${scopeQuery(activeProject())}`, signal);

// ── Ultra models ───────────────────────────────────────────────────────────
export const downloadUltraModel = (modelId: string, project = activeProject()) =>
  apiPost(`/api/ultra-models/models/${enc(modelId)}/download`, { project });

export const createUltraModelSession = (body: { model_id: string; name: string; project?: string }) =>
  apiPost('/api/ultra-models/sessions', { project: activeProject(), ...body });

export const launchUltraModelSession = (sessionId: string, project = activeProject()) =>
  apiPost(`/api/ultra-models/sessions/${enc(sessionId)}/launch`, { project });

export const stopUltraModelSession = (sessionId: string, project = activeProject()) =>
  apiPost(`/api/ultra-models/sessions/${enc(sessionId)}/stop`, { project });

export const reloadUltraModelSession = (sessionId: string, project = activeProject()) =>
  apiPost(`/api/ultra-models/sessions/${enc(sessionId)}/reload`, { project });

export const getUltraModelSession = (sessionId: string, signal?: AbortSignal) =>
  apiGet(`/api/ultra-models/sessions/${enc(sessionId)}?${scopeQuery(activeProject())}`, signal);
