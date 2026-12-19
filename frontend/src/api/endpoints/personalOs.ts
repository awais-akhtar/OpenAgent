import { apiGet, apiPost, enc, type JsonRecord } from '../transport';
import { activeProject } from '../projectContext';
import { scopeQuery } from '../scope';

// ── Personal OS gallery, compare and bundle transfer ───────────────────────
export const addPersonalOsGalleryAsset = (body: {
  title: string;
  media_type?: string;
  source_path?: string;
  content?: string;
  tags?: string[];
  metadata?: JsonRecord;
  project?: string;
}) => apiPost('/api/personal-os/gallery', { project: activeProject(), ...body });

export const setPersonalOsGalleryFavorite = (assetId: string, favorite: boolean, project = activeProject()) =>
  apiPost('/api/personal-os/gallery/favorite', { asset_id: assetId, favorite, project });

export const listPersonalOsCompares = (project?: string, owner?: string, signal?: AbortSignal) =>
  apiGet(`/api/personal-os/compare?${scopeQuery(project, owner)}`, signal);

export const startPersonalOsCompare = (body: {
  prompt: string;
  left_output: string;
  right_output: string;
  left_label?: string;
  right_label?: string;
  project?: string;
}) => apiPost('/api/personal-os/compare/start', { project: activeProject(), ...body });

export const votePersonalOsCompare = (body: { session_id: string; vote: "A" | "B" | "TIE"; project?: string }) =>
  apiPost('/api/personal-os/compare/vote', { project: activeProject(), ...body });

export const exportPersonalOsBundle = (project?: string, owner?: string, signal?: AbortSignal) =>
  apiGet(`/api/personal-os/export?${scopeQuery(project, owner)}`, signal);

export const importPersonalOsBundle = (bundle: JsonRecord, project = activeProject()) =>
  apiPost('/api/personal-os/import', { bundle, project });

export const calibrateUltraModel = (modelId: string, project?: string, owner?: string, signal?: AbortSignal) =>
  apiGet(`/api/ultra-models/models/${enc(modelId)}/calibrate?${scopeQuery(project, owner)}`, signal);
