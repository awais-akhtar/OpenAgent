import { apiGet, apiPost, enc, type JsonRecord } from '../transport';
import { activeProject } from '../projectContext';
import { scopeQuery } from '../scope';

// ── Image Studio advanced gallery operations ───────────────────────────────
export const getGalleryAssetOperations = (assetId: string, project?: string, owner?: string, signal?: AbortSignal) =>
  apiGet(`/api/gallery/${enc(assetId)}/operations?${scopeQuery(project, owner)}`, signal);

export const getGalleryAssetVersions = (assetId: string, project?: string, owner?: string, signal?: AbortSignal) =>
  apiGet(`/api/gallery/${enc(assetId)}/versions?${scopeQuery(project, owner)}`, signal);

export const editGalleryAssetMetadata = (assetId: string, body: {
  filename?: string;
  tags?: string[];
  metadata?: JsonRecord;
  favorite?: boolean;
  project?: string;
  owner?: string;
}) => apiPost(`/api/gallery/${enc(assetId)}/metadata`, { project: activeProject(), ...body });

export const batchTagGalleryAssets = (body: {
  asset_ids: string[];
  tags: string[];
  replace?: boolean;
  project?: string;
  owner?: string;
}) => apiPost('/api/gallery/batch-tags', { project: activeProject(), replace: false, ...body });

/** `operation` must be one the studio supports; `inpaint` additionally needs a mask and is not offered here. */
export const transformGalleryAsset = (assetId: string, body: {
  operation: string;
  params?: JsonRecord;
  project?: string;
  owner?: string;
}) => apiPost(`/api/gallery/${enc(assetId)}/transform`, { project: activeProject(), params: {}, ...body });
