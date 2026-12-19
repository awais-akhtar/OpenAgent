import { apiGet, apiPost, enc } from '../transport';
import { activeProject } from '../projectContext';
import { scopeQuery } from '../scope';

// ── Fact provenance (personal context fact sourcing and retraction) ────────
// The backend scopes these routes by `project` only; there is no `owner`
// parameter on any fact-provenance route, so no owner is passed to scopeQuery. Retraction is non-destructive: `retract` records a reason and
// `restore` reverses it. Neither route deletes a fact.
export type FactProvenanceSourceInput = {
  source_type: string;
  source_reference: string;
  confidence?: number;
};

const factProvenanceQuery = (project = activeProject(), extra: Record<string, string> = {}): string => scopeQuery(project, '', extra);

/** GET /api/fact-provenance/facts — list facts with their source metadata. */
export const listProvenanceFacts = (
  project = activeProject(),
  options: { limit?: number; activeOnly?: boolean } = {},
  signal?: AbortSignal,
) => apiGet(`/api/fact-provenance/facts?${factProvenanceQuery(project, {
  limit: String(options.limit ?? 100),
  active_only: options.activeOnly === false ? 'false' : 'true',
})}`, signal);

/** GET /api/fact-provenance/facts/{id} — one fact with sources and retraction history. */
export const getProvenanceFact = (factId: string, project = activeProject(), signal?: AbortSignal) =>
  apiGet(`/api/fact-provenance/facts/${enc(factId)}?${factProvenanceQuery(project)}`, signal);

/** GET /api/fact-provenance/search — substring search over recorded facts. */
export const searchProvenanceFacts = (q: string, project = activeProject(), limit = 50, signal?: AbortSignal) =>
  apiGet(`/api/fact-provenance/search?${factProvenanceQuery(project, { q, limit: String(limit) })}`, signal);

/** POST /api/fact-provenance/facts — record a fact with its provenance sources. */
export const createProvenanceFact = (body: {
  fact: string;
  fact_type?: string;
  confidence?: number;
  sources?: FactProvenanceSourceInput[];
  project?: string;
}) => apiPost('/api/fact-provenance/facts', { project: activeProject(), ...body });

/**
 * POST /api/fact-provenance/facts/{id}/retract — mark a fact as retracted.
 * The fact and its sources are retained; `reason` is required by the backend.
 */
export const retractProvenanceFact = (factId: string, body: {
  reason: string;
  retracted_by?: string;
  evidence?: string;
  project?: string;
}) => apiPost(`/api/fact-provenance/facts/${enc(factId)}/retract`, { project: activeProject(), ...body });

/** POST /api/fact-provenance/facts/{id}/restore — reverse a retraction. */
export const restoreProvenanceFact = (factId: string, project = activeProject()) =>
  apiPost(`/api/fact-provenance/facts/${enc(factId)}/restore`, { project });
