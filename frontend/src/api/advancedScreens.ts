import { activeProject } from './projectContext';
import { apiGet, apiConnectionMessage, enc, type JsonRecord } from './transport';

export type AdvancedRoute = 'voice' | 'assistant' | 'communications' | 'security' | 'developer' | 'engine' | 'science' | 'twin' | 'vault' | 'scraper' | 'finetune' | 'gallery' | 'cookbook' | 'ultramodel' | 'personalos' | 'g25advanced' | 'voiceconv' | 'modelserve' | 'factprovenance';
export type AdvancedTab = string;

/**
 * Read endpoints currently implemented by OpenAgent for each advanced view.
 * `null` deliberately means that the backend has no list/read endpoint for
 * that tab; callers must render an unavailable state rather than invent data.
 */
export function advancedScreenEndpoints(route: AdvancedRoute, tab: AdvancedTab): Record<string, string> | null {
  const routes: Record<AdvancedRoute, Record<string, Record<string, string> | null>> = {
    voice: {
      Recordings: { status: '/api/voice/status', sessions: '/api/voice/sessions', personas: '/api/voice/personas' },
      Transcripts: { status: '/api/voice/status', sessions: '/api/voice/sessions', personas: '/api/voice/personas' },
      'Voice settings': { status: '/api/voice/status', personas: '/api/voice/personas' },
    },
    assistant: {
      Today: { tasks: '/api/assistant/tasks', brief: '/api/assistant/daily-brief', activity: '/api/assistant/activity?project=default&limit=20' },
      Tasks: { tasks: '/api/assistant/tasks', goals: '/api/assistant/goals' },
      Goals: { goals: '/api/assistant/goals' },
      'Daily brief': { brief: '/api/assistant/daily-brief' },
    },
    communications: {
      Inbox: { messages: '/api/communication/inbox', connectors: '/api/communication/connectors' },
      Contacts: { contacts: '/api/communication/contacts?project=default', crm_contacts: '/api/contacts' },
      Calendar: { events: '/api/communication/calendar?project=default' },
      Sent: { sent: '/api/communication/sent?project=default&limit=100' },
      Drafts: { drafts: '/api/communication/drafts?project=default&limit=100', approvals: '/api/communication/approvals?project=default&limit=100' },
      Scheduled: { scheduled: '/api/communication/scheduled?project=default&limit=100' },
      'Connected accounts': { connectors: '/api/communication/connectors', accounts: '/api/communication/oauth/accounts?project=default', providers: '/api/communication/oauth/providers', sync_runs: '/api/communication/sync-runs?project=default&limit=50' },
    },
    security: {
      Overview: { status: '/api/security/status' },
      Access: { status: '/api/security/status', grants: '/api/security/shares', egress: '/api/security/egress' },
      Sessions: { sessions: '/api/auth/sessions' },
      // The endpoint requires security:admin. Always constrain the UI query
      // to its explicit local project; never issue an unscoped audit request.
      Audit: { events: '/api/audit?project=default&limit=100' },
    },
    developer: {
      Connections: { status: '/api/developer/status', plugins: '/api/developer/plugins', extensions: '/api/developer/extensions' },
      'API keys': { keys: '/api/developer/api-keys', scopes: '/api/auth/scopes' },
      Webhooks: { webhooks: '/api/developer/webhooks', deliveries: '/api/developer/webhook-deliveries' },
      MCP: { manifest: '/api/developer/mcp', servers: '/api/developer/mcp/servers' },
      Activity: { deliveries: '/api/developer/webhook-deliveries', tools: '/api/developer/tools' },
    },
    engine: {
      Overview: { status: '/api/adaptive-engine/status', compute: '/api/compute/status', direct: '/api/adaptive-engine/direct/status' },
      Hardware: { hardware: '/api/adaptive-engine/hardware' },
      Jobs: { runs: '/api/adaptive-engine/orchestrations' },
      Plans: { plans: '/api/adaptive-engine/plans' },
    },
    science: {
      Projects: null,
      Experiments: { experiments: '/api/science/experiments?project=default', simulations: '/api/science/simulations?project=default' },
      Data: { datasets: '/api/science/materials/datasets', memory: '/api/science/memory' },
      Reports: { executions: '/api/science/executions?project=default' },
    },
    twin: {
      Profile: { status: '/api/twin/status', profile: '/api/twin/profile' },
      Preferences: { patterns: '/api/twin/patterns', suggestions: '/api/twin/suggestions' },
      Sources: { sources: '/api/twin/sources?project=default&limit=100', profile: '/api/twin/profile?project=default' },
      'Data controls': { status: '/api/twin/status', profile: '/api/twin/profile', goals: '/api/twin/goals' },
    },
    vault: {
      Secrets: { status: '/api/vault/status?project=default', entries: '/api/vault/entries?project=default' },
      Access: { requests: '/api/vault/access-requests?project=default&limit=100', entries: '/api/vault/entries?project=default' },
      Audit: { access_log: '/api/vault/access-log?project=default&limit=100' },
    },
    scraper: {
      'New extraction': { status: '/api/scraper/status' },
      Jobs: { jobs: '/api/scraper/jobs', status: '/api/scraper/status' },
      Results: { results: '/api/scraper/history?project=default&limit=100' },
      Rules: { status: '/api/scraper/status' },
    },
    finetune: {
      Datasets: { datasets: '/api/finetune/datasets', status: '/api/finetune/status' },
      Jobs: { jobs: '/api/finetune/jobs', status: '/api/finetune/status', templates: '/api/finetune/templates', localModels: '/api/local-ai/models?project=default', localJobs: '/api/local-ai/jobs?project=default' },
      Checkpoints: { checkpoints: '/api/finetune/checkpoints?project=default&limit=100' },
      Results: { adapters: '/api/finetune/adapters', status: '/api/finetune/status' },
    },
    gallery: {
      Library: { images: '/api/gallery/library?project=default', albums: '/api/gallery/albums?project=default' },
      Albums: { albums: '/api/gallery/albums?project=default' },
      Upload: null,
        // Batch operations need the same persisted library assets as the Library tab.
        Operations: { images: '/api/gallery/library?project=default' },
    },
    cookbook: {
      Hosts: { hosts: '/api/model-cookbook/hosts', sessions: '/api/model-cookbook/sessions?project=default', hardware: '/api/model-cookbook/hardware-fit' },
      Cached: { cached: '/api/model-cookbook/cached' },
      Certifications: { certifications: '/api/model-cookbook/certifications' },
      Logs: null,
    },
    ultramodel: {
      Status: { status: '/api/ultra-model/status', sessions: '/api/ultra-model/sessions' },
      Manifests: { manifests: '/api/ultra-model/manifests' },
      Plans: { plans: '/api/ultra-model/plans' },
      Sessions: { sessions: '/api/ultra-model/sessions' },
    },
    personalos: {
      Status: { status: '/api/personal-os/status', presets: '/api/personal-os/presets' },
      Presets: { presets: '/api/personal-os/presets' },
      Notes: { notes: '/api/personal-os/notes' },
      Gallery: { gallery: '/api/personal-os/gallery' },
      Signatures: { signatures: '/api/personal-os/signatures' },
      Drafts: { drafts: '/api/personal-os/drafts' },
    },
    g25advanced: {
      Documents: { documents: '/api/g25/documents?project=default' },
      'Knowledge graph': null,
      RAG: { documents: '/api/g25/documents?project=default' },
      Reasoning: null,
      Memory: null,
    },
    voiceconv: {
      Conversations: { conversations: '/api/voice/conversations?project=default' },
    },
    modelserve: {
      'Serving sessions': { sessions: '/api/model-serve/sessions?project=default' },
      'Ultra models': { models: '/api/ultra-models/models?project=default' },
      'Ultra sessions': { sessions: '/api/ultra-models/sessions?project=default' },
      Readiness: { readiness: '/api/ultra-models/readiness?project=default' },
    },
    factprovenance: {
      // Fact provenance routes are scoped by project only; they take no owner.
      Facts: {
        facts: '/api/fact-provenance/facts?project=default&limit=100&active_only=true',
        statistics: '/api/fact-provenance/statistics?project=default',
      },
      'All facts': {
        facts: '/api/fact-provenance/facts?project=default&limit=100&active_only=false',
        statistics: '/api/fact-provenance/statistics?project=default',
      },
      'Record a fact': null,
      Statistics: { statistics: '/api/fact-provenance/statistics?project=default' },
    },
  };
  return routes[route]?.[tab] ?? null;
}

/** Key marking a section whose own endpoint failed while the others loaded. */
export const ADVANCED_SECTION_ERROR = '__section_error';

export async function fetchAdvancedScreenData(
  route: AdvancedRoute,
  tab: AdvancedTab,
  signal?: AbortSignal,
): Promise<Record<string, JsonRecord>> {
  const endpoints = advancedScreenEndpoints(route, tab);
  if (!endpoints) return {};
  // One failing endpoint must not blank the tab: its section carries the error instead.
  let firstError: unknown;
  const rows = await Promise.all(Object.entries(endpoints).map(async ([key, path]) => {
    // Resolve explicit default-project endpoints against the selected workspace.
    const project = activeProject();
    let scoped = path.replace(/([?&]project=)default(?=&|$)/, (_, prefix: string) => `${prefix}${enc(project)}`);
    // Several read routes also accept project without listing it in their
    // endpoint template. Include it for non-default workspaces so reads and
    // mutations address the same records.
    if (project !== 'default' && !/[?&]project=/.test(scoped)) {
      scoped += `${scoped.includes('?') ? '&' : '?'}project=${enc(project)}`;
    }
    try { return [key, await apiGet(scoped, signal)] as const; }
    catch (error) {
      if (signal?.aborted) throw error;
      firstError ??= error;
      return [key, { [ADVANCED_SECTION_ERROR]: apiConnectionMessage(error) }] as const;
    }
  }));
  if (rows.length > 0 && rows.every(([, value]) => ADVANCED_SECTION_ERROR in (value as JsonRecord))) throw firstError;
  return Object.fromEntries(rows);
}

