import { apiPost, apiPut, apiDelete, enc, type JsonRecord } from '../transport';

// ── Developer webhook and API-key lifecycle ────────────────────────────────
// The backend declares PUT/DELETE on /api/developer/webhooks/{id}; it omits
// only the keys sent, so an omitted field is left as the backend has it.
// No secret value is ever returned to or sent from these helpers except the
// key the caller explicitly passes to the verify route, which the backend
// checks and never echoes back.
export type DeveloperWebhookUpdate = {
  event?: string;
  target_url?: string;
  enabled?: boolean;
  secret_hint?: string;
  metadata?: JsonRecord;
};

export const updateDeveloperWebhook = (webhookId: string, body: DeveloperWebhookUpdate) =>
  apiPut(`/api/developer/webhooks/${enc(webhookId)}`, body);

export const deleteDeveloperWebhook = (webhookId: string) =>
  apiDelete(`/api/developer/webhooks/${enc(webhookId)}`);

export const revokeDeveloperApiKey = (keyId: string) =>
  apiDelete(`/api/developer/api-keys/${enc(keyId)}`);

export const dispatchDeveloperWebhook = (body: { event: string; payload?: JsonRecord; allow_network?: boolean }) =>
  apiPost('/api/developer/webhooks/dispatch', { payload: {}, allow_network: false, ...body });

export const verifyDeveloperApiKey = (body: { key: string; scope?: string }) =>
  apiPost('/api/developer/api-keys/verify', body);
