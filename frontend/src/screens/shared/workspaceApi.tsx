import { ApiError, apiConnectionMessage, enc, apiDelete, apiGet, apiPatch, apiPost, apiPut, apiStreamGet, type JsonRecord } from '../../api/client';
import { recordAt, recordsAt } from '../../api/records';

export type ScreenProps = { go?: (id: string) => void };

export type TabProps = { items: string[]; value: string; onChange: (value: string) => void };

export const isCompactViewport = () => typeof window !== 'undefined' && typeof window.matchMedia === 'function' && window.matchMedia('(max-width: 800px)').matches;

export type ApiRow = JsonRecord & { id?: string; doc_id?: string; path?: string; name?: string; title?: string; content?: string; status?: string };

export const rows = (value: unknown, key: string): ApiRow[] => recordsAt<ApiRow>(value, key);

export const record = (value: unknown, key: string): ApiRow | null => recordAt<ApiRow>(value, key);

export { enc };

export const workspaceGet = <T extends JsonRecord = JsonRecord>(path: string, signal?: AbortSignal) => apiGet<T>(path, signal);

export const workspacePost = <T extends JsonRecord = JsonRecord>(path: string, body: unknown = {}) => apiPost<T>(path, body);

export const workspacePut = <T extends JsonRecord = JsonRecord>(path: string, body: unknown = {}) => apiPut<T>(path, body);

export const workspacePatch = <T extends JsonRecord = JsonRecord>(path: string, body: unknown = {}) => apiPatch<T>(path, body);

export const workspaceDelete = <T extends JsonRecord = JsonRecord>(path: string) => apiDelete<T>(path);

/** Read the authenticated backend SSE stream. */
export const readEventStream = apiStreamGet;

export function errorText(error: unknown) { return apiConnectionMessage(error); }

export function eventStreamFailure(error: unknown, streamName: string) {
  const terminal = error instanceof ApiError && [401, 403, 404].includes(error.status);
  const message = errorText(error);
  return {
    terminal,
    message: terminal ? message : `${message} Reconnecting to the ${streamName} event stream…`,
  };
}

export function backendNotice(error: unknown) { return error ? <p className="note-panel" role="alert">{errorText(error)}</p> : null; }
