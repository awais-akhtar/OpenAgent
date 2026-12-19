export const enc = (value: string) => encodeURIComponent(value);

export type JsonRecord = Record<string, unknown>;

const configuredOrigin = (import.meta.env.VITE_OPENAGENT_API_ORIGIN as string | undefined)?.trim().replace(/\/$/, '') ?? '';
const TOKEN_KEY = 'oa-second-api-token';

export class ApiError extends Error {
  readonly status: number;
  readonly code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

export function apiUrl(path: string): string {
  // Every request helper below attaches the local bearer token. Keep its
  // destination on the configured backend even when a caller supplies a URL.
  if (!/^\/api(?:\/|\?|$)/.test(path)) throw new Error('Backend API path must start with /api.');
  return `${configuredOrigin}${path}`;
}

export function getApiToken(): string {
  try { return sessionStorage.getItem(TOKEN_KEY) ?? ''; } catch { return ''; }
}

export function setApiToken(token: string): void {
  try {
    if (token.trim()) sessionStorage.setItem(TOKEN_KEY, token.trim());
    else sessionStorage.removeItem(TOKEN_KEY);
  } catch { /* API requests can still use unauthenticated local mode. */ }
  window.dispatchEvent(new CustomEvent('openagent-api-credentials-changed'));
}

function requestHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  if (!headers.has('Accept')) headers.set('Accept', 'application/json');
  headers.set('X-Response-Envelope', 'legacy');
  const token = getApiToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  return headers;
}

async function readJson(response: Response): Promise<JsonRecord> {
  let payload: unknown;
  try { payload = await response.json(); }
  catch { throw new ApiError(`The backend returned an unreadable response (${response.status}).`, response.status); }
  const data = payload && typeof payload === 'object' ? payload as JsonRecord : {};
  if (!response.ok) {
    const error = data.error;
    const message = typeof error === 'string'
      ? error
      : error && typeof error === 'object' && 'message' in error
        ? String((error as JsonRecord).message)
        : `Request failed (${response.status}).`;
    const code = error && typeof error === 'object' && 'code' in error ? String((error as JsonRecord).code) : typeof data.code === 'string' ? data.code : undefined;
    throw new ApiError(message, response.status, code);
  }
  // Also tolerate the v2 envelope when deployed with an older proxy or host.
  if (data.success === true && data.data && typeof data.data === 'object') {
    return { ...(data.data as JsonRecord), ...Object.fromEntries(Object.entries(data).filter(([key]) => !['data', 'success', 'error', 'meta'].includes(key))) };
  }
  return data;
}

export async function apiRequest<T extends JsonRecord = JsonRecord>(
  path: string,
  options: { method?: string; body?: unknown; signal?: AbortSignal; headers?: HeadersInit } = {},
): Promise<T> {
  const headers = requestHeaders(options.headers);
  let body: BodyInit | undefined;
  if (options.body instanceof FormData || options.body instanceof Blob) body = options.body;
  else if (options.body !== undefined) {
    headers.set('Content-Type', 'application/json');
    body = JSON.stringify(options.body);
  }
  const response = await fetch(apiUrl(path), {
    method: options.method ?? 'GET', body, signal: options.signal, headers,
    credentials: 'same-origin',
  });
  return await readJson(response) as T;
}

export const apiGet = <T extends JsonRecord = JsonRecord>(path: string, signal?: AbortSignal) => apiRequest<T>(path, { signal });
export const apiPost = <T extends JsonRecord = JsonRecord>(path: string, body: unknown, signal?: AbortSignal) => apiRequest<T>(path, { method: 'POST', body, signal });
export const apiPut = <T extends JsonRecord = JsonRecord>(path: string, body: unknown, signal?: AbortSignal) => apiRequest<T>(path, { method: 'PUT', body, signal });
export const apiPatch = <T extends JsonRecord = JsonRecord>(path: string, body: unknown, signal?: AbortSignal) => apiRequest<T>(path, { method: 'PATCH', body, signal });
export const apiDelete = <T extends JsonRecord = JsonRecord>(path: string, signal?: AbortSignal) => apiRequest<T>(path, { method: 'DELETE', signal });

export async function apiGetBlob(path: string, signal?: AbortSignal): Promise<Blob> {
  const headers = requestHeaders();
  headers.set('Accept', '*/*');
  const response = await fetch(apiUrl(path), { method: 'GET', signal, headers, credentials: 'same-origin' });
  if (!response.ok) { await readJson(response); throw new ApiError(`Request failed (${response.status}).`, response.status); }
  return response.blob();
}

export type StreamEvent = JsonRecord;

function streamErrorText(error: unknown): string {
  if (error && typeof error === 'object' && 'message' in error) return String((error as JsonRecord).message);
  return String(error ?? 'The backend stream failed.');
}

/**
 * Read SSE frames until a terminal event or end of stream. An `error` event
 * always throws, even when it is also marked done.
 */
async function readEventFrames(response: Response, onEvent: (event: StreamEvent) => void, terminalTypes: readonly string[]): Promise<void> {
  if (!response.ok) { await readJson(response); return; }
  if (!response.body) throw new ApiError('The backend did not provide a readable event stream.', response.status);

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = '';
  let finished = false;
  const dispatch = (frame: string): boolean => {
    const data = frame.split(/\r?\n/).filter(line => line.startsWith('data:')).map(line => line.slice(5).trim()).join('\n');
    if (!data) return false;
    let event: StreamEvent;
    try { event = JSON.parse(data) as StreamEvent; }
    catch { throw new ApiError('The backend sent an invalid event frame.', response.status); }
    if (!event || typeof event !== 'object' || Array.isArray(event)) {
      throw new ApiError('The backend sent an invalid event frame.', response.status);
    }
    onEvent(event); // A consumer exception propagates as the consumer's own error.
    if (event.type === 'error') throw new ApiError(streamErrorText(event.error), response.status || 500);
    return terminalTypes.includes(String(event.type)) || event.done === true;
  };
  try {
    while (true) {
      const { value, done } = await reader.read();
      pending += decoder.decode(value, { stream: !done });
      const frames = pending.split(/\r?\n\r?\n/);
      pending = frames.pop() ?? '';
      if (pending.length > 8 * 1024 * 1024 || frames.some(frame => frame.length > 8 * 1024 * 1024)) {
        throw new ApiError('The backend event frame exceeded the size limit.', response.status);
      }
      for (const frame of frames) {
        if (dispatch(frame)) return;
      }
      if (done) {
        // A server may close after its last data line without a blank separator.
        if (pending && dispatch(pending)) return;
        finished = true;
        break;
      }
    }
  } finally {
    if (!finished) { try { await reader.cancel(); } catch { /* Preserve the stream outcome. */ } }
    reader.releaseLock();
  }
}

export async function apiStreamGet(
  path: string,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const headers = requestHeaders();
  headers.set('Accept', 'text/event-stream');
  const response = await fetch(apiUrl(path), { method: 'GET', headers, signal, credentials: 'same-origin' });
  await readEventFrames(response, onEvent, ['done', 'stream.closed']);
}

/** Read newline-delimited SSE frames from the backend without faking progress. */
export async function apiStreamPost(
  path: string,
  body: unknown,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const headers = requestHeaders({ 'Content-Type': 'application/json', Accept: 'text/event-stream' });
  const response = await fetch(apiUrl(path), { method: 'POST', headers, body: JSON.stringify(body), signal, credentials: 'same-origin' });
  await readEventFrames(response, onEvent, ['done', 'terminal', 'stream.closed']);
}


/** The message of an Error, or the given fallback for anything else. The single error-text helper. */
export const errorMessage = (error: unknown, fallback: string) => (error instanceof Error ? error.message : fallback);

export function apiConnectionMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 401) return 'Sign-in is required by the backend. Add a bearer token in Settings to continue.';
    if (error.status === 403) return 'This account does not have permission for this action.';
    return error.message;
  }
  if (error instanceof TypeError) return 'Cannot reach the OpenAgent backend. Start it at the configured API address.';
  return errorMessage(error, 'The backend request failed.');
}
