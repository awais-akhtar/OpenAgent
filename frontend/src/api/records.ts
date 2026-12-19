/** Safe narrowing helpers for JSON payloads returned by the backend. */
export type JsonRecord = Record<string, unknown>;

export function isJsonRecord(value: unknown): value is JsonRecord {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

export function asRecord(value: unknown): JsonRecord {
  return isJsonRecord(value) ? value : {};
}

export function asRecords<T extends JsonRecord = JsonRecord>(value: unknown): T[] {
  return Array.isArray(value) ? value.filter(isJsonRecord) as T[] : [];
}

export function recordsAt<T extends JsonRecord = JsonRecord>(payload: unknown, ...keys: string[]): T[] {
  if (Array.isArray(payload)) return asRecords<T>(payload);
  if (!isJsonRecord(payload)) return [];
  for (const key of keys) {
    const value = payload[key];
    if (Array.isArray(value)) return asRecords<T>(value);
  }
  return [];
}

export function recordAt<T extends JsonRecord = JsonRecord>(payload: unknown, key: string): T | null {
  if (!isJsonRecord(payload)) return null;
  const value = payload[key];
  return isJsonRecord(value) ? value as T : null;
}

/** A finite number, or null for anything else (strings, NaN, Infinity, missing). */
export function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/**
 * The model name to send with a request. A provider with no inventory lists only
 * its configured default, and that may be a model file path the backend cut down
 * to its file name for this account. Sending nothing selects the same model.
 */
export function requestModel(provider: JsonRecord | undefined, model: string): string | undefined {
  if (!model || (provider && !Array.isArray(provider.installed_models) && provider.default_model === model)) return undefined;
  return model;
}
