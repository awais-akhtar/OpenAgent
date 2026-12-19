/** Merge a page fetched after a cursor with events received while it was in flight. */
export function mergeEventPage(previous: Record<string, unknown>[], incoming: Record<string, unknown>[], cursor: string) {
  const anchor = cursor ? previous.findIndex(event => event.id === cursor) : -1;
  const prefix = previous.slice(0, anchor + 1);
  const tail = previous.slice(anchor + 1);
  const records = new Map<string, Record<string, unknown>>();
  for (const event of [...prefix, ...incoming, ...tail]) {
    if (typeof event.id === 'string' && event.id) records.set(event.id, event);
  }
  const events = [...records.values()];
  return { events, cursor: events.length ? String(events[events.length - 1].id) : cursor };
}
