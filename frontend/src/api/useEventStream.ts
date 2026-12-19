import { useEffect, useRef, useState } from 'react';
import { enc, apiStreamGet, type StreamEvent } from './client';

const RECONNECT_MIN_MS = 1000;
const RECONNECT_MAX_MS = 30_000;

type Options = {
  /** Stream endpoint without the resume cursor; an empty path keeps the stream closed. */
  path: string;
  /** Open the stream only while the subject is running. */
  active: boolean;
  /** The id of the last event already shown, so a (re)connection resumes after it. */
  getCursor: () => string;
  /** One recorded event of the subject, in order. */
  onEvent: (event: StreamEvent) => void;
  /** The subject finished (or the stream ended for good). */
  onEnd?: (event: StreamEvent) => void;
};

/**
 * Follow a backend event log live over Server-Sent Events.
 *
 * `connected` is true only while frames are actually flowing. The caller keeps its
 * polling query and turns it off while connected, so a stream that cannot open, drops,
 * or fails falls back to polling by itself. A stream that the backend ends because of
 * its duration limit (`reconnect: true`) is reopened from the last event received.
 */
export function useEventStream({ path, active, getCursor, onEvent, onEnd }: Options): { connected: boolean } {
  const [connected, setConnected] = useState(false);
  const [credentialRevision, setCredentialRevision] = useState(0);
  const handlers = useRef({ path, active, getCursor, onEvent, onEnd });
  handlers.current = { path, active, getCursor, onEvent, onEnd };

  useEffect(() => {
    if (!path || !active) { setConnected(false); return undefined; }
    setConnected(false);
    const controller = new AbortController();
    let cancelled = false;
    let delay = 0;
    let wake: (() => void) | undefined;
    const pause = (ms: number) => new Promise<void>(resolve => { const t = setTimeout(resolve, ms); wake = () => { clearTimeout(t); resolve(); }; });
    const credentialsChanged = () => {
      // The open response was authorized with the previous token. Stop it now,
      // before React's next render can replace the effect.
      cancelled = true;
      controller.abort();
      wake?.();
      setConnected(false);
      setCredentialRevision(revision => revision + 1);
    };
    window.addEventListener('openagent-api-credentials-changed', credentialsChanged);

    const run = async () => {
      while (!cancelled) {
        if (handlers.current.path !== path || !handlers.current.active) return;
        let reconnect = false;
        let flowed = false;
        try {
          const cursor = handlers.current.getCursor();
          const url = cursor ? `${path}${path.includes('?') ? '&' : '?'}after=${enc(cursor)}` : path;
          await apiStreamGet(url, frame => {
            // A previous subject may still deliver a final frame between the
            // next render and this effect's cleanup. Keep it out of the new
            // subject's handlers and event cursor.
            if (cancelled || controller.signal.aborted || handlers.current.path !== path || !handlers.current.active) return;
            if (frame.event === 'stream_started') { setConnected(true); return; }
            if (frame.event === 'stream_ended') {
              reconnect = frame.reconnect === true;
              if (!reconnect) handlers.current.onEnd?.(frame);
              return;
            }
            flowed = true;
            handlers.current.onEvent(frame);
          }, controller.signal);
        } catch {
          // Aborted on unmount, or the stream failed: polling takes over.
          reconnect = false;
        }
        if (cancelled) return;
        setConnected(false);
        if (!reconnect) return;
        // Bounded exponential backoff for repeated reconnects: 1 s doubling to 30 s; a stream that delivered frames resets it and reopens at once.
        if (flowed) { delay = 0; continue; }
        delay = Math.min(Math.max(delay * 2, RECONNECT_MIN_MS), RECONNECT_MAX_MS);
        await pause(delay);
      }
    };
    void run();
    return () => { window.removeEventListener('openagent-api-credentials-changed', credentialsChanged); cancelled = true; controller.abort(); wake?.(); };
  }, [path, active, credentialRevision]);

  return { connected };
}
