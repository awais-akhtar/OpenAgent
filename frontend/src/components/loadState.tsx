import { createContext, useContext, type ReactNode } from "react";
import { ADVANCED_SECTION_ERROR, apiConnectionMessage } from "../api/client";

type ReadState = { isLoading: boolean; error?: unknown; data?: unknown };

/**
 * What to show in place of an empty state while reads are loading or after they
 * failed, so that "nothing here" is only claimed once a service has answered.
 * Returns null when the screen may speak for the data.
 */
export function loadState(...reads: ReadState[]) {
  if (reads.some((read) => read.isLoading)) return <p className="caption" role="status">Loading…</p>;
  const failed = reads.find((read) => read.error && read.data === undefined);
  return failed ? <p className="caption" role="alert">{apiConnectionMessage(failed.error)}</p> : null;
}

/** loadState for claims on a multi-section read: a failed section means an
 *  empty or zero value from it is unknown, not "none". */
export function claimState(read: ReadState) {
  const pending = loadState(read);
  if (pending) return pending;
  const failed = Object.values((read.data ?? {}) as Record<string, object | null>).some((section) => Boolean(section) && typeof section === "object" && ADVANCED_SECTION_ERROR in (section as object));
  return failed ? <p className="caption" role="alert">Part of this view could not be loaded.</p> : null;
}

/** The read behind a whole workspace, for panels that are only handed its data. */
export const ScreenRead = createContext<ReadState>({ isLoading: false });

/** Shows `children` (a claim that there is nothing, or a count) only once the
 *  screen's read has answered. `quiet` drops the claim without a message. */
export function Answered({ children, quiet = false }: { children: ReactNode; quiet?: boolean }) {
  const pending = claimState(useContext(ScreenRead));
  return <>{pending ? (quiet ? null : pending) : children}</>;
}
