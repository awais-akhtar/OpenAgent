import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { enc, apiConnectionMessage, apiGet, type JsonRecord } from "../../../../api/client";
import { recordsAt } from "../../../../api/records";
import { activeProject } from "../../../../api/projectContext";

/** A preference signal with a "Why?" control listing the interactions that taught it. */
export function PreferenceWhy({ topic }: { topic: string }) {
  const [open, setOpen] = useState(false);
  const project = activeProject();
  const query = useQuery({
    queryKey: ["twin", "preference-sources", project, topic],
    queryFn: ({ signal }) => apiGet<JsonRecord>(`/api/twin/preferences/${enc(topic)}/sources?project=${enc(project)}`, signal),
    enabled: open,
    retry: false,
  });
  const sources = recordsAt(query.data, "sources");
  return <span className="preference-why">
    <strong>{topic}</strong>{" "}
    <button type="button" className="btn sm" aria-expanded={open} aria-label={`Why does the twin prefer ${topic}?`} onClick={() => setOpen(current => !current)}>{open ? "Hide" : "Why?"}</button>
    {open && (query.isLoading ? <span className="caption" role="status"> Loading…</span>
      : query.isError ? <span className="caption" role="alert"> {apiConnectionMessage(query.error)}</span>
      : <span className="caption" role="status"> Learned from {String(query.data?.source_count ?? sources.length)} interaction{Number(query.data?.source_count ?? sources.length) === 1 ? "" : "s"}: {sources.map(item => `${String(item.kind)} · ${String(item.created_at)}`).join("; ") || "none recorded"}</span>)}
  </span>;
}
