import { Answered } from "../../../../components/loadState";
import { FileClock } from "lucide-react";
import { type JsonRecord } from "../../../../api/client";

export function FactSourceList({ sources }: { sources: JsonRecord[] }) {
  if (sources.length === 0) return <Answered><p className="caption">No provenance sources were recorded for this fact.</p></Answered>;
  return <ul className="p-list">{sources.map((source, index) => <li className="p-list-row" key={String(source.id ?? index)}>
    <span className="square-icon sm"><FileClock className="icon sm" aria-hidden="true" /></span>
    <div className="flex1">
      <strong>{String(source.source_type ?? "source")}</strong>
      <small className="muted">{String(source.source_reference ?? "No reference recorded")}</small>
    </div>
    <span className="p-fixture">confidence {String(source.confidence ?? "—")}</span>
  </li>)}</ul>;
}
