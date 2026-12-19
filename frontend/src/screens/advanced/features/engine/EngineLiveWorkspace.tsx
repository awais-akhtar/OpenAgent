import { Activity, AlertCircle, Cpu, Database, FileClock, Layers3, Network } from "lucide-react";
import { apiConnectionMessage, type JsonRecord } from "../../../../api/client";
import { finiteNumber } from "../../../../api/records";
import { rowsOf, humanize } from '../../shared';

export function EngineLiveWorkspace({ tab, data, query }: { tab: string; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const status = data?.status ?? {};
  const hardwareResponse = data?.hardware ?? {};
  const profile = (hardwareResponse.profile && typeof hardwareResponse.profile === "object" ? hardwareResponse.profile : status.hardware_profile) as JsonRecord | undefined;
  const devices = rowsOf(profile?.devices);
  const backends = rowsOf(status.backends);
  const plans = rowsOf(data?.plans?.plans);
  const runs = rowsOf(data?.runs?.runs);
  const hardwareStatus = String(status.status ?? hardwareResponse.status ?? "Status unavailable");
  const formatMemory = (value: unknown) => finiteNumber(value) === null ? "Not reported" : `${value} GB`;
  const loadError = query.error ? apiConnectionMessage(query.error) : "";

  if (tab === "Overview") {
    const threads = profile?.cpu_threads;
    const availableRam = profile?.available_ram_gb;
    const acceleratorCount = devices.filter(device => String(device.kind ?? "").toLowerCase() !== "cpu").length;
    const inventory = status.inventory && typeof status.inventory === "object" ? status.inventory as JsonRecord : {};
    return <>
      <section className="p-engine-hero"><div><span className="p-eyebrow"><span className="p-eyebrow-dot" />Overview</span><h2>System capabilities</h2><p>Values below come from the connected adaptive engine. No performance estimate is shown unless the service reports one.</p></div><div className="p-engine-art"><Cpu className="icon xl" aria-hidden="true"/><span>{hardwareStatus}</span></div></section>
      {loadError && <p className="p-note" role="alert"><AlertCircle className="icon sm" aria-hidden="true"/>{loadError}</p>}
      {query.isLoading && <p className="p-note" role="status"><Activity className="icon sm" aria-hidden="true"/>Loading adaptive engine data…</p>}
      <section className="p-card"><div className="p-card-heading"><h3>Compute overview</h3><span className="p-fixture">Backend reported</span></div><div className="p-metrics-grid"><div className="p-stat"><Cpu className="p-stat-icon icon" aria-hidden="true"/><small>CPU threads</small><strong>{typeof threads === "number" ? threads : "—"}</strong><span>{typeof threads === "number" ? "Reported by hardware profile" : "Not reported"}</span></div><div className="p-stat"><Database className="p-stat-icon icon" aria-hidden="true"/><small>Available memory</small><strong>{formatMemory(availableRam)}</strong><span>{typeof availableRam === "number" ? "Reported by hardware profile" : "Not reported"}</span></div><div className="p-stat"><Network className="p-stat-icon icon" aria-hidden="true"/><small>Accelerators</small><strong>{profile?.devices ? acceleratorCount : "—"}</strong><span>{profile?.devices ? "Devices reported by hardware profile" : "Not reported"}</span></div></div>
        {Object.keys(inventory).length > 0 && <div className="demo-stats-grid section-space">{Object.entries(inventory).map(([key, value]) => <div key={key}><strong>{String(value)}</strong><small>{humanize(key)}</small></div>)}</div>}
        <div className="p-card-heading section-space"><h3>Hardware availability</h3></div>{typeof profile?.platform === "string" && profile.platform && <p className="caption">{profile.platform} · {formatMemory(profile.total_ram_gb)} total memory</p>}{devices.length ? devices.map((device, index) => <article className="p-item" key={String(device.id ?? index)}><div className="square-icon"><Cpu className="icon sm" aria-hidden="true"/></div><div className="p-item-copy"><strong>{String(device.name ?? device.id ?? "Hardware device")}</strong><small>{[device.kind, device.vendor, formatMemory(device.memory_gb), device.estimate_source].filter(value => value !== undefined && value !== "Not reported").map(String).join(" · ") || "No additional device details reported"}</small></div><span className={`tag ${device.available === true ? "green" : device.available === false ? "red" : ""}`}>{device.available === true ? "Available" : device.available === false ? "Unavailable" : "Status not reported"}</span></article>) : !query.isLoading && <div className="p-empty" role="status"><Cpu className="icon lg" aria-hidden="true"/><h3>No hardware devices reported</h3><p>The connected hardware profile did not include device records.</p></div>}
        {backends.length > 0 && <><div className="p-card-heading section-space"><h3>Compute backends</h3></div>{backends.map((backend, index) => <article className="p-item" key={`${String(backend.id ?? backend.name ?? "backend")}-${index}`}><div className="square-icon"><Network className="icon sm" aria-hidden="true"/></div><div className="p-item-copy"><strong>{String(backend.name ?? backend.id ?? "Backend")}</strong><small>{String(backend.status ?? backend.version ?? "Capabilities reported by service")}</small></div><span className="tag">{String(backend.available === true ? "Available" : backend.available === false ? "Unavailable" : "Reported")}</span></article>)}</>}
      </section>
    </>;
  }

  const title = tab === "Hardware" ? "Hardware availability" : tab === "Jobs" ? "Recent execution jobs" : "Execution plans";
  const records = tab === "Hardware" ? devices : tab === "Jobs" ? runs : plans;
  const RecordIcon = tab === "Jobs" ? Activity : tab === "Plans" ? Layers3 : Cpu;
  return <>
    <section className="p-engine-hero"><div><span className="p-eyebrow"><span className="p-eyebrow-dot" />{tab}</span><h2>{tab === "Jobs" ? "Execution jobs" : tab === "Plans" ? "Execution plans" : "System capabilities"}</h2><p>{tab === "Jobs" ? "Execution records returned by the adaptive engine." : tab === "Plans" ? "Saved workload plans returned by the adaptive engine." : "Hardware details reported by the adaptive engine."}</p></div><div className="p-engine-art"><Cpu className="icon xl" aria-hidden="true"/><span>{hardwareStatus}</span></div></section>
    {loadError && <p className="p-note" role="alert"><AlertCircle className="icon sm" aria-hidden="true"/>{loadError}</p>}
    {query.isLoading && <p className="p-note" role="status"><Activity className="icon sm" aria-hidden="true"/>Loading {tab.toLowerCase()}…</p>}
    <section className="p-card"><div className="p-card-heading"><h3>{title}</h3><span className="p-fixture">{records.length} backend records</span></div>
      {tab === "Hardware" && profile && <p className="caption">{String(profile.platform ?? "Platform not reported")} · {formatMemory(profile.total_ram_gb)} total memory · {typeof profile.cpu_threads === "number" ? `${profile.cpu_threads} CPU threads` : "CPU threads not reported"}</p>}
      {records.length ? records.map((record, index) => {
        const heading = String(record.name ?? record.task ?? record.label ?? record.id ?? `${tab.slice(0, -1)} ${index + 1}`);
        const meta = tab === "Hardware"
          ? [record.kind, record.vendor, formatMemory(record.memory_gb), record.estimate_source].filter(value => value !== undefined && value !== "Not reported").map(String).join(" · ")
          : tab === "Jobs"
            ? [record.mode, `Rounds ${String(record.rounds ?? "not reported")}`, record.approved === true ? "Approved" : record.approved === false ? "Not approved" : "Approval not reported", record.completed_at ? `Completed ${String(record.completed_at)}` : ""].filter(Boolean).join(" · ")
            : [record.status, record.model, record.device, record.updated_at].filter(value => value !== undefined && value !== "").map(String).join(" · ");
        const state = String(record.status ?? (record.available === true ? "Available" : record.available === false ? "Unavailable" : "Status not reported"));
        return <article className="p-item" key={String(record.id ?? index)}><div className="square-icon"><RecordIcon className="icon sm" aria-hidden="true"/></div><div className="p-item-copy"><strong>{heading}</strong><small>{meta || "No additional details reported"}</small>{tab === "Jobs" && typeof record.error === "string" && record.error && <small role="alert">{record.error}</small>}{tab === "Jobs" && typeof record.final_output === "string" && record.final_output && <small>{record.final_output}</small>}</div><span className={`tag ${["completed", "success", "available", "ready"].includes(state.toLowerCase()) ? "green" : ["failed", "error", "unavailable"].includes(state.toLowerCase()) ? "red" : ""}`}>{state}</span></article>;
      }) : !query.isLoading && <div className="p-empty" role="status"><FileClock className="icon lg" aria-hidden="true"/><h3>{tab === "Hardware" ? "No hardware devices reported" : tab === "Jobs" ? "No execution jobs returned" : "No execution plans returned"}</h3><p>{tab === "Hardware" ? "The connected hardware profile did not include device records." : tab === "Jobs" ? "The adaptive engine has no execution records for this project." : "The adaptive engine has no saved plans for this project."}</p></div>}
    </section>
  </>;
}
