import { activeProject } from "../../../../api/projectContext";
import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { enc, apiConnectionMessage, apiGet, type JsonRecord } from "../../../../api/client";
import { finiteNumber } from "../../../../api/records";
import { apiPost, rowsOf } from "../../shared";

// GAP-009: experiments run in software on the backend's simulated laboratory.
// Every result here is simulated; nothing in this panel reaches hardware.

const RUNS = "science-experiment-runs";
const ACTIVE = new Set(["queued", "running", "retrying"]);

type Measurement = { condition: number; settings: Record<string, number>; peak_wavelength_nm: number; peak_absorbance: number; saturated: boolean };

function number(value: unknown, digits = 3): string {
  const finite = finiteNumber(value);
  return finite === null ? "—" : finite.toFixed(digits).replace(/\.?0+$/, "");
}

function RunRecord({ run }: { run: JsonRecord }) {
  const measurements = rowsOf(run.measurements) as unknown as Measurement[];
  const analysis = (run.analysis ?? {}) as { varied?: string[]; findings?: string[] };
  const varied = analysis.varied ?? [];
  const proposal = run.proposal as JsonRecord | null | undefined;
  const columns = `56px repeat(${varied.length}, minmax(0, 1fr)) 110px 110px 92px`;
  return <article className="p-record-section">
    <strong>{String(proposal?.goal || `${String(run.planned_conditions ?? "?")} conditions`)}</strong>
    <p className="caption">Simulated · {String(run.status)} · {String(run.measured_conditions)} of {String(run.planned_conditions)} measured · {String(run.created_at ?? "")}</p>
    {(analysis.findings ?? []).map(finding => <p className="caption" key={finding}>{finding}</p>)}
    {measurements.length > 0 && <div className="p-table" role="table" aria-label="Simulated measurements">
      <div className="p-table-head" role="row" style={{ gridTemplateColumns: columns }}>
        <span role="columnheader">#</span>{varied.map(name => <span role="columnheader" key={name}>{name}</span>)}
        <span role="columnheader">Peak (nm)</span><span role="columnheader">Peak absorbance</span><span role="columnheader">Detector</span>
      </div>
      {measurements.map(item => <div className="p-table-row" role="row" key={item.condition} style={{ gridTemplateColumns: columns }}>
        <span role="cell">{item.condition}</span>{varied.map(name => <span role="cell" key={name}>{number(item.settings?.[name])}</span>)}
        <span role="cell">{number(item.peak_wavelength_nm, 1)}</span><span role="cell">{number(item.peak_absorbance)}</span>
        <span role="cell">{item.saturated ? "Saturated" : "In range"}</span>
      </div>)}
    </div>}
    <details><summary>Provenance</summary>
      <p className="caption">{String(run.instrument)} · model {String(run.model)} · code {String(run.code_sha256 ?? "").slice(0, 12)}</p>
      <code className="caption">{JSON.stringify({ fixed: run.fixed, conditions: run.conditions, proposal: proposal?.id ?? null })}</code>
    </details>
  </article>;
}

export function SimulatedExperimentRuns() {
  const client = useQueryClient();
  const project = activeProject();
  const [source, setSource] = useState("");
  const [conditions, setConditions] = useState('[{"concentration_mM": 1}, {"concentration_mM": 2}, {"concentration_mM": 4}]');
  const [fixed, setFixed] = useState<Record<string, string>>({ temperature_c: "25", path_length_mm: "10", integration_ms: "200" });
  const [jobId, setJobId] = useState("");
  const [feedback, setFeedback] = useState("");
  const [failure, setFailure] = useState("");
  const lab = useQuery({ queryKey: ["science-lab"], queryFn: ({ signal }) => apiGet<JsonRecord>("/api/science/lab", signal), staleTime: 300_000 });
  const proposals = useQuery({ queryKey: ["science-proposals-for-runs", project], queryFn: ({ signal }) => apiGet<JsonRecord>(`/api/science/experiments?project=${enc(project)}`, signal) });
  const runs = useQuery({ queryKey: [RUNS, project], queryFn: ({ signal }) => apiGet<JsonRecord>(`/api/science/experiments/runs?project=${enc(project)}`, signal) });
  const job = useQuery({
    queryKey: ["science-experiment-job", project, jobId],
    queryFn: ({ signal }) => apiGet<JsonRecord>(`/api/science/experiments/runs/job?project=${enc(project)}&id=${enc(jobId)}`, signal),
    enabled: Boolean(jobId),
    refetchInterval: query => ACTIVE.has(String((query.state.data?.job as JsonRecord | undefined)?.state ?? "queued")) ? 1_000 : false,
  });
  const state = String((job.data?.job as JsonRecord | undefined)?.state ?? "");
  const limits = rowsOf(lab.data?.limits);
  const fixedFields = limits.filter(item => ["temperature_c", "path_length_mm", "integration_ms", "points", "seed"].includes(String(item.name)));

  const start = useMutation({
    mutationFn: () => {
      const settings = Object.fromEntries(Object.entries(fixed).filter(([, value]) => value.trim() !== "").map(([key, value]) => [key, Number(value)]));
      if (source) return apiPost("/api/science/experiments/run", { project, proposal_id: source, fixed: settings });
      let parsed: unknown;
      try { parsed = JSON.parse(conditions); } catch { throw new Error("Conditions must be a JSON list of objects."); }
      return apiPost("/api/science/experiments/run", { project, conditions: parsed, fixed: settings });
    },
    onSuccess: result => { setFailure(""); setFeedback("Experiment queued on the simulated instrument."); setJobId(String((result.job as JsonRecord | undefined)?.id ?? "")); },
    onError: error => { setFeedback(""); setFailure(apiConnectionMessage(error)); },
  });
  const cancel = useMutation({
    mutationFn: () => apiPost("/api/science/experiments/runs/cancel", { project, job_id: jobId }),
    onSuccess: async () => { await client.invalidateQueries({ queryKey: ["science-experiment-job", project, jobId] }); },
    onError: error => setFailure(apiConnectionMessage(error)),
  });
  // When the run settles, say how it ended and show its record.
  useEffect(() => {
    if (!jobId || !state || ACTIVE.has(state)) return;
    setFeedback(state === "completed" ? "Simulated experiment finished." : `Simulated experiment ${state}; measurements already taken were kept.`);
    void client.invalidateQueries({ queryKey: [RUNS, project] });
  }, [client, jobId, project, state]);
  const savedProposals = rowsOf(proposals.data?.experiments);
  const recorded = rowsOf(runs.data?.runs);
  const progress = finiteNumber((job.data?.job as JsonRecord | undefined)?.progress) ?? 0;

  return <section className="p-card" id="science-simulated-experiments" aria-live="polite">
    <div className="p-card-heading"><h3>Simulated experiments</h3><span className="p-fixture">Software simulation · no hardware</span></div>
    <p className="caption">{lab.data ? `${String(lab.data.instrument)} (${String(lab.data.model)}). Absorbance follows Beer-Lambert; the band shifts with temperature; the detector saturates at ${String(lab.data.detector_limit)} absorbance.` : lab.isError ? apiConnectionMessage(lab.error) : "Loading the simulated laboratory…"}</p>
    {limits.length > 0 && <details><summary>Safety limits</summary><ul>{limits.map(item => <li className="caption" key={String(item.name)}>{String(item.description)} ({String(item.name)}): {String(item.low)}–{String(item.high)} {String(item.unit)}</li>)}</ul><p className="caption">A run with any condition outside these limits is refused before it starts.</p></details>}
    <form className="section-space" onSubmit={event => { event.preventDefault(); setFeedback(""); setFailure(""); start.mutate(); }}>
      <label className="demo-form-field">Conditions from<select className="select" value={source} onChange={event => setSource(event.target.value)}>
        <option value="">Conditions entered below</option>
        {savedProposals.map(item => <option key={String(item.id)} value={String(item.id)}>Saved proposal: {String(item.goal || item.title || item.id)}</option>)}
      </select></label>
      {!source && <label className="demo-form-field">Conditions (JSON list)<textarea className="input" rows={3} value={conditions} onChange={event => setConditions(event.target.value)} required /></label>}
      <div className="p-form-grid">{fixedFields.map(item => <label className="demo-form-field" key={String(item.name)}>{String(item.description)}{item.unit ? ` (${String(item.unit)})` : ""}
        <input className="input" type="number" min={Number(item.low)} max={Number(item.high)} step={item.integer ? 1 : "any"} placeholder={String(item.default)}
          value={fixed[String(item.name)] ?? ""} onChange={event => setFixed(current => ({ ...current, [String(item.name)]: event.target.value }))} /></label>)}</div>
      <div className="row"><button className="btn primary" disabled={start.isPending || ACTIVE.has(state)}>{start.isPending ? "Checking limits…" : "Run simulated experiment"}</button>
        {jobId && ACTIVE.has(state) && <button type="button" className="btn" disabled={cancel.isPending} onClick={() => cancel.mutate()}>Cancel run</button>}</div>
    </form>
    {jobId && state && <div aria-label="Run progress"><div className="p-progress"><span style={{ width: `${Math.max(0, Math.min(100, progress))}%` }} /></div><p className="caption">{state} · {String((job.data?.job as JsonRecord | undefined)?.progress_message ?? "")}</p></div>}
    {feedback && <p className="caption" role="status">{feedback}</p>}
    {failure && <p className="caption" role="alert">{failure}</p>}
    <h4 className="section-space">Recorded runs</h4>
    {runs.isError ? <p className="caption" role="alert">{apiConnectionMessage(runs.error)}</p>
      : !recorded.length ? <p className="muted small">No simulated experiments have been run for this project.</p>
      : <div className="p-record-sections">{recorded.map(run => <RunRecord run={run} key={String(run.id)} />)}</div>}
  </section>;
}
