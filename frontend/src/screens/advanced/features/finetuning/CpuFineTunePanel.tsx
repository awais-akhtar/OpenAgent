import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { enc, apiConnectionMessage, errorMessage, type JsonRecord } from "../../../../api/client";
import { apiGet, apiPost } from '../../shared';
import { activeProject } from '../../../../api/projectContext';

export function CpuFineTunePanel({ jobs, runtimeAvailable = true }: { jobs: JsonRecord[]; runtimeAvailable?: boolean }) {
  const queryClient = useQueryClient();
  const [jobId, setJobId] = useState("");
  const [modelDir, setModelDir] = useState("");
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState("");
  const [polling, setPolling] = useState(false);
  const [status, setStatus] = useState<JsonRecord | null>(null);
  const [pollJobId, setPollJobId] = useState("");
  const [cancelling, setCancelling] = useState(false);

  // This endpoint is polled status, not an event stream. Stop timers when this
  // panel unmounts or a different job is selected.
  useEffect(() => {
    if (!polling || !pollJobId) return;
    let active = true;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const result = await apiGet<JsonRecord>(`/api/finetune/jobs/${enc(pollJobId)}/stream-status?project=${enc(activeProject())}`);
        
        if (!active) return;
        setStatus(result);
        const current = String(result.status ?? "");
        if (["running", "queued", "cancelling"].includes(current)) timer = window.setTimeout(() => void tick(), 3000);
        else {
          setPolling(false);
          // A finished job changes the jobs list: refresh it now instead of at the next 30 s poll.
          void queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("finetune") });
        }
      } catch (error) {
        if (!active) return;
        setStartError(apiConnectionMessage(error));
        setPolling(false);
      }
    };
    timer = window.setTimeout(() => void tick(), 1000);
    return () => { active = false; if (timer !== undefined) window.clearTimeout(timer); };
  }, [polling, pollJobId, queryClient]);

  const pollStatus = (id: string) => {
    setPollJobId(id);
    setPolling(true);
  };

  const handleStart = (event: React.FormEvent) => {
    event.preventDefault();
    if (!jobId.trim() || !modelDir.trim() || jobs.find(job => String(job.id ?? "") === jobId)?.status !== "queued") return;
    if (!window.confirm("Start the local CPU worker for this queued job? It uses approximate tokenization and LoRA updates; verify the model format and resource use first.")) return;
    setStarting(true);
    setStartError("");
    setStatus(null);
    const captured = jobId;
    apiPost(`/api/finetune/jobs/${enc(captured)}/run-cpu`, { model_dir: modelDir.trim(), project: activeProject() })
      .then(() => { setStarting(false); pollStatus(captured); })
      .catch((err: unknown) => { setStarting(false); setStartError(errorMessage(err, String(err))); });
  };

  const cancelTraining = async () => {
    if (!pollJobId || !["queued", "running", "cancelling"].includes(String(status?.status ?? "")) || cancelling) return;
    if (!window.confirm("Request cancellation at the training worker's next safe checkpoint?")) return;
    setCancelling(true);
    setStartError("");
    try {
      const result = await apiPost<JsonRecord>(`/api/finetune/jobs/${enc(pollJobId)}/cancel`, { project: activeProject() });
      if (result.job && typeof result.job === "object") setStatus(result.job as JsonRecord);
      pollStatus(pollJobId);
    } catch (error) {
      setStartError(apiConnectionMessage(error));
    } finally {
      setCancelling(false);
    }
  };

  const progressFraction = Math.max(0, Math.min(1, Number(status?.progress ?? 0)));
  const progressPct = Math.round(progressFraction * 100);
  const currentLoss = Number(status?.current_loss ?? 0);
  const checkpointCount = Array.isArray(status?.checkpoints) ? (status.checkpoints as unknown[]).length : 0;
  const jobStatus = String(status?.status ?? "");
  const isTerminal = ["completed", "failed", "cancelled"].includes(jobStatus);

  const selectableJobs = jobs;
  const selectedJob = selectableJobs.find(job => String(job.id ?? "") === jobId);
  const selectedJobStatus = String(selectedJob?.status ?? "");

  return (
    <section className="p-card">
      <div className="p-card-heading">
        <h3>CPU streaming fine-tune</h3>
      <span className="p-fixture">Uses the local CPU worker</span>
      </div>
      <p className="caption">
        Starts the configured local CPU worker for a queued job. The current worker uses bounded, approximate
        tokenization and LoRA updates; validate its compatibility and resource use with a disposable model before
        relying on its output. It is not a substitute for a model-family-specific training runtime.
      </p>
      <form onSubmit={handleStart}>
        <label className="demo-form-field">
          Job
          <select className="select" value={jobId} onChange={(e) => setJobId(e.target.value)} required>
            <option value="">Select a job to start or inspect</option>
            {selectableJobs.map((j, i) => (
              <option key={String(j.id ?? i)} value={String(j.id ?? "")}>
                {String(j.base_model ?? j.id ?? "Job")} ({String(j.status ?? "")})
              </option>
            ))}
          </select>
        </label>
        <label className="demo-form-field">
          Model directory
          <input
            className="input"
            type="text"
            value={modelDir}
            onChange={(e) => setModelDir(e.target.value)}
            placeholder="C:\models\llama-3-8b  or  /models/mistral-7b"
            required
          />
        </label>
        <p className="caption">Local model directory must contain config.json and compatible weights (.safetensors or PyTorch binary).</p>
        <button className="btn primary" type="submit" disabled={!runtimeAvailable || starting || polling || selectedJobStatus !== "queued" || !modelDir.trim()}>
          {starting ? "Starting…" : polling && selectedJobStatus === "queued" ? "Running…" : "Start CPU fine-tune"}
        </button>
        {selectedJob && selectedJobStatus !== "queued" && <button className="btn" type="button" disabled={polling} onClick={() => { setStatus(selectedJob); pollStatus(jobId); }}>Monitor selected job</button>}
      </form>
      {!runtimeAvailable && <p className="caption" role="status">CPU training is unavailable in this backend: PyTorch is not installed.</p>}
      {startError && <p className="caption" role="alert" style={{color:"var(--color-error,#c00)"}}>{startError}</p>}
      {status && (
        <div style={{marginTop:"1rem"}}>
          <div className="row between" style={{marginBottom:"0.5rem"}}>
            <strong>Backend-reported progress</strong>
            <span className="caption">
              {jobStatus}{polling && !isTerminal ? " · updating…" : ""}
            </span>
          </div>
          <progress
            value={progressPct}
            max={100}
            style={{width:"100%",display:"block"}}
            aria-label={`Fine-tune progress ${progressPct}%`}
          />
          <p className="caption" style={{marginTop:"0.25rem"}}>
            {progressPct}% complete
            {currentLoss > 0 ? ` · loss ${currentLoss.toFixed(4)}` : ""}
            {checkpointCount > 0 ? ` · ${checkpointCount} checkpoint${checkpointCount !== 1 ? "s" : ""} saved` : ""}
          </p>
          {isTerminal && (
            <p className="caption" role="status">
              {jobStatus === "completed" ? status.output_adapter_id ? "Training complete. Adapter registered in Results tab." : "Training finished; no adapter registration was reported." : `Job ended with status: ${jobStatus}`}
              {jobStatus === "failed" && status.error_message ? ` ${String(status.error_message)}` : ""}
            </p>
          )}
          {["queued", "running", "cancelling"].includes(jobStatus) && <button className="btn danger sm" type="button" onClick={() => void cancelTraining()} disabled={cancelling || jobStatus === "cancelling"}>{cancelling || jobStatus === "cancelling" ? "Cancellation requested…" : "Cancel training"}</button>}
        </div>
      )}
    </section>
  );
}
