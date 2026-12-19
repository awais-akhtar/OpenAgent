import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { Answered } from "../../../../components/loadState";
import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { enc, apiConnectionMessage, type JsonRecord } from "../../../../api/client";
import { asRecord, recordsAt } from "../../../../api/records";
import { activeProject } from "../../../../api/projectContext";
import { apiPost, ActionResult } from '../../shared';

export function ScraperDueJobs({ data }: { data?: Record<string, JsonRecord> }) {
  const client = useQueryClient();
  const [consent, setConsent] = useState(false);
  const [feedback, setFeedback] = useState("");
  const cancelMutation = useMutation({
    mutationFn: (jobId: string) => apiPost<{ cancelled?: boolean; job?: { status?: string } }>(`/api/scraper/jobs/${enc(jobId)}/cancel`, { project: activeProject() }),
    onSuccess: async (result) => {
      setFeedback(result.cancelled === true
        ? "Schedule cancelled. The saved job history has been retained."
        : result.job?.status === "running"
          ? "This job is already running. Its current request was not interrupted."
          : `The schedule was not cancelled. Its current status is ${String(result.job?.status ?? "unknown")}. Refresh and try again if it is still pending.`);
      await client.invalidateQueries({ queryKey: advancedQueryKeys.route("scraper") });
    },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const mutation = useMutation({
    mutationFn: () => apiPost("/api/scraper/run-due", { project: activeProject() }),
    onSuccess: async () => { setFeedback("The backend processed its currently due scheduled jobs."); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("scraper") }); },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const jobs = recordsAt<JsonRecord>(data?.jobs, "jobs");
  return <section className="p-card"><div className="p-card-heading"><h3>Scheduled extraction jobs</h3><Answered quiet><span className="p-fixture">{jobs.length} backend records</span></Answered></div>
    <p className="caption">Pending jobs can be cancelled before their next run. Processing due jobs uses each saved network approval and server-side egress protections.</p>
    {jobs.length > 0 && <div className="p-record-sections" aria-label="Scheduled extraction jobs">{jobs.map((job, index) => {
      const id = String(job.id ?? "");
      const metadata = asRecord(job.metadata);
      const status = String(job.status ?? "unknown").toLowerCase();
      const label = String(metadata.label ?? job.url ?? "Scheduled extraction");
      const canCancel = ["scheduled", "awaiting_approval"].includes(status) && Boolean(id);
      return <article className="p-record-section" key={id || index} data-scraper-job-id={id}>
        <div className="row between"><strong>{label}</strong><span className={`tag ${status === "scheduled" ? "green" : status === "cancelled" ? "" : "orange"}`}>{status.replaceAll("_", " ")}</span></div>
        <p className="caption">{String(job.url ?? "URL unavailable")} · every {String(job.interval_hours ?? "—")} hours · next {String(job.next_run ?? "not reported")}</p>
        <p className="caption">{metadata.external_approved === true ? "Recurring external access approved" : "External access not approved"}{job.last_run ? ` · last run ${String(job.last_run)}` : " · not run yet"}</p>
        {canCancel && <button type="button" className="btn sm danger" aria-label={`Cancel scheduled extraction for ${label}`} disabled={cancelMutation.isPending} onClick={() => {
          if (!window.confirm(`Cancel the recurring extraction for "${label}"? The current project history will be retained.`)) return;
          setFeedback(""); cancelMutation.mutate(id);
        }}>{cancelMutation.isPending ? "Cancelling…" : "Cancel schedule"}</button>}
      </article>;
    })}</div>}
    {!jobs.length && <Answered><p className="muted small">No scheduled extraction jobs are stored for this project.</p></Answered>}
    <label className="row"><input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} />I authorize processing due jobs, which may fetch their configured URLs</label>
    <button type="button" className="btn primary" disabled={!consent || mutation.isPending || !jobs.some(job => String(job.status ?? "") === "scheduled")} onClick={() => { if (!window.confirm("Process all jobs currently due for this project, using each job's saved network policy?")) return; setFeedback(""); mutation.mutate(); }}>{mutation.isPending ? "Processing due jobs…" : "Process due jobs"}</button>
    {feedback && <p className="caption" role={mutation.isError || cancelMutation.isError ? "alert" : "status"}>{feedback}</p>}{mutation.data && <ActionResult route="scraper" result={mutation.data} />}
  </section>;
}
