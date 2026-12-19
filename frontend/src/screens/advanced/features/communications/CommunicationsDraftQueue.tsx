import { activeProject } from '../../../../api/projectContext';
import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { Answered } from "../../../../components/loadState";
import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Mail, Shield } from "lucide-react";
import { apiConnectionMessage, type JsonRecord } from "../../../../api/client";
import { rowsOf, apiPost, EmptyState } from '../../shared';

export function CommunicationsDraftQueue({ data }: { data?: Record<string, JsonRecord> }) {
  const queryClient = useQueryClient();
  const drafts = rowsOf(data?.drafts?.drafts);
  const approvals = rowsOf(data?.approvals?.approvals);
  const [selectedDraftId, setSelectedDraftId] = useState("");
  const [selectedApprovalId, setSelectedApprovalId] = useState("");
  const [confirmSend, setConfirmSend] = useState(false);
  const [scheduleAt, setScheduleAt] = useState("");
  const [feedback, setFeedback] = useState("");
  const [recipient, setRecipient] = useState("");
  const [subject, setSubject] = useState("");
  const [body, setBody] = useState("");
  const [draftValidationError, setDraftValidationError] = useState(false);
  const [savedDraft, setSavedDraft] = useState<JsonRecord | null>(null);
  const credentialEpoch = useRef(0);
  useEffect(() => {
    const clearAccountDraft = () => {
      credentialEpoch.current += 1;
      setSavedDraft(null);
      setSelectedDraftId("");
      setSelectedApprovalId("");
      setConfirmSend(false);
      setRecipient("");
      setSubject("");
      setBody("");
      setFeedback("");
    };
    window.addEventListener("openagent-api-credentials-changed", clearAccountDraft);
    return () => window.removeEventListener("openagent-api-credentials-changed", clearAccountDraft);
  }, []);
  const visibleDrafts = useMemo(
    () => savedDraft && !drafts.some((draft) => String(draft.id ?? "") === String(savedDraft.id ?? ""))
      ? [savedDraft, ...drafts]
      : drafts,
    [drafts, savedDraft],
  );
  const selectedDraft = visibleDrafts.find((draft) => String(draft.id ?? "") === selectedDraftId) ?? visibleDrafts[0];
  const approval = approvals.find((item) => String(item.id ?? "") === selectedApprovalId && String(item.draft_id ?? "") === String(selectedDraft?.id ?? ""))
    ?? approvals.find((item) => String(item.draft_id ?? "") === String(selectedDraft?.id ?? "") && item.status === "pending")
    ?? approvals.find((item) => String(item.draft_id ?? "") === String(selectedDraft?.id ?? "") && item.status === "approved");
  const refresh = () => queryClient.invalidateQueries({ queryKey: advancedQueryKeys.tab("communications", "Drafts") });
  const createDraft = useMutation({
    mutationFn: async () => {
      const epoch = credentialEpoch.current;
      const result = await apiPost<{ draft?: JsonRecord }>("/api/communication/drafts", {
        platform: "email",
        recipients: recipient.split(/[;,]/).map(value => value.trim()).filter(Boolean),
        subject: subject.trim(),
        body: body.trim(),
        project: activeProject(),
      });
      return { result, epoch };
    },
    onSuccess: async ({ result, epoch }) => {
      if (epoch !== credentialEpoch.current) return;
      const created = result.draft;
      if (created?.id) {
        setSavedDraft(created);
        setSelectedDraftId(String(created.id));
      }
      setRecipient(""); setSubject(""); setBody(""); setConfirmSend(false);
      setFeedback("Draft saved by the backend. It has not been sent.");
      await refresh();
    },
    onError: error => setFeedback(apiConnectionMessage(error)),
  });
  const request = useMutation({
    mutationFn: () => apiPost("/api/communication/send/request-approval", { draft_id: String(selectedDraft?.id ?? ""), reason: "User requested this draft to be reviewed for sending.", project: activeProject() }),
    onSuccess: async (result) => {
      const next = result.approval as JsonRecord | undefined;
      setSelectedApprovalId(typeof next?.id === "string" ? next.id : "");
      setConfirmSend(false);
      setFeedback("Approval request recorded by the backend.");
      await refresh();
    },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const resolve = useMutation({
    mutationFn: (approved: boolean) => apiPost("/api/communication/send/resolve", { approval_id: String(approval?.id ?? ""), approved, project: activeProject() }),
    onSuccess: async (result) => {
      const resolved = result.approval as JsonRecord | undefined;
      setSelectedApprovalId(typeof resolved?.id === "string" ? resolved.id : String(approval?.id ?? ""));
      setConfirmSend(false);
      setFeedback(`Backend approval status: ${String(resolved?.status ?? "response received")}.`);
      await refresh();
    },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const send = useMutation({
    mutationFn: () => apiPost("/api/communication/send", { draft_id: String(selectedDraft?.id ?? ""), approval_id: String(approval?.id ?? ""), project: activeProject(), allow_external: true }),
    onSuccess: async (result) => {
      setConfirmSend(false);
      setFeedback((result.sent as JsonRecord | undefined)?.status === "sent_external" ? "The SMTP server accepted the email. Check Sent for the recorded copy." : "The backend recorded the send result. Check Sent for its status.");
      await refresh();
      await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.tab("communications", "Sent") });
    },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const schedule = useMutation({
    mutationFn: () => apiPost("/api/communication/scheduled", { draft_id: String(selectedDraft?.id ?? ""), approval_id: String(approval?.id ?? ""), send_at: new Date(scheduleAt).toISOString(), project: activeProject() }),
    onSuccess: async () => {
      setScheduleAt(""); setFeedback("The backend recorded this approved draft as scheduled.");
      await refresh(); await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.tab("communications", "Scheduled") });
    },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  useEffect(() => {
    if (!visibleDrafts.some((draft) => String(draft.id ?? "") === selectedDraftId)) setSelectedDraftId(String(visibleDrafts[0]?.id ?? ""));
  }, [visibleDrafts, selectedDraftId]);
  useEffect(() => { setConfirmSend(false); }, [selectedDraftId]);

  const pending = request.isPending || resolve.isPending || send.isPending || schedule.isPending || createDraft.isPending;
  const nextMinute = new Date(Date.now() + 60_000);
  const earliestLocalSchedule = new Date(nextMinute.getTime() - nextMinute.getTimezoneOffset() * 60_000).toISOString().slice(0, 16);
  return <section className="p-card">
    <div className="p-card-heading"><h3>Draft review</h3><Answered quiet><span className="p-fixture">{visibleDrafts.length} saved · {approvals.length} approval records</span></Answered></div>
    <form className="p-record-sections" aria-label="Create communication draft" onSubmit={event => {
      event.preventDefault();
      const recipients = recipient.split(/[;,]/).map(value => value.trim()).filter(Boolean);
      if (!recipients.length || recipients.some(value => !/^\S+@\S+\.\S+$/.test(value))) {
        setDraftValidationError(true);
        setFeedback("Enter one or more valid email addresses, separated by commas.");
        return;
      }
      setDraftValidationError(false); setFeedback(""); createDraft.mutate();
    }}>
      <h4>Create a draft</h4>
      <label className="demo-form-field">To<input className="input" type="text" required maxLength={1000} value={recipient} onChange={event => { setRecipient(event.target.value); setDraftValidationError(false); }} placeholder="name@example.com" aria-describedby="communications-draft-hint" /></label>
      <p className="caption" id="communications-draft-hint">Separate multiple recipients with commas. Saving a draft does not send it.</p>
      <label className="demo-form-field">Subject<input className="input" required maxLength={240} value={subject} onChange={event => setSubject(event.target.value)} placeholder="Message subject" /></label>
      <label className="demo-form-field">Message<textarea className="input" required maxLength={20000} rows={4} value={body} onChange={event => setBody(event.target.value)} placeholder="Write a draft for review…" /></label>
      <button className="btn primary" type="submit" disabled={pending || !recipient.trim() || !subject.trim() || !body.trim()}>{createDraft.isPending ? "Saving draft…" : "Save draft"}</button>
    </form>
    {!visibleDrafts.length ? <EmptyState icon={Mail} title="No saved drafts" detail="Saved drafts appear here. Sending stays unavailable until the backend records and approves a request." /> : <div className="p-record-sections">
      <label className="demo-form-field">Saved draft<select className="select" value={String(selectedDraft?.id ?? "")} onChange={(event) => { setSelectedDraftId(event.target.value); setSelectedApprovalId(""); }}>
        {visibleDrafts.map((draft, index) => <option key={String(draft.id ?? index)} value={String(draft.id ?? "")}>{String(draft.subject ?? "(No subject)")} · {String(draft.status ?? "draft")}</option>)}
      </select></label>
      {selectedDraft && <article className="p-record-section"><h4>{String(selectedDraft.subject ?? "(No subject)")}</h4>
        <p className="caption">To {Array.isArray(selectedDraft.recipients) ? selectedDraft.recipients.map(String).join(", ") : "No recipients recorded"} · {String(selectedDraft.status ?? "draft")}</p>
        <p className="p-mail-body">{String(selectedDraft.body ?? "")}</p>
        <div className="row section-space"><button className="btn" type="button" disabled={pending || !selectedDraft.id || selectedDraft.status === "sent" || Boolean(approval && ["pending", "approved"].includes(String(approval.status)))} onClick={() => { setFeedback(""); request.mutate(); }}>{request.isPending ? "Requesting…" : "Request approval"}</button>
          {approval?.status === "pending" && <><button className="btn primary" type="button" disabled={pending} onClick={() => { setFeedback(""); resolve.mutate(true); }}>{resolve.isPending ? "Recording decision…" : "Approve request"}</button><button className="btn" type="button" disabled={pending} onClick={() => { setFeedback(""); resolve.mutate(false); }}>Reject</button></>}
        </div>
        {approval && <div className="p-note section-space"><Shield className="icon sm" aria-hidden="true" /><span>Approval {String(approval.id ?? "").slice(0, 12)} · backend status: <strong>{String(approval.status ?? "unknown")}</strong></span></div>}
        {approval?.status === "approved" && selectedDraft.status !== "sent" && <div className="p-record-section section-space">
          <h4>Send now</h4>
          <label className="row"><input type="checkbox" checked={confirmSend} onChange={(event) => setConfirmSend(event.target.checked)} />I approve sending this exact email to its listed recipients through the configured mail account.</label>
          <p className="caption">This contacts the SMTP provider. Delivery is recorded only if the provider accepts the message.</p>
          <button className="btn primary" type="button" disabled={pending || !confirmSend} onClick={() => { setFeedback(""); send.mutate(); }}>{send.isPending ? "Submitting approved send…" : "Send approved draft"}</button>
          <h4 className="section-space">Schedule</h4>
          <label className="demo-form-field">Send at<input className="input" type="datetime-local" value={scheduleAt} min={earliestLocalSchedule} onChange={(event) => setScheduleAt(event.target.value)} /></label>
          <button className="btn" type="button" disabled={pending || !(new Date(scheduleAt).getTime() > Date.now())} onClick={() => schedule.mutate()}>{schedule.isPending ? "Scheduling…" : "Schedule approved draft"}</button>
          <p className="caption">Scheduling does not send immediately. The backend requires this approved draft when the due send is processed.</p>
        </div>}
      </article>}
    </div>}
    {feedback && <p className="caption" role={draftValidationError || request.isError || resolve.isError || send.isError || schedule.isError || createDraft.isError ? "alert" : "status"}>{feedback}</p>}
  </section>;
}
