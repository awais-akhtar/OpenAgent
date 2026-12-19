import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiConnectionMessage, type JsonRecord } from "../../../../api/client";
import { rowsOf, apiPost } from '../../shared';

export function SecurityAccessWorkspace({ data }: { data?: Record<string, JsonRecord> }) {
  const client = useQueryClient();
  const [purpose, setPurpose] = useState("");
  const [destination, setDestination] = useState("");
  const [resourceType, setResourceType] = useState("");
  const [shareType, setShareType] = useState("document");
  const [shareId, setShareId] = useState("");
  const [grantee, setGrantee] = useState("");
  const [shareExpiresAt, setShareExpiresAt] = useState("");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const requests = rowsOf(data?.egress?.requests);
  const grants = rowsOf(data?.grants?.grants);
  const mutation = useMutation({
    mutationFn: ({ path, body }: { path: string; body: JsonRecord }) => apiPost(path, body),
    onSuccess: async (_result, variables) => {
      setError("");
      setNotice(variables.path.endsWith("/request") ? "The security service recorded the review request." : variables.path.endsWith("/resolve") ? "The security service recorded the decision." : "The security service updated the grant.");
      if (variables.path === "/api/security/egress/request") { setPurpose(""); setDestination(""); setResourceType(""); }
      if (variables.path === "/api/security/shares") { setShareId(""); setGrantee(""); setShareExpiresAt(""); }
      await client.invalidateQueries({ queryKey: advancedQueryKeys.route("security") });
    },
    onError: (cause) => { setNotice(""); setError(apiConnectionMessage(cause)); },
  });
  const pending = (item: JsonRecord) => ["pending", "requested", "review"].includes(String(item.status ?? "").toLowerCase());
  const resolve = (request: JsonRecord, approved: boolean) => {
    const destinationName = String(request.destination ?? "this destination");
    const decision = approved ? "approve" : "deny";
    if (!window.confirm(`${decision === "approve" ? "Approve" : "Deny"} external access to ${destinationName}? The security service will record this decision.`)) return;
    mutation.mutate({ path: "/api/security/egress/resolve", body: { request_id: String(request.id ?? ""), approved, approved_by: "user" } });
  };
  const revokeGrant = (grant: JsonRecord) => {
    const grantId = String(grant.id ?? "");
    if (!grantId || !window.confirm(`Revoke the read grant for ${String(grant.grantee ?? "this grantee")}? The security service will record this decision.`)) return;
    mutation.mutate({ path: "/api/security/shares/resolve", body: { grant_id: grantId, status: "revoked" } });
  };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    setNotice(""); setError("");
    mutation.mutate({ path: "/api/security/egress/request", body: {
      requester: "user", purpose: purpose.trim(), destination: destination.trim(),
      resource_type: resourceType.trim() || "unknown", resource_id: "", risk_level: "medium", metadata: {},
    } });
  };
  const createGrant = (event: FormEvent) => {
    event.preventDefault();
    const expiration = Date.parse(shareExpiresAt);
    if (!Number.isFinite(expiration) || expiration <= Date.now()) { setError("Choose a future expiry for this read grant."); return; }
    setNotice(""); setError("");
    mutation.mutate({ path: "/api/security/shares", body: { resource_type: shareType, resource_id: shareId.trim(), grantee: grantee.trim(), scope: "read", expires_at: new Date(expiration).toISOString(), metadata: {} } });
  };
  return <div className="p-record-sections">
    <section className="p-card">
      <div className="p-card-heading"><h3>External access requests</h3><span className="p-fixture">{requests.length} backend records</span></div>
      <p className="caption">A request asks for review; submitting it does not send data or grant access. Approve or deny only after reviewing the destination and purpose.</p>
      {!requests.length ? <p className="muted small">No external-access requests have been returned by the security service.</p> : requests.map((request, index) => <article className="p-record-section" key={String(request.id ?? index)}>
        <div className="row between"><strong>{String(request.destination ?? "Destination unavailable")}</strong><span className="caption">{String(request.status ?? "status unavailable")}</span></div>
        <p className="caption">{String(request.purpose ?? "Purpose unavailable")}</p>
        <p className="caption">{String(request.resource_type ?? "resource type unavailable")} · {String(request.created_at ?? "date unavailable")}</p>
        {pending(request) && <div className="row section-space"><button type="button" className="btn" disabled={mutation.isPending} onClick={() => resolve(request, true)}>Approve request</button><button type="button" className="btn danger" disabled={mutation.isPending} onClick={() => resolve(request, false)}>Deny request</button></div>}
      </article>)}
    </section>
    <section className="p-card">
      <div className="p-card-heading"><h3>Share grants</h3><span className="p-fixture">{grants.length} backend records</span></div>
      {!grants.length ? <p className="muted small">No share grants have been returned by the security service.</p> : grants.map((grant, index) => <article className="p-record-section" key={String(grant.id ?? index)}>
        <strong>{String(grant.resource_type ?? "resource")} · {String(grant.resource_id ?? "ID unavailable")}</strong>
        <p className="caption">Grantee {String(grant.grantee ?? "unreported")} · {String(grant.scope ?? "scope unavailable")} · {String(grant.status ?? "status unavailable")}</p>
        <p className="caption">Expires {String(grant.expires_at ?? "not reported")}</p>
        {grant.status === "active" && <button type="button" className="btn danger" disabled={mutation.isPending} onClick={() => revokeGrant(grant)}>Revoke read grant</button>}
      </article>)}
      <form className="section-space" onSubmit={createGrant}>
        <h4>Create read grant</h4>
        <label className="demo-form-field">Share resource type<input className="input" value={shareType} onChange={(event) => setShareType(event.target.value)} required maxLength={120} /></label>
        <label className="demo-form-field">Resource ID<input className="input" value={shareId} onChange={(event) => setShareId(event.target.value)} required maxLength={500} /></label>
        <label className="demo-form-field">Grantee<input className="input" value={grantee} onChange={(event) => setGrantee(event.target.value)} required maxLength={500} /></label>
        <label className="demo-form-field">Share expiry<input className="input" type="datetime-local" min={new Date(Date.now() - new Date().getTimezoneOffset() * 60_000 + 60_000).toISOString().slice(0, 16)} value={shareExpiresAt} onChange={(event) => setShareExpiresAt(event.target.value)} required /></label>
        <p className="caption">Creates a read-only grant with a required expiry. Only the backend can enforce whether this identity may receive access.</p>
        <button className="btn primary" disabled={mutation.isPending || !shareId.trim() || !grantee.trim() || !shareExpiresAt}>{mutation.isPending ? "Creating grant…" : "Create read grant"}</button>
      </form>
    </section>
    <section className="p-card">
      <div className="p-card-heading"><h3>Request external access</h3></div>
      <form onSubmit={submit}>
        <label className="demo-form-field">Purpose<input className="input" value={purpose} onChange={(event) => setPurpose(event.target.value)} required maxLength={500} /></label>
        <label className="demo-form-field">Destination<input className="input" value={destination} onChange={(event) => setDestination(event.target.value)} required maxLength={500} /></label>
        <label className="demo-form-field">External-access resource type<input className="input" value={resourceType} onChange={(event) => setResourceType(event.target.value)} maxLength={120} /></label>
        <p className="caption">This creates a review request only. It does not send data or approve access.</p>
        <button className="btn primary" disabled={mutation.isPending || !purpose.trim() || !destination.trim()}>{mutation.isPending ? "Submitting request…" : "Submit for review"}</button>
      </form>
      {error && <p className="caption" role="alert">{error}</p>}
      {notice && <p className="caption" role="status">{notice}</p>}
    </section>
  </div>;
}
