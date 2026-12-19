import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Activity, Shield } from 'lucide-react';
import { apiConnectionMessage, type JsonRecord } from '../../../../api/client';
import { apiPost, privacySummary, humanize } from '../../shared';
import { SecurityAccessWorkspace } from './SecurityAccessWorkspace';
import { SecuritySecretsWorkspace } from './SecuritySecretsWorkspace';

export function SecurityWorkspace({ tab, data, query }: { tab: string; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const client = useQueryClient();
  const activeTab = useRef(tab);
  activeTab.current = tab;
  const [feedback, setFeedback] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [resourceType, setResourceType] = useState("context_events");
  const [retentionDays, setRetentionDays] = useState("365");
  const [profileName, setProfileName] = useState("");
  const [profilePermissions, setProfilePermissions] = useState("");
  const [profileNetwork, setProfileNetwork] = useState(false);
  const [selectedProfile, setSelectedProfile] = useState("");
  const [requestedPermissions, setRequestedPermissions] = useState("");
  const [requestNetwork, setRequestNetwork] = useState(false);
  const [sandboxResult, setSandboxResult] = useState<JsonRecord>({});
  const [dryRunResult, setDryRunResult] = useState<JsonRecord>({});
  // Results and messages belong to the tab that produced them.
  useEffect(() => { setFeedback(""); setError(""); setDryRunResult({}); setSandboxResult({}); }, [tab]);
  const policies = Array.isArray(data?.retention?.policies) ? data.retention.policies.filter((item): item is JsonRecord => Boolean(item) && typeof item === "object" && !Array.isArray(item)) : [];
  const profiles = Array.isArray(data?.profiles?.profiles) ? data.profiles.profiles.filter((item): item is JsonRecord => Boolean(item) && typeof item === "object" && !Array.isArray(item)) : [];
  const reports = Array.isArray(data?.reports?.reports) ? data.reports.reports.filter((item): item is JsonRecord => Boolean(item) && typeof item === "object" && !Array.isArray(item)) : [];
  const auditEvents = Array.isArray(data?.events?.events) ? data.events.events.filter((item): item is JsonRecord => Boolean(item) && typeof item === "object" && !Array.isArray(item)) : [];
  const sessions = Array.isArray(data?.sessions?.sessions) ? data.sessions.sessions.filter((item): item is JsonRecord => Boolean(item) && typeof item === "object" && !Array.isArray(item)) : [];
  const status = data?.status ?? {};
  const refresh = () => client.invalidateQueries({ queryKey: advancedQueryKeys.route("security") });
  const run = async (path: string, body: JsonRecord, actionLabel: string) => {
    if (busy) return undefined;
    const operationTab = tab;
    setError(""); setFeedback(""); setBusy(true);
    try {
      const result = await apiPost(path, body);
      await refresh();
      if (activeTab.current !== operationTab) return undefined;
      setFeedback(actionLabel);
      return result;
    }
    catch (cause) {
      if (activeTab.current === operationTab) setError(apiConnectionMessage(cause));
      return undefined;
    }
    finally { setBusy(false); }
  };
  const policyTypes = ["context_events", "agent_runs", "workflow_runs", "developer_webhook_deliveries"];
  const notices = <>{error && <p className="caption" role="alert">{error}</p>}{feedback && <p className="caption" role="status">{feedback}</p>}</>;
  
  if (query.isLoading) return <section className="p-card" role="status"><p className="caption">Loading security records…</p></section>;
  if (query.error) return <section className="p-card" role="alert"><h3>Security service unavailable</h3><p className="caption">{apiConnectionMessage(query.error)}</p></section>;
  
  if (tab === "Overview") return <>{notices}<div className="p-record-sections">
    <section className="p-card"><div className="p-card-heading"><h3>Security posture</h3><span className="p-fixture">Live backend status</span></div>
      <p className="caption">Outbound network default: {status.network_default === false ? "denied" : status.network_default === true ? "allowed" : "not reported"} · Audit chain: {status.audit_chain_ok === true ? "verified" : status.audit_chain_ok === false ? "needs review" : "not reported"}</p>
      <div className="p-metrics-grid">{[["External-access requests", "egress_requests"], ["Share grants", "share_grants"], ["Encrypted secrets", "secrets"], ["Retention policies", "retention_policies"], ["Privacy reports", "privacy_reports"], ["Sandbox profiles", "sandbox_profiles"]].map(([label, key]) => <div className="p-stat" key={key}><Shield className="p-stat-icon icon" aria-hidden="true" /><small>{label}</small><strong>{typeof status[key] === "number" ? String(status[key]) : "—"}</strong><span>{typeof status[key] === "number" ? "Backend count" : "Not reported"}</span></div>)}</div>
    </section>
  </div></>;
  if (tab === "Access") return <SecurityAccessWorkspace data={data} />;
  if (tab === "Sessions") return <>{notices}<section className="p-card"><div className="p-card-heading"><h3>Authenticated sessions</h3><span className="p-fixture">{sessions.length} backend records</span></div><p className="caption">Session details are returned for the authenticated account. This panel does not expose sessions belonging to other users.</p>{!sessions.length ? <p className="muted small">No active sessions were returned. Authentication may be required for this view.</p> : sessions.map((session, index) => <article className="p-record-section" key={String(session.session_id ?? index)}><strong>{String(session.session_id ?? "Session")}</strong><p className="caption">{String(session.ip ?? "Address unavailable")} · last active {String(session.last_seen_at ?? "not reported")} · expires {String(session.expires_at ?? "not reported")}</p></article>)}</section></>;
  if (tab === "Audit") return <>
    {notices}
    <div className="p-record-sections">
      <section className="p-card">
        <div className="p-card-heading">
          <h3>Audit events</h3>
          <span className="p-fixture">{auditEvents.length} events | project default</span>
          <button className="btn" type="button" onClick={() => void refresh()}>Refresh</button>
          <button className="btn primary" type="button" disabled={busy} onClick={async () => { const result = await run("/api/security/audit-chain/verify", {}, "Audit-chain verification completed."); if (result) setDryRunResult(result); }}>{busy ? "Verifying..." : "Verify chain"}</button>
        </div>
        <p className="caption">Read-only events for project <code>default</code>. Viewing requires <code>security:admin</code>. Event metadata is not displayed.</p>
        {auditEvents.length ? <div className="p-record-sections" aria-label="Security audit events">{auditEvents.map((event, index) => {
          const statusText = String(event.status ?? "Outcome not reported");
          const statusClass = /success|allowed|complete/i.test(statusText) ? "green" : /fail|deny|error/i.test(statusText) ? "red" : "";
          return <article className="p-record-section" data-audit-event-id={String(event.id ?? index)} key={String(event.id ?? index)}>
            <div className="row between"><strong>{String(event.action ?? "Audit event")}</strong><span className={`tag ${statusClass}`}>{statusText}</span></div>
            <p className="caption">{String(event.actor ?? "Actor not reported")} | {String(event.resource ?? "Resource not reported")} | {String(event.created_at ?? "Time not reported")}</p>
          </article>;
        })}</div> : <div className="p-empty" role="status"><Activity className="icon lg" aria-hidden="true"/><h3>No audit events for this project</h3><p className="muted small">The backend returned no audit records for project default.</p></div>}
      </section>
      {Object.keys(dryRunResult).length > 0 && <section className="p-card"><div className="p-card-heading"><h3>Verification result</h3></div><p className="caption">{dryRunResult.ok === true ? "Audit chain verified" : dryRunResult.ok === false ? "Audit chain needs review" : "Backend returned a verification result"} | {String(dryRunResult.sealed ?? "unknown")} sealed records | {Array.isArray(dryRunResult.issues) ? dryRunResult.issues.length : 0} issues</p></section>}
    </div>
  </>;
  if (tab === "Privacy") return <>{notices}<div className="p-record-sections"><section className="p-card"><div className="p-card-heading"><h3>Privacy reports</h3><span className="p-fixture">{reports.length} saved</span><button className="btn primary" type="button" disabled={busy} onClick={async () => { const result = await run("/api/security/privacy-report", {}, "Privacy report generated and stored by the security service."); if (result) setDryRunResult(result); }}>{busy ? "Generating…" : "Generate report"}</button></div><p className="caption">Reports are stored by the backend. This summary shows counts and posture only; secret names and report contents are not displayed. Creating reports requires security:admin when auth enforcement is enabled.</p>{reports.map((item, index) => { const report = item.report && typeof item.report === "object" ? item.report as JsonRecord : {}; return <article className="p-record-section" key={String(item.id ?? index)}><strong>{String(item.created_at ?? report.generated_at ?? "Privacy report")}</strong><div>{privacySummary(report).map((fact) => <p className="caption" key={fact.label}>{fact.label}: {fact.value}</p>)}</div></article>; })}{!reports.length && !Object.keys(dryRunResult).length && <p className="muted small">No privacy report is stored.</p>}{typeof dryRunResult.report === "object" && dryRunResult.report !== null && <div className="p-record-section"><h4>New report summary</h4>{privacySummary(dryRunResult.report as JsonRecord).map((fact) => <p className="caption" key={fact.label}>{fact.label}: {fact.value}</p>)}</div>}</section></div></>;
  if (tab === "Retention") return <>{notices}<div className="p-record-sections"><section className="p-card"><div className="p-card-heading"><h3>Retention policies</h3><span className="p-fixture">{policies.length} backend records</span></div><p className="caption">Preview is read-only. Applying an active policy permanently deletes matching records. Writes require security:admin when auth enforcement is enabled.</p>{policies.map((policy, index) => <article className="p-record-section" key={String(policy.id ?? index)}><div className="row between"><strong>{String(policy.resource_type ?? "Policy")}</strong><span className="caption">{String(policy.status ?? "status unavailable")}</span></div><p className="caption">Keep {String(policy.retention_days ?? "—")} days · {String(policy.action ?? "action unavailable")}</p><div className="row"><button className="btn" type="button" disabled={String(policy.status) !== "active"} onClick={async () => { const result = await run("/api/security/retention/apply", { policy_id: String(policy.id ?? ""), dry_run: true }, "Preview completed. No records were deleted."); if (result) setDryRunResult(result); }}>Preview deletions</button><button className="btn danger" type="button" disabled={String(policy.status) !== "active"} onClick={async () => { if (!window.confirm(`Permanently delete records older than ${String(policy.retention_days ?? "the configured retention period")} days for ${String(policy.resource_type ?? "this category")}? This cannot be undone.`)) return; const result = await run("/api/security/retention/apply", { policy_id: String(policy.id ?? ""), dry_run: false }, "Retention policy applied."); if (result) setDryRunResult(result); }}>Apply deletion</button></div></article>)}</section>
    <section className="p-card"><div className="p-card-heading"><h3>Create retention policy</h3></div><form onSubmit={async (event) => { event.preventDefault(); const result = await run("/api/security/retention", { resource_type: resourceType, retention_days: Number(retentionDays), action: "delete", status: "active", metadata: {} }, "Retention policy saved."); if (result) { setResourceType("context_events"); setRetentionDays("365"); } }}><label className="demo-form-field">Record category<select className="select" value={resourceType} onChange={(event) => setResourceType(event.target.value)}>{policyTypes.map((type) => <option key={type} value={type}>{humanize(type)}</option>)}</select></label><label className="demo-form-field">Keep for days<input className="input" type="number" min="0" value={retentionDays} onChange={(event) => setRetentionDays(event.target.value)} required /></label><button className="btn primary">Save policy</button></form>{dryRunResult.policy_id != null && <p className="caption" role="status">Preview: {String(dryRunResult.planned ?? "—")} records matched · {String(dryRunResult.deleted ?? 0)} deleted · cutoff {String(dryRunResult.cutoff ?? "not reported")}</p>}</section></div></>;
  if (tab === "Sandbox") return <>{notices}<div className="p-record-sections"><section className="p-card"><div className="p-card-heading"><h3>Sandbox profiles</h3><span className="p-fixture">{profiles.length} backend records</span></div><p className="caption">These profiles describe policy only; creating a profile does not create or certify an operating-system sandbox. Changes require security:admin when auth enforcement is enabled.</p>{profiles.map((profile, index) => <article className="p-record-section" key={String(profile.id ?? index)}><label className="row"><input type="radio" name="sandbox-profile" value={String(profile.id ?? "")} checked={selectedProfile === String(profile.id ?? "")} onChange={() => setSelectedProfile(String(profile.id ?? ""))} /><strong>{String(profile.name ?? "Profile")}</strong></label><p className="caption">Permissions: {Array.isArray(profile.permissions) ? profile.permissions.map(String).join(", ") || "none" : "not reported"} · network {profile.network_allowed === true ? "allowed" : "denied"}</p></article>)}</section>
    <section className="p-card"><div className="p-card-heading"><h3>Create policy profile</h3></div><form onSubmit={async (event) => { event.preventDefault(); if (!window.confirm(`Save profile "${profileName.trim()}" with network ${profileNetwork ? "allowed" : "denied"}? This stores policy only; it does not enforce an OS sandbox.`)) return; const result = await run("/api/security/sandbox-profiles", { name: profileName.trim(), permissions: profilePermissions.split(/[\s,]+/).filter(Boolean), network_allowed: profileNetwork, filesystem: {}, env: {}, metadata: {} }, "Sandbox profile saved."); if (result) { setProfileName(""); setProfilePermissions(""); setProfileNetwork(false); } }}><label className="demo-form-field">Profile name<input className="input" value={profileName} onChange={(event) => setProfileName(event.target.value)} required maxLength={200} /></label><label className="demo-form-field">Allowed permissions, separated by commas<textarea className="input" rows={3} value={profilePermissions} onChange={(event) => setProfilePermissions(event.target.value)} placeholder="filesystem.read, process.spawn" /></label><label className="row"><input type="checkbox" checked={profileNetwork} onChange={(event) => setProfileNetwork(event.target.checked)} />Allow network access</label><button className="btn primary" disabled={!profileName.trim()}>Save profile</button></form></section>
    <section className="p-card"><div className="p-card-heading"><h3>Evaluate access request</h3></div><form onSubmit={async (event) => { event.preventDefault(); const result = await run("/api/security/sandbox/evaluate", { profile_id: selectedProfile, permissions: requestedPermissions.split(/[\s,]+/).filter(Boolean), network: requestNetwork }, "Sandbox policy evaluation completed."); if (result) setSandboxResult(result); }}><label className="demo-form-field">Profile<select className="select" value={selectedProfile} onChange={(event) => setSelectedProfile(event.target.value)} required><option value="">Select a profile</option>{profiles.map((profile, index) => <option key={String(profile.id ?? index)} value={String(profile.id ?? "")}>{String(profile.name ?? "Profile")}</option>)}</select></label><label className="demo-form-field">Requested permissions<input className="input" value={requestedPermissions} onChange={(event) => setRequestedPermissions(event.target.value)} placeholder="filesystem.read, process.spawn" /></label><label className="row"><input type="checkbox" checked={requestNetwork} onChange={(event) => setRequestNetwork(event.target.checked)} />Request network access</label><button className="btn" disabled={!selectedProfile}>Evaluate only</button></form>{Object.keys(sandboxResult).length > 0 && <div className="p-note" role="status"><strong>{sandboxResult.allowed === true ? "Allowed by this profile" : "Denied by this profile"}</strong><p className="caption">Requested network: {sandboxResult.requested_network === true ? "yes" : "no"} · Permission requirements: {Array.isArray(sandboxResult.requested_permissions) ? sandboxResult.requested_permissions.join(", ") || "none" : "not reported"}</p></div>}</section></div></>;
  return <SecuritySecretsWorkspace data={data} />;
}

