import { activeProject } from '../../api/projectContext';
import { loadState } from '../../components/loadState';
import { useState, useEffect, type FormEvent } from 'react';
import { useWorkspaceState } from '../../state';
import { useQueryClient, useQuery, useMutation } from '@tanstack/react-query';
import { enc, apiGet, apiPost, apiConnectionMessage, getApiToken, setApiToken } from '../../api/client';
import { motion } from 'motion/react';
import { Sun, Moon, Monitor, Check, Cpu, Database, Shield, Wrench, type LucideIcon, UserRound } from 'lucide-react';
import { pageMotion, Icon, Tabs, PageHeading, Disconnected, settingsTabs, type ThemeChoice, type RuntimeSettings, type BackupRecord, type SettingsNotification, type SettingsPreference, notificationPreferences, runtimeFields, OwnerSessionCard } from './shared';

export function SettingsScreen() {
  const project = activeProject();
  const [tab, setTab] = useState("Appearance");
  const theme = useWorkspaceState((state) => state.theme);
  const setTheme = useWorkspaceState((state) => state.setTheme);
  const reduceMotion = useWorkspaceState((state) => state.reduceMotion);
  const setReduceMotion = useWorkspaceState((state) => state.setReduceMotion);
  const collapsed = useWorkspaceState((state) => state.collapsed);
  const setCollapsed = useWorkspaceState((state) => state.setCollapsed);
  const queryClient = useQueryClient();
  const runtimeQuery = useQuery({ queryKey: ["settings", "runtime"], queryFn: ({ signal }) => apiGet<{ settings?: RuntimeSettings; privacy_boundary?: string }>("/api/settings/runtime", signal), enabled: tab === "Advanced" && true, retry: false });
  const [runtimeDraft, setRuntimeDraft] = useState<RuntimeSettings>({});
  const [runtimeMessage, setRuntimeMessage] = useState("");
  const saveRuntimeMutation = useMutation({
    mutationFn: (settings: RuntimeSettings) => apiPost<{ settings?: RuntimeSettings }>("/api/settings/runtime", { settings }),
    onSuccess: async result => { setRuntimeMessage("Runtime settings were accepted by the backend for this process."); await queryClient.invalidateQueries({ queryKey: ["settings", "runtime"] }); if (result.settings) setRuntimeDraft({ ...result.settings }); },
    onError: error => setRuntimeMessage(`Runtime settings were not saved: ${apiConnectionMessage(error)}`),
  });
  const backupsQuery = useQuery({ queryKey: ["backups"], queryFn: ({ signal }) => apiGet<{ backups?: BackupRecord[] }>("/api/backups", signal), enabled: tab === "Data & backups", retry: false });
  const providersQuery = useQuery({ queryKey: ["settings", "providers"], queryFn: ({ signal }) => apiGet<{ providers?: Record<string, unknown>[] }>("/api/models", signal), enabled: tab === "Models & providers", retry: false });
  const modelPolicyQuery = useQuery({ queryKey: ["settings", "model-policy"], queryFn: ({ signal }) => apiGet<Record<string, unknown>>("/api/model-policy", signal), enabled: tab === "Privacy", retry: false });
  const securityStatusQuery = useQuery({ queryKey: ["settings", "security-status"], queryFn: ({ signal }) => apiGet<Record<string, unknown>>("/api/security/status", signal), enabled: tab === "Privacy", retry: false });
  const egressQuery = useQuery({ queryKey: ["settings", "egress"], queryFn: ({ signal }) => apiGet<{ requests?: Record<string, unknown>[] }>("/api/security/egress", signal), enabled: tab === "Privacy", retry: false });
  const notificationsQuery = useQuery({ queryKey: ["settings", "notifications", project], queryFn: ({ signal }) => apiGet<{ notifications?: SettingsNotification[] }>(`/api/tasks/notifications?project=${enc(project)}&limit=100`, signal), enabled: tab === "Notifications", retry: false });
  const liveNotificationPreferencesQuery = useQuery({ queryKey: ["settings", "notification-preferences", project], queryFn: ({ signal }) => apiGet<{ preferences?: SettingsPreference[] }>(`/api/integrations/preferences?project=${enc(project)}&scope=notifications`, signal), enabled: tab === "Notifications" && true, retry: false });
  const [notificationMessage, setNotificationMessage] = useState("");
  const saveNotificationPreference = useMutation({
    mutationFn: ({ key, value }: { key: string; value: boolean }) => apiPost<{ preference?: SettingsPreference }>("/api/integrations/preferences", { project, scope: "notifications", key, value }),
    onMutate: async ({ key, value }) => {
      const queryKey = ["settings", "notification-preferences", project] as const;
      await queryClient.cancelQueries({ queryKey });
      const previous = queryClient.getQueryData<{ preferences?: SettingsPreference[] }>(queryKey);
      const preferences = previous?.preferences ?? [];
      const updated = preferences.some(preference => preference.key === key)
        ? preferences.map(preference => preference.key === key ? { ...preference, value } : preference)
        : [...preferences, { key, value }];
      queryClient.setQueryData(queryKey, { ...(previous ?? {}), preferences: updated });
      return { previous };
    },
    onSuccess: () => { setNotificationMessage("Notification preference saved to the backend."); },
    onError: (error, _variables, context) => {
      if (context?.previous) queryClient.setQueryData(["settings", "notification-preferences", project], context.previous);
      setNotificationMessage(`Notification preference was not saved: ${apiConnectionMessage(error)}`);
    },
    onSettled: async () => { await queryClient.invalidateQueries({ queryKey: ["settings", "notification-preferences", project] }); },
  });
  
  
  
  const markNotificationRead = useMutation({
    mutationFn: (id: string) => apiPost<{ notification?: SettingsNotification }>(`/api/tasks/notifications/${enc(id)}/read`, { project }),
    onSuccess: async result => { setNotificationMessage(result.notification?.read_at ? "Notification marked as read." : "The backend accepted the read request."); await queryClient.invalidateQueries({ queryKey: ["settings", "notifications", project] }); },
    onError: error => setNotificationMessage(`Could not update notification: ${apiConnectionMessage(error)}`),
  });
  const [selectedBackup, setSelectedBackup] = useState("");
  const [backupMessage, setBackupMessage] = useState("");
  const [restoreDryRun, setRestoreDryRun] = useState<Record<string, unknown> | null>(null);
  const createBackupMutation = useMutation({
    mutationFn: () => apiPost<{ backup?: BackupRecord }>("/api/backups/create", { project, include_media: true }),
    onSuccess: async result => { setBackupMessage(result.backup?.name ? `Backup created: ${result.backup.name}` : "The backend returned a successful backup response."); setRestoreDryRun(null); await queryClient.invalidateQueries({ queryKey: ["backups"] }); },
    onError: error => setBackupMessage(`Backup creation failed: ${apiConnectionMessage(error)}`),
  });
  const dryRunMutation = useMutation({
    mutationFn: (path: string) => apiPost<Record<string, unknown>>("/api/backups/restore-dry-run", { path }),
    onSuccess: (result, path) => { if (path !== selectedBackup) return; setRestoreDryRun(result); setBackupMessage(""); },
    onError: (error, path) => {
      if (path !== selectedBackup) return;
      setRestoreDryRun(null);
      setBackupMessage(`Restore preflight failed: ${apiConnectionMessage(error)}`);
    },
  });
  const restoreMutation = useMutation({
    mutationFn: (path: string) => apiPost<Record<string, unknown>>("/api/backups/restore", { path, confirm: true }),
    onSuccess: async result => { setBackupMessage(result.restored === true ? `Restore completed according to the backend. Safety copy: ${String(result.safety_copy || "not reported")}` : "The restore request returned, but the backend did not confirm that data was restored."); setRestoreDryRun(null); await queryClient.invalidateQueries(); },
    onError: error => setBackupMessage(`Restore failed: ${apiConnectionMessage(error)}`),
  });
  const backendHealth = useQuery({ queryKey: ["backend", "health"], queryFn: ({ signal }) => apiGet("/api/health", signal), enabled: true, retry: false, refetchInterval: 30_000 });
  const [apiToken, setTokenDraft] = useState(getApiToken);
  const [tokenMessage, setTokenMessage] = useState("");
  useEffect(() => {
    const syncToken = () => setTokenDraft(getApiToken());
    window.addEventListener("openagent-api-credentials-changed", syncToken);
    return () => window.removeEventListener("openagent-api-credentials-changed", syncToken);
  }, []);
  const [helpfulTooltips, setHelpfulTooltips] = useState(() => {
    try { return localStorage.getItem("oa-second-helpful-tooltips") !== "false"; } catch { return true; }
  });
  const chooseTheme = (value: ThemeChoice) => setTheme(value);
  const setTooltips = (enabled: boolean) => {
    try { localStorage.setItem("oa-second-helpful-tooltips", String(enabled)); } catch { /* This preference still applies for the current screen. */ }
    setHelpfulTooltips(enabled);
  };
  const saveToken = (event: FormEvent) => {
    event.preventDefault();
    setApiToken(apiToken);
    setTokenMessage(apiToken.trim() ? "Bearer token saved for this browser tab." : "Bearer token cleared for this browser tab.");
    void queryClient.invalidateQueries();
  };
  return (
    <motion.div className="page settings-screen-page" {...pageMotion}>
      <PageHeading title="Settings" subtitle="Personalise your workspace and manage your connections." />
      
      <Tabs items={settingsTabs} selected={tab} onSelect={setTab} />
      <div className="settings-layout">
        <section>
          {tab === "Appearance" && <>
            <div className="card setting-group"><h3>Appearance</h3><p className="muted small">Choose how OpenAgent looks on your device.</p><div className="theme-choices">{([["light", Sun, "Light"], ["dark", Moon, "Dark"], ["system", Monitor, "System"]] as const).map(([value, ThemeIcon, label]) => <button type="button" className={`theme-card ${theme === value ? "selected" : ""}`} key={value} aria-pressed={theme === value} onClick={() => chooseTheme(value)}><Icon icon={ThemeIcon} />{label}{theme === value && <Check className="icon sm" aria-hidden="true" />}</button>)}</div></div>
            <div className="card setting-group"><h3>Workspace preferences</h3><div className="settings-line"><div className="flex1"><strong>Reduce interface animation</strong><small>Keep panels calm and accessible.</small></div><input className="toggle" type="checkbox" checked={reduceMotion} onChange={(event) => setReduceMotion(event.target.checked)} aria-label="Reduce interface animation" /></div><div className="settings-line"><div className="flex1"><strong>Compact navigation</strong><small>Show a narrow sidebar.</small></div><input className="toggle" type="checkbox" checked={collapsed} onChange={(event) => setCollapsed(event.target.checked)} aria-label="Compact navigation" /></div><div className="settings-line"><div className="flex1"><strong>Enable helpful tooltips</strong><small>Explain controls without extra page text.</small></div><input className="toggle" type="checkbox" checked={helpfulTooltips} onChange={(event) => setTooltips(event.target.checked)} aria-label="Enable helpful tooltips" /></div></div>
          </>}
          {tab === "Models & providers" && <div className="card setting-group"><div className="row between"><div><h3>Models & providers</h3><p className="muted small">Live provider availability reported by the model gateway.</p></div><button className="btn sm" type="button" disabled={providersQuery.isFetching} onClick={() => void providersQuery.refetch()}>Refresh</button></div>{providersQuery.isLoading ? <p className="caption" role="status">Loading provider status…</p> : providersQuery.isError ? <p role="alert">Provider status unavailable: {apiConnectionMessage(providersQuery.error)}</p> : (providersQuery.data?.providers ?? []).length ? (providersQuery.data?.providers ?? []).map((provider, index) => <div className="settings-line" key={String(provider.id ?? index)}><span className="flex1"><strong>{String(provider.label ?? provider.id ?? "Provider")}</strong><small>{String(provider.privacy_warning ?? (provider.local === true ? "Local provider" : provider.local === false ? "External provider" : "Locality not reported"))}</small></span><span className="caption">{provider.available === true ? "Available" : provider.available === false ? "Unavailable" : "Status not reported"}{provider.default_model ? ` · ${String(provider.default_model)}` : ""}</span></div>) : loadState(providersQuery) ?? <Disconnected icon={Cpu} title="No providers returned" detail="The model service returned an empty provider list." />}</div>}
          {tab === "Privacy" && (<div className="card setting-group"><h3>Privacy & routing</h3><p className="muted small">These are read-only policy and security facts from the active backend.</p>{modelPolicyQuery.isLoading || securityStatusQuery.isLoading || egressQuery.isLoading ? <p className="caption" role="status">Loading privacy status…</p> : <>{modelPolicyQuery.isError && <p role="alert">Model policy unavailable: {apiConnectionMessage(modelPolicyQuery.error)}</p>}{securityStatusQuery.isError && <p role="alert">Security status unavailable: {apiConnectionMessage(securityStatusQuery.error)}</p>}{egressQuery.isError && <p role="alert">Egress requests unavailable: {apiConnectionMessage(egressQuery.error)}</p>}{!modelPolicyQuery.isError && <div className="settings-line"><span className="flex1"><strong>Model routing</strong><small>Fallback: {String(modelPolicyQuery.data?.fallback_policy ?? "not reported")}</small></span><span className="caption">{String(modelPolicyQuery.data?.routing_policy ?? "not reported")}</span></div>}{!securityStatusQuery.isError && Object.entries(securityStatusQuery.data ?? {}).filter(([, value]) => ["string", "number", "boolean"].includes(typeof value)).slice(0, 8).map(([key, value]) => <div className="settings-line" key={key}><span className="flex1">{key.replaceAll("_", " ")}</span><span className="caption">{String(value)}</span></div>)}{!egressQuery.isError && <div className="settings-line"><span className="flex1">Recorded egress requests</span><span className="caption">{(egressQuery.data?.requests ?? []).length} · {(egressQuery.data?.requests ?? []).filter(request => request.status === "pending").length} pending</span></div>}</>}</div>)}
          {tab === "Notifications" && (<>
            <div className="card setting-group"><h3>Notification preferences</h3><p className="muted small">Saved for this project in the backend. Updates require integration preference write permission.</p>{liveNotificationPreferencesQuery.isLoading ? <p className="caption" role="status">Loading notification preferences…</p> : liveNotificationPreferencesQuery.isError ? <p role="alert">Notification preferences unavailable: {apiConnectionMessage(liveNotificationPreferencesQuery.error)}</p> : notificationPreferences.map(({ key, label, defaultValue }) => { const saved = liveNotificationPreferencesQuery.data?.preferences?.find(preference => preference.key === key)?.value; const checked = typeof saved === "boolean" ? saved : defaultValue; return <div className="settings-line" style={{ padding: "15px 0" }} key={key}><div className="flex1">{label}</div><input className="toggle" type="checkbox" aria-label={label} checked={checked} disabled={saveNotificationPreference.isPending} onChange={event => { setNotificationMessage(""); saveNotificationPreference.mutate({ key, value: event.target.checked }); }}/></div>; })}</div>
            <div className="card setting-group"><div className="row between"><div><h3>Notifications</h3><p className="muted small">Task and workflow notifications recorded by the backend.</p></div><button className="btn sm" type="button" disabled={notificationsQuery.isFetching} onClick={() => { setNotificationMessage(""); void notificationsQuery.refetch(); }}>Refresh</button></div>{notificationsQuery.isLoading ? <p className="caption" role="status">Loading notifications…</p> : notificationsQuery.isError ? <p role="alert">Notifications unavailable: {apiConnectionMessage(notificationsQuery.error)}</p> : (notificationsQuery.data?.notifications ?? []).length ? (notificationsQuery.data?.notifications ?? []).map((notification, index) => <article className="settings-line" key={String(notification.id ?? index)}><span className="flex1"><strong>{String(notification.title ?? "Notification")}</strong><small>{String(notification.body ?? "")}{notification.created_at ? ` · ${String(notification.created_at)}` : ""}</small></span><span className="caption">{String(notification.level ?? "info")}{notification.read_at ? " · Read" : " · Unread"}</span>{!notification.read_at && notification.id && <button className="btn sm" type="button" disabled={markNotificationRead.isPending} onClick={() => markNotificationRead.mutate(String(notification.id))}>Mark read</button>}</article>) : loadState(notificationsQuery) ?? <p className="caption">No notifications have been recorded for this project.</p>}{notificationMessage && <p className="caption section-space" role={notificationMessage.startsWith("Could not") || notificationMessage.includes("not saved") ? "alert" : "status"}>{notificationMessage}</p>}</div>
          </>)}
          {tab === "Data & backups" && (<div className="card setting-group"><h3>Data & backups</h3><p className="muted small" style={{ marginBottom: 12 }}>Backups are stored by the backend in its local data directory. Restoring replaces the current database; the backend creates a safety copy first.</p><div className="row"><button className="btn primary" type="button" disabled={createBackupMutation.isPending} onClick={() => { setBackupMessage(""); createBackupMutation.mutate(); }}>{createBackupMutation.isPending ? "Creating backup…" : "Create backup"}</button><button className="btn" type="button" disabled={backupsQuery.isFetching} onClick={() => void backupsQuery.refetch()}>Refresh backups</button></div>{backupsQuery.isLoading ? <p className="caption section-space" role="status">Loading backups…</p> : backupsQuery.isError ? <p className="section-space" role="alert">Backups unavailable: {apiConnectionMessage(backupsQuery.error)}</p> : (backupsQuery.data?.backups ?? []).length ? <div className="section-space"><label className="demo-form-field">Backup archive<select className="select" value={selectedBackup} onChange={event => { setSelectedBackup(event.target.value); setRestoreDryRun(null); setBackupMessage(""); }}><option value="">Choose an existing backend backup</option>{(backupsQuery.data?.backups ?? []).map((backup, index) => <option key={`${backup.name ?? "backup"}-${index}`} value={String(backup.path ?? "")}>{String(backup.name ?? "Unnamed backup")} · {Number(backup.size_bytes ?? 0).toLocaleString()} bytes</option>)}</select></label><button className="btn" type="button" disabled={!selectedBackup || dryRunMutation.isPending} onClick={() => { setBackupMessage(""); dryRunMutation.mutate(selectedBackup); }}>{dryRunMutation.isPending ? "Checking archive…" : "Run restore preflight"}</button></div> : <p className="caption section-space">{backupsQuery.isSuccess ? "No backups are available from the backend." : "Backup list has not been loaded."}</p>}{restoreDryRun && <div className="card padded section-space" role="status"><strong>Restore preflight: {String(restoreDryRun.status ?? "unknown")}</strong><p className="caption section-space">This check did not modify data. Database entries: {Array.isArray(restoreDryRun.database_entries) ? restoreDryRun.database_entries.length : "not reported"}; media entries: {String(restoreDryRun.media_entries ?? "not reported")}.</p>{Array.isArray(restoreDryRun.conflicts) && restoreDryRun.conflicts.length > 0 && <p className="caption" role="alert">Potential impact: {restoreDryRun.conflicts.map(String).join(", ")}. The current database may be replaced.</p>}<button className="btn danger section-space" type="button" disabled={restoreDryRun.status !== "ready" || restoreMutation.isPending || restoreDryRun.will_write !== false} onClick={() => { const backup = (backupsQuery.data?.backups ?? []).find(item => item.path === selectedBackup); const label = backup?.name ?? "selected archive"; if (window.confirm(`Restore ${label}? This replaces the current database. A backend safety copy is attempted first. Continue only if you have verified this archive.`)) restoreMutation.mutate(selectedBackup); }}>Restore this backup…</button></div>}{backupMessage && <p className="caption section-space" role={backupMessage.includes("failed") ? "alert" : "status"}>{backupMessage}</p>}</div>)}
          {tab === "Advanced" && (<><div className="card setting-group"><h3>Advanced</h3>{[[Database, "Backend connections"], [Shield, "System diagnostics"], [Wrench, "Developer tools"]].map(([Glyph, label]) => <div className="settings-line" key={String(label)}><div className="row flex1"><Icon icon={Glyph as LucideIcon} /><span>{label as string}</span></div><span className="caption">{backendHealth.isSuccess ? "Connected" : backendHealth.isError ? "Offline" : "Checking"}</span></div>)}</div><div className="card setting-group"><h3>Runtime settings</h3><p className="muted small">These values update the current backend process. Empty values are ignored by the service and cannot clear an existing process setting.</p>{runtimeQuery.isLoading ? <p className="caption" role="status">Loading runtime configuration…</p> : runtimeQuery.isError ? <p role="alert">Runtime settings unavailable: {apiConnectionMessage(runtimeQuery.error)}</p> : <form onSubmit={event => { event.preventDefault(); setRuntimeMessage(""); saveRuntimeMutation.mutate(runtimeDraft); }}><div className="runtime-settings-grid">{runtimeFields.map(([key, label]) => <label className="demo-form-field" key={key}>{label}<input className="input" readOnly={key === "openvino_device"} value={key === "openvino_device" ? "CPU" : String(runtimeDraft[key] ?? runtimeQuery.data?.settings?.[key] ?? "")} onChange={event => setRuntimeDraft(current => ({ ...current, [key]: event.target.value }))} /></label>)}</div><button className="btn primary" type="submit" disabled={saveRuntimeMutation.isPending}>{saveRuntimeMutation.isPending ? "Saving…" : "Save runtime settings"}</button>{runtimeMessage && <p className="caption section-space" role={runtimeMessage.includes("not saved") ? "alert" : "status"}>{runtimeMessage}</p>}{runtimeQuery.data?.privacy_boundary && <p className="caption section-space">{String(runtimeQuery.data.privacy_boundary)}</p>}</form>}</div><OwnerSessionCard/><div className="card setting-group"><h3>OpenAgent API</h3><p className="muted small">{backendHealth.isError ? apiConnectionMessage(backendHealth.error) : backendHealth.isSuccess ? "The backend health endpoint is responding." : "Checking the configured backend origin."}</p><form onSubmit={saveToken}><label className="demo-form-field">Optional bearer token<input className="input" type="password" autoComplete="off" value={apiToken} onChange={event => setTokenDraft(event.target.value)} placeholder="Required only when backend authentication is enabled" aria-label="OpenAgent bearer token" /></label><div className="row"><button className="btn primary" type="submit">Save for this tab</button><button className="btn" type="button" onClick={() => { setTokenDraft(""); setApiToken(""); setTokenMessage("Bearer token cleared for this browser tab."); void queryClient.invalidateQueries(); }}>Clear token</button></div>{tokenMessage && <p className="caption section-space" role="status">{tokenMessage}</p>}</form></div></>)}
        </section>
        <aside><div className="card padded"><div className="row"><div className="square-icon"><Icon icon={UserRound} /></div><div><h3>Personal Workspace</h3><p className="caption">Local installation</p></div></div><p className="muted small section-space">Settings and access are managed by this OpenAgent installation.</p></div><div className="card padded section-space"><div className="row"><div className="square-icon green"><Icon icon={Shield} /></div><h3>Need help?</h3></div><p className="muted small" style={{ margin: "9px 0 12px" }}>Keyboard shortcuts, feature guidance and connection troubleshooting.</p><button className="btn sm" type="button" data-nav="tools">Open tools</button></div></aside>
      </div>
    </motion.div>
  );
}





