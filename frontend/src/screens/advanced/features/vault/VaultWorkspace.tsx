import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { activeProject } from '../../../operations/modelsModel';
import { Answered } from "../../../../components/loadState";
import { useEffect, useRef, useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { FileClock, Plus, LockKeyhole, Search as SearchIcon } from 'lucide-react';
import { apiConnectionMessage, type JsonRecord } from '../../../../api/client';
import { asRecords } from '../../../../api/records';
import { apiPost, EmptyState } from '../../shared';
import { VaultLiveAccess } from './VaultLiveAccess';
import { downloadBlob } from "../../../../api/files";

export function VaultWorkspace({ tab, data }: { tab: string; data?: Record<string, JsonRecord> }) {
  const client = useQueryClient();
  const [filter, setFilter] = useState("");
  const [label, setLabel] = useState("");
  const [category, setCategory] = useState("secret");
  const [secret, setSecret] = useState("");
  const [storePassphrase, setStorePassphrase] = useState("");
  const [revealTarget, setRevealTarget] = useState("");
  const [revealPassphrase, setRevealPassphrase] = useState("");
  const [revealed, setRevealed] = useState<Record<string, string>>({});
  const revealTimers = useRef(new Map<string, ReturnType<typeof setTimeout>>());
  const credentialEpoch = useRef(0);
  const [oldPassphrase, setOldPassphrase] = useState("");
  const [newPassphrase, setNewPassphrase] = useState("");
  const [exportPassphrase, setExportPassphrase] = useState("");
  const [feedback, setFeedback] = useState("");
  const [error, setError] = useState("");
  
  const entries = asRecords(data?.entries?.entries);
  const access = asRecords(data?.access_log?.access_log);
  const status = data?.status ?? {};
  const clearReveal = (id?: string) => {
    if (id) { const timer = revealTimers.current.get(id); if (timer) clearTimeout(timer); revealTimers.current.delete(id); setRevealed((current) => { const next = { ...current }; delete next[id]; return next; }); return; }
    for (const timer of revealTimers.current.values()) clearTimeout(timer);
    revealTimers.current.clear(); setRevealed({}); setRevealPassphrase(""); setRevealTarget("");
  };
  useEffect(() => {
    const conceal = () => { if (document.visibilityState === "hidden") clearReveal(); };
    const clearAccountSecrets = () => {
      credentialEpoch.current += 1;
      clearReveal();
      setSecret(""); setStorePassphrase(""); setOldPassphrase(""); setNewPassphrase(""); setExportPassphrase("");
      setFeedback(""); setError("");
    };
    document.addEventListener("visibilitychange", conceal);
    window.addEventListener("openagent-api-credentials-changed", clearAccountSecrets);
    return () => { document.removeEventListener("visibilitychange", conceal); window.removeEventListener("openagent-api-credentials-changed", clearAccountSecrets); for (const timer of revealTimers.current.values()) clearTimeout(timer); revealTimers.current.clear(); };
  }, []);
  const mutation = useMutation({
    mutationFn: ({ path, body }: { path: string; body: unknown; epoch: number }) => apiPost(path, body),
    onSuccess: async (result, variables) => {
      if (variables.epoch !== credentialEpoch.current) return;
      setError("");
      if (variables.path === "/api/vault/retrieve") {
        const secretResult = result.secret && typeof result.secret === "object" ? result.secret as JsonRecord : {};
        const value = secretResult.secret ?? result.secret;
        const id = String((variables.body as JsonRecord).entry_id ?? "");
        if (document.visibilityState === "hidden") { setRevealTarget(""); setFeedback("The tab was hidden before the secret arrived, so it was not shown."); return; }
        setRevealed((current) => ({ ...current, [id]: typeof value === "string" ? value : JSON.stringify(value ?? "") }));
        setRevealTarget(""); setFeedback("Secret revealed briefly. Conceal it when finished; it will also disappear when this tab is hidden.");
        const existing = revealTimers.current.get(id); if (existing) clearTimeout(existing);
        revealTimers.current.set(id, setTimeout(() => { revealTimers.current.delete(id); setRevealed((current) => { const next = { ...current }; delete next[id]; return next; }); }, 15_000));
      } else if (variables.path === "/api/vault/store") { setFeedback("Encrypted entry stored."); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("vault") }); }
      else if (variables.path === "/api/vault/rotate-key") { setFeedback(`Passphrase rotation completed for ${String(result.rotated ?? 0)} entries. Store the new passphrase securely.`); clearReveal(); }
      else if (variables.path === "/api/vault/export") {
        downloadBlob(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }), `openagent-vault-${String(status.project ?? activeProject())}.json`);
        setFeedback(`Encrypted bundle downloaded (${String(result.entry_count ?? 0)} entries).`);
      }
    },
    onError: (cause, variables) => { if (variables.epoch === credentialEpoch.current) { setError(apiConnectionMessage(cause)); setFeedback(""); } },
  });
  const submit = (path: string, body: JsonRecord) => { setError(""); setFeedback(""); mutation.mutate({ path, body, epoch: credentialEpoch.current }); };
  const matching = entries.filter((entry) => `${String(entry.label ?? "")} ${String(entry.category ?? "")} ${Array.isArray(entry.tags) ? entry.tags.map(String).join(" ") : ""}`.toLowerCase().includes(filter.trim().toLowerCase()));
  
  if (tab === "Access") return <VaultLiveAccess data={data}/>;
  if (tab === "Audit") {
    return <section className="p-card p-tight">
      <div className="p-card-heading"><h3>Vault activity</h3><Answered quiet><span className="p-fixture">{access.length} backend records</span></Answered></div>
      {!access.length ? <EmptyState icon={FileClock} title="Vault audit not connected" detail="Actual reveal, use and rotation events appear here after backend verification." /> : <div className="p-record-sections">{access.map((event, index) => <article className="p-record-section" key={String(event.id ?? index)}><strong>{String(event.action ?? "Vault activity")}</strong><p className="caption">Entry {String(event.entry_id ?? "unavailable")} · {event.success === true ? "success" : event.success === false ? "failed" : "outcome not reported"} · {String(event.created_at ?? "date unavailable")}</p></article>)}</div>}
    </section>;
  }
  return <>
    {<section className="p-vault-banner"><span><LockKeyhole className="icon xl" aria-hidden="true" /></span><div><h2>Credentials, kept protected.</h2><p>Work with masked references. Reveal and use secrets only through authorised backend flows.</p></div><button type="button" className="btn primary" onClick={() => {  const panel = document.getElementById("vault-store-entry") as HTMLDetailsElement | null; if (panel) { panel.open = true; panel.scrollIntoView({ behavior: "smooth", block: "center" }); } }}><Plus className="icon sm" aria-hidden="true" />Add credential</button></section>}
    <section className={`p-card p-tight${""}`}><div className="p-card-heading"><h3>{"Your secrets"}</h3>{<span className="p-fixture">{String(status.total_entries ?? entries.length)} backend entries</span>}{Object.keys(revealed).length > 0 && <button type="button" className="btn sm" onClick={() => clearReveal()}>Conceal all</button>}</div>
      {<p className="caption">Entry metadata is available to readers. Secret values remain masked until the vault authorises a brief reveal.</p>}
      <div className="row vault-demo-toolbar"><label className="search-field flex1"><SearchIcon className="icon sm" aria-hidden="true" /><input aria-label="Filter vault entries" value={filter} onChange={(event) => setFilter(event.target.value)} placeholder={"Filter label, category or tags"} /></label></div>
      {!matching.length ? <EmptyState icon={LockKeyhole} title={entries.length ? "No matching entries" : "Your vault is empty"} detail={entries.length ? "Adjust the filter to find an entry." : "Store an encrypted credential when you have vault administrator access."} /> : <div className="p-record-sections section-space">{matching.map((entry, index) => { const id = String(entry.id ?? ""); const labelText = String(entry.label ?? "Vault entry"); return <article className="p-item" key={id || index}><div className="square-icon"><LockKeyhole className="icon sm" aria-hidden="true" /></div><div className="p-item-copy"><strong>{labelText}</strong><small>{`${String(entry.category ?? "secret")}${Array.isArray(entry.tags) && entry.tags.length ? ` · ${entry.tags.map(String).join(", ")}` : ""}`}</small></div>{<><span className="p-item-meta" aria-label={revealed[id] !== undefined ? "Secret value revealed temporarily" : "Secret value masked"}>{revealed[id] !== undefined ? "Temporarily revealed" : "••••••••"}</span>
        {revealed[id] !== undefined ? <div className="p-note section-space"><code>{revealed[id]}</code><button type="button" className="btn sm" onClick={() => clearReveal(id)}>Conceal now</button></div> : revealTarget === id ? <form className="row section-space" onSubmit={(event) => { event.preventDefault(); const passphrase = revealPassphrase; setRevealPassphrase(""); submit("/api/vault/retrieve", { entry_id: id, passphrase, project: String(status.project ?? activeProject()) }); }}><label className="demo-form-field">Vault passphrase<input className="input" type="password" autoComplete="current-password" value={revealPassphrase} onChange={(event) => setRevealPassphrase(event.target.value)} required /></label><button className="btn primary" disabled={mutation.isPending || !revealPassphrase.trim()}>{mutation.isPending ? "Checking…" : "Reveal for 15 seconds"}</button><button type="button" className="btn" onClick={() => { setRevealTarget(""); setRevealPassphrase(""); }}>Cancel</button></form> : <button type="button" className="btn sm section-space" onClick={() => { setError(""); setRevealTarget(id); }}>Reveal</button>}</>}</article>; })}</div>}
    </section>
    {<details className="p-card" id="vault-store-entry"><summary className="p-card-heading"><h3>Store encrypted entry</h3><span className="p-fixture">Requires vault administrator access</span></summary><form onSubmit={(event) => { event.preventDefault(); const payload = { label: label.trim(), category, secret, passphrase: storePassphrase, project: String(status.project ?? activeProject()) }; setSecret(""); setStorePassphrase(""); setLabel(""); submit("/api/vault/store", payload); }}><label className="demo-form-field">Label<input className="input" value={label} onChange={(event) => setLabel(event.target.value)} required /></label><label className="demo-form-field">Category<select className="select" value={category} onChange={(event) => setCategory(event.target.value)}>{["secret", "password", "api_key", "token", "certificate", "private_note", "credential"].map((item) => <option key={item}>{item}</option>)}</select></label><label className="demo-form-field">Secret value<input className="input" type="password" autoComplete="new-password" value={secret} onChange={(event) => setSecret(event.target.value)} required /></label><label className="demo-form-field">Vault passphrase<input className="input" type="password" autoComplete="current-password" value={storePassphrase} onChange={(event) => setStorePassphrase(event.target.value)} required /></label><p className="caption">The value and passphrase are cleared from the form as soon as you submit.</p><button className="btn primary" disabled={mutation.isPending || !label.trim() || !secret || !storePassphrase}>{mutation.isPending ? "Encrypting…" : "Encrypt and store"}</button></form></details>}
    {<details className="p-card"><summary className="p-card-heading">Vault maintenance</summary><div className="p-record-sections section-space"><form onSubmit={(event) => { event.preventDefault(); if (!window.confirm("Re-encrypt every vault entry in this project with the new passphrase? The old passphrase will stop working after success.")) return; const body = { old_passphrase: oldPassphrase, new_passphrase: newPassphrase, project: String(status.project ?? activeProject()) }; setOldPassphrase(""); setNewPassphrase(""); submit("/api/vault/rotate-key", body); }}><h4>Rotate passphrase</h4><label className="demo-form-field">Current passphrase<input className="input" type="password" autoComplete="current-password" value={oldPassphrase} onChange={(event) => setOldPassphrase(event.target.value)} required /></label><label className="demo-form-field">New passphrase<input className="input" type="password" autoComplete="new-password" value={newPassphrase} onChange={(event) => setNewPassphrase(event.target.value)} required /></label><button className="btn danger" disabled={mutation.isPending || !oldPassphrase || !newPassphrase}>Re-encrypt entries</button></form>
      <form onSubmit={(event) => { event.preventDefault(); if (!window.confirm("Export an encrypted bundle of this project's vault entries? The downloaded file is encrypted with your passphrase.")) return; const body = { passphrase: exportPassphrase, project: String(status.project ?? activeProject()) }; setExportPassphrase(""); submit("/api/vault/export", body); }}><h4>Encrypted export</h4><label className="demo-form-field">Vault passphrase<input className="input" type="password" autoComplete="current-password" value={exportPassphrase} onChange={(event) => setExportPassphrase(event.target.value)} required /></label><button className="btn" disabled={mutation.isPending || !exportPassphrase}>Download encrypted bundle</button></form></div></details>}
    {error && <p className="caption" role="alert">{error}</p>}{feedback && <p className="caption" role="status">{feedback}</p>}
  </>;
}

