import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { apiConnectionMessage, type JsonRecord } from "../../../../api/client";
import { rowsOf, apiPost } from '../../shared';

export function SecuritySecretsWorkspace({ data }: { data?: Record<string, JsonRecord> }) {
  const client = useQueryClient();
  const secrets = rowsOf(data?.secrets?.secrets);
  const [name, setName] = useState("");
  const [newValue, setNewValue] = useState("");
  const [newPassphrase, setNewPassphrase] = useState("");
  const [passphrases, setPassphrases] = useState<Record<string, string>>({});
  const [replacements, setReplacements] = useState<Record<string, string>>({});
  const [revealed, setRevealed] = useState<Record<string, string>>({});
  const [feedback, setFeedback] = useState("");
  const [error, setError] = useState("");
  const timers = useRef(new Map<string, number>());
  const credentialEpoch = useRef(0);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const clearSecrets = () => {
      credentialEpoch.current += 1;
      for (const timer of timers.current.values()) window.clearTimeout(timer);
      timers.current.clear();
      setRevealed({}); setPassphrases({}); setReplacements({});
      setName(""); setNewValue(""); setNewPassphrase("");
      setFeedback(""); setError("");
    };
    window.addEventListener("openagent-api-credentials-changed", clearSecrets);
    return () => {
      window.removeEventListener("openagent-api-credentials-changed", clearSecrets);
      for (const timer of timers.current.values()) window.clearTimeout(timer);
      timers.current.clear();
    };
  }, []);
  const refresh = () => client.invalidateQueries({ queryKey: advancedQueryKeys.route("security") });
  const store = async (event: FormEvent) => {
    event.preventDefault(); setError(""); setFeedback(""); setBusy(true);
    const value = newValue; const passphrase = newPassphrase;
    setNewValue(""); setNewPassphrase("");
    try {
      await apiPost("/api/security/secrets", { name: name.trim(), value, passphrase, description: "" });
      setName(""); setFeedback("Encrypted secret stored. Its value is not returned to this list."); await refresh();
    } catch (cause) { setError(apiConnectionMessage(cause)); }
    finally { setBusy(false); }
  };
  const reveal = async (secret: JsonRecord) => {
    const id = String(secret.id ?? ""); const passphrase = passphrases[id] ?? "";
    if (!id || !passphrase || !window.confirm(`Reveal "${String(secret.name ?? "this secret")}" for 15 seconds? This access is recorded by the security service.`)) return;
    const epoch = credentialEpoch.current;
    setError(""); setFeedback(""); setBusy(true);
    try {
      const response = await apiPost("/api/security/secrets/reveal", { secret_id: id, passphrase });
      if (epoch !== credentialEpoch.current) return;
      const revealedSecret = response.secret && typeof response.secret === "object" ? response.secret as JsonRecord : {};
      if (typeof revealedSecret.value !== "string") throw new Error("The security service did not return a secret value.");
      const previous = timers.current.get(id); if (previous) window.clearTimeout(previous);
      setRevealed((current) => ({ ...current, [id]: String(revealedSecret.value) }));
      setPassphrases((current) => ({ ...current, [id]: "" }));
      timers.current.set(id, window.setTimeout(() => { timers.current.delete(id); setRevealed((current) => { const next = { ...current }; delete next[id]; return next; }); }, 15_000));
      setFeedback("Secret revealed briefly. The security service records this access."); await refresh();
    } catch (cause) { if (epoch === credentialEpoch.current) setError(apiConnectionMessage(cause)); }
    finally { setBusy(false); }
  };
  const conceal = (id: string) => {
    const timer = timers.current.get(id); if (timer) window.clearTimeout(timer); timers.current.delete(id);
    setRevealed((current) => { const next = { ...current }; delete next[id]; return next; });
  };
  const rotate = async (secret: JsonRecord) => {
    const id = String(secret.id ?? ""); const passphrase = passphrases[id] ?? ""; const replacement = replacements[id] ?? "";
    if (!id || !passphrase || !replacement || !window.confirm(`Replace the encrypted value for "${String(secret.name ?? "this secret")}"? The action is recorded by the security service.`)) return;
    setError(""); setFeedback(""); setBusy(true);
    try {
      await apiPost("/api/security/secrets/rotate", { secret_id: id, value: replacement, passphrase });
      setPassphrases((current) => ({ ...current, [id]: "" })); setReplacements((current) => ({ ...current, [id]: "" })); conceal(id);
      setFeedback("Secret value replaced."); await refresh();
    } catch (cause) { setError(apiConnectionMessage(cause)); }
    finally { setBusy(false); }
  };
  return <div className="p-record-sections">
    <section className="p-card"><div className="p-card-heading"><h3>Encrypted secrets</h3><span className="p-fixture">{secrets.length} backend records</span></div>
      <p className="caption">Secret values are never loaded in the list. Reveal requires the vault passphrase, confirmation and a 15-second conceal timer. Secret changes require the security:admin scope when auth enforcement is enabled.</p>
      {!secrets.length ? <p className="muted small">No secret metadata was returned by the security service.</p> : secrets.map((secret, index) => { const id = String(secret.id ?? index); return <article className="p-record-section" key={id}>
        <div className="row between"><strong>{String(secret.name ?? "Unnamed secret")}</strong><span className="caption">{secret.encrypted === true ? "Encrypted" : "Encryption status unavailable"}</span></div>
        <p className="caption">{String(secret.description ?? "")} · {String(secret.status ?? "status unavailable")} · updated {String(secret.updated_at ?? "date unavailable")}</p>
        <label className="demo-form-field">Passphrase<input className="input" type="password" autoComplete="current-password" value={passphrases[id] ?? ""} onChange={(event) => setPassphrases((current) => ({ ...current, [id]: event.target.value }))} /></label>
        {!revealed[id] && <label className="demo-form-field">Replacement value<input className="input" type="password" autoComplete="new-password" value={replacements[id] ?? ""} onChange={(event) => setReplacements((current) => ({ ...current, [id]: event.target.value }))} /></label>}
        <div className="row">{revealed[id] != null ? <><code style={{ overflowWrap: "anywhere" }}>{revealed[id]}</code><button className="btn" type="button" onClick={() => conceal(id)}>Conceal now</button></> : <button className="btn" type="button" disabled={busy || !passphrases[id]} onClick={() => void reveal(secret)}>Reveal for 15 seconds</button>}
          <button className="btn danger" type="button" disabled={busy || !passphrases[id] || !replacements[id]} onClick={() => void rotate(secret)}>Replace secret value</button></div>
      </article>; })}
    </section>
    <section className="p-card"><div className="p-card-heading"><h3>Store a secret</h3></div>
      <form onSubmit={store}><label className="demo-form-field">Name<input className="input" value={name} onChange={(event) => setName(event.target.value)} required autoComplete="off" maxLength={200} /></label>
        <label className="demo-form-field">Secret value<input className="input" type="password" value={newValue} onChange={(event) => setNewValue(event.target.value)} required autoComplete="new-password" /></label>
        <label className="demo-form-field">Encryption passphrase<input className="input" type="password" value={newPassphrase} onChange={(event) => setNewPassphrase(event.target.value)} required autoComplete="current-password" /></label>
        <p className="caption">The value and passphrase are sent only on submit and cleared from the form immediately afterward. They are never rendered from the response.</p>
        <button className="btn primary" disabled={busy || !name.trim() || !newValue || !newPassphrase}>{busy ? "Saving…" : "Encrypt and store"}</button>
      </form>
    </section>
    {error && <p className="caption" role="alert">{error}</p>}{feedback && <p className="caption" role="status">{feedback}</p>}
  </div>;
}
