import { useState, type FormEvent } from "react";
import { KeyRound, LockKeyhole } from "lucide-react";
import { apiConnectionMessage, verifyDeveloperApiKey, type JsonRecord } from "../../../../api/client";

export function DeveloperApiKeyVerification() {
  const [keyValue, setKeyValue] = useState("");
  const [scope, setScope] = useState("");
  const [result, setResult] = useState<JsonRecord | null>(null);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);

  async function verifyKey(formEvent: FormEvent) {
    formEvent.preventDefault();
    const key = keyValue.trim();
    if (!key || pending) return;
    const requiredScope = scope.trim();
    setKeyValue("");
    setError("");
    setResult(null);
    setPending(true);
    try {
      setResult(await verifyDeveloperApiKey({ key, ...(requiredScope ? { scope: requiredScope } : {}) }));
    } catch (cause) {
      setError(apiConnectionMessage(cause));
    } finally {
      setPending(false);
    }
  }

  return <section className="p-card">
    <div className="p-card-heading">
      <h3>Verify an API key</h3>
      <span className="p-fixture"><LockKeyhole className="icon xs" aria-hidden="true" />developer scope</span>
    </div>
    <p className="muted small">The backend checks the key and reports only whether it is valid and which scopes it carries. The value is cleared from this form as soon as it is submitted and is never displayed.</p>
    <form onSubmit={verifyKey}>
      <label className="demo-form-field">API key<input className="input" type="password" autoComplete="off" value={keyValue} onChange={event => setKeyValue(event.target.value)} placeholder="Paste the key to check" /></label>
      <label className="demo-form-field">Required scope (optional)<input className="input" value={scope} onChange={event => setScope(event.target.value)} placeholder="developer:write" /></label>
      <button className="btn primary" type="submit" disabled={pending || !keyValue.trim()}><KeyRound className="icon sm" aria-hidden="true" />Verify key</button>
    </form>
    {error && <p className="caption" role="alert">{error}</p>}
    {result && <div className="demo-detail-grid section-space">
      <div><small>Valid</small><strong>{result.valid === true ? "Yes" : result.valid === false ? "No" : "Not reported"}</strong></div>
      <div><small>Key label</small><strong>{String(result.label ?? "Not reported")}</strong></div>
      <div><small>Key id</small><strong>{String(result.id ?? result.key_id ?? "Not reported")}</strong></div>
      <div><small>Scopes</small><strong>{Array.isArray(result.scopes) ? result.scopes.map(String).join(", ") || "none" : "Not reported"}</strong></div>
      <div><small>Scope satisfied</small><strong>{result.scope_allowed === true ? "Yes" : result.scope_allowed === false ? "No" : "Not reported"}</strong></div>
    </div>}
  </section>;
}
