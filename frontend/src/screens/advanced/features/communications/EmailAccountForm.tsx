import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiConnectionMessage, type JsonRecord } from "../../../../api/client";
import { apiPost } from "../../shared";

// Mail servers for common providers. IMAP reads the inbox, SMTP sends.
const PRESETS: Record<string, { label: string; imap_host: string; imap_port: number; smtp_host: string; smtp_port: number; smtp_ssl: boolean; hint: string }> = {
  gmail: { label: "Gmail", imap_host: "imap.gmail.com", imap_port: 993, smtp_host: "smtp.gmail.com", smtp_port: 465, smtp_ssl: true, hint: "Use a Google app password (Account › Security › App passwords), not your normal password." },
  outlook: { label: "Outlook / Microsoft 365", imap_host: "outlook.office365.com", imap_port: 993, smtp_host: "smtp.office365.com", smtp_port: 587, smtp_ssl: false, hint: "Microsoft 365 requires OAuth for IMAP and SMTP. Configure a connected OAuth account before testing this mailbox." },
  custom: { label: "Other (enter servers)", imap_host: "", imap_port: 993, smtp_host: "", smtp_port: 465, smtp_ssl: true, hint: "Enter the IMAP and SMTP servers your provider documents." },
};

/** Sign in to a mailbox. The password is encrypted by the backend and never shown again. */
export function EmailAccountForm({ connector, accounts = [] }: { connector?: JsonRecord; accounts?: JsonRecord[] }) {
  const queryClient = useQueryClient();
  const saved = (connector?.config ?? {}) as JsonRecord;
  const passwordSaved = saved.imap_password_saved === true || saved.smtp_password_saved === true;
  const [preset, setPreset] = useState(() => !saved.imap_host || saved.provider === "google" || saved.imap_host === PRESETS.gmail.imap_host ? "gmail" : saved.provider === "microsoft" || saved.imap_host === PRESETS.outlook.imap_host ? "outlook" : "custom");
  const [address, setAddress] = useState(String(saved.imap_username ?? ""));
  const [password, setPassword] = useState("");
  const [oauthAccountId, setOauthAccountId] = useState(String(saved.oauth_account_id ?? ""));
  const [authMethod, setAuthMethod] = useState(saved.oauth_account_id ? "oauth" : "password");
  const [imapHost, setImapHost] = useState(String(saved.imap_host ?? PRESETS.gmail.imap_host));
  const [imapPort, setImapPort] = useState(String(saved.imap_port ?? PRESETS.gmail.imap_port));
  const [smtpHost, setSmtpHost] = useState(String(saved.smtp_host ?? PRESETS.gmail.smtp_host));
  const [smtpPort, setSmtpPort] = useState(String(saved.smtp_port ?? PRESETS.gmail.smtp_port));
  const [smtpSsl, setSmtpSsl] = useState(saved.smtp_ssl !== false);
  const [notice, setNotice] = useState("");
  const [allowLoginTest, setAllowLoginTest] = useState(false);

  function choosePreset(key: string) {
    const next = PRESETS[key];
    setPreset(key);
    if (key === "outlook") setAuthMethod("oauth");
    setImapHost(next.imap_host); setImapPort(String(next.imap_port));
    setSmtpHost(next.smtp_host); setSmtpPort(String(next.smtp_port)); setSmtpSsl(next.smtp_ssl);
  }

  const save = useMutation({
    mutationFn: (enabled: boolean) => apiPost("/api/communication/connectors/configure", {
      platform: "email", enabled,
      config: {
        provider: preset === "gmail" ? "google" : preset === "outlook" ? "microsoft" : "generic",
        imap_host: imapHost.trim(), imap_port: Number(imapPort), imap_username: address.trim(), imap_ssl: true,
        smtp_host: smtpHost.trim(), smtp_port: Number(smtpPort), smtp_username: address.trim(), smtp_from: address.trim(),
        smtp_ssl: smtpSsl, smtp_starttls: !smtpSsl,
        ...(authMethod === "oauth" ? { oauth_account_id: oauthAccountId, imap_oauth_account_id: oauthAccountId, smtp_oauth_account_id: oauthAccountId } : {}),
        // Left out when empty, so the saved password is kept.
        ...(authMethod === "password" && password ? { imap_password: password, smtp_password: password } : {}),
      },
    }),
    onSuccess: async (_result, enabled) => {
      setPassword("");
      setNotice(enabled ? "Mailbox saved. Nothing has been contacted yet; use Sync email inbox below when you are ready." : "Mailbox turned off. Your saved settings are kept.");
      await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("communications") });
    },
    onError: (error) => setNotice(apiConnectionMessage(error)),
  });
  const verify = useMutation({
    mutationFn: () => apiPost("/api/communication/connectors/email/verify", { allow_external: true }),
    onSuccess: () => { setNotice("IMAP and SMTP login verified. No mail was read or sent."); setAllowLoginTest(false); },
    onError: (error) => setNotice(apiConnectionMessage(error)),
  });

  const eligibleAccounts = accounts.filter((item) => item.platform === "email" && item.token_present === true && (preset === "custom" || String(item.provider) === (preset === "outlook" ? "microsoft" : "google")));
  const ready = address.trim() && imapHost.trim() && smtpHost.trim() && (authMethod === "oauth" ? eligibleAccounts.some((item) => item.id === oauthAccountId) : preset !== "outlook" && (password || passwordSaved));
  return <div className="p-record-section section-space">
    <h4>Sign in to your mailbox</h4>
    <p className="caption">{PRESETS[preset].hint} Saved credentials are used only when you test login, send mail, or press Sync.</p>
    <form className="stack" onSubmit={(event) => { event.preventDefault(); setNotice(""); save.mutate(true); }}>
      <label className="demo-form-field">Provider<select className="input" value={preset} onChange={(event) => choosePreset(event.target.value)}>{Object.entries(PRESETS).map(([key, item]) => <option key={key} value={key}>{item.label}</option>)}</select></label>
      <label className="demo-form-field">Email address<input className="input" type="email" autoComplete="off" required value={address} onChange={(event) => setAddress(event.target.value)} placeholder="you@example.com" /></label>
      <label className="demo-form-field">Authentication<select className="input" value={authMethod} onChange={(event) => setAuthMethod(event.target.value)}><option value="password" disabled={preset === "outlook"}>App password</option><option value="oauth">Connected OAuth account</option></select></label>
      {authMethod === "oauth" ? <label className="demo-form-field">OAuth account<select className="input" value={oauthAccountId} onChange={(event) => setOauthAccountId(event.target.value)} required><option value="">Select a connected account</option>{eligibleAccounts.map((item) => <option key={String(item.id)} value={String(item.id)}>{String(item.label ?? item.provider ?? item.id)}</option>)}</select></label> : <label className="demo-form-field">App password<input className="input" type="password" autoComplete="new-password" value={password} onChange={(event) => setPassword(event.target.value)} placeholder={passwordSaved ? "Saved — leave empty to keep it" : "App password"} required={!passwordSaved} /></label>}
      <div className="row">
        <label className="demo-form-field flex1">IMAP server (incoming)<input className="input" required value={imapHost} onChange={(event) => setImapHost(event.target.value)} /></label>
        <label className="demo-form-field">Port<input className="input" type="number" min={1} max={65535} required value={imapPort} onChange={(event) => setImapPort(event.target.value)} /></label>
      </div>
      <div className="row">
        <label className="demo-form-field flex1">SMTP server (outgoing)<input className="input" required value={smtpHost} onChange={(event) => setSmtpHost(event.target.value)} /></label>
        <label className="demo-form-field">Port<input className="input" type="number" min={1} max={65535} required value={smtpPort} onChange={(event) => setSmtpPort(event.target.value)} /></label>
      </div>
      <div className="row">
        <button className="btn primary" type="submit" disabled={!ready || save.isPending}>{save.isPending ? "Saving…" : passwordSaved ? "Update mailbox" : "Save mailbox"}</button>
        {connector?.enabled === true && <button className="btn" type="button" disabled={save.isPending} onClick={() => { setNotice(""); save.mutate(false); }}>Turn off</button>}
        {passwordSaved && <span className="caption" role="status">Password saved</span>}
      </div>
    </form>
    {connector?.enabled === true && <div className="stack">
      <label className="caption"><input type="checkbox" checked={allowLoginTest} onChange={(event) => setAllowLoginTest(event.target.checked)} /> Allow a connection to my IMAP and SMTP servers to check login</label>
      <button className="btn" type="button" disabled={!allowLoginTest || verify.isPending || save.isPending} onClick={() => { setNotice(""); verify.mutate(); }}>{verify.isPending ? "Testing login…" : "Test login"}</button>
    </div>}
    {notice && <p className="caption" role={save.isError || verify.isError ? "alert" : "status"}>{notice}</p>}
  </div>;
}
