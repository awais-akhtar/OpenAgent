import { activeProject } from '../../../../api/projectContext';
import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { apiConnectionMessage, type JsonRecord } from "../../../../api/client";
import { apiPost } from "../../shared";

function base64Url(bytes: Uint8Array): string {
  return btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

/** PKCE keeps the verifier in this browser window; only its challenge goes to the provider. */
async function pkce(): Promise<{ state: string; verifier: string; challenge: string }> {
  const state = base64Url(crypto.getRandomValues(new Uint8Array(24)));
  const verifier = base64Url(crypto.getRandomValues(new Uint8Array(32)));
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
  return { state, verifier, challenge: base64Url(new Uint8Array(hash)) };
}

export function OAuthMailboxConnect({ providers }: { providers: JsonRecord[] }) {
  const queryClient = useQueryClient();
  const [provider, setProvider] = useState("google");
  const [label, setLabel] = useState("");
  const [clientId, setClientId] = useState("");
  const [approved, setApproved] = useState(false);
  const [pending, setPending] = useState(false);
  const [notice, setNotice] = useState("");
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);
  const popup = useRef<Window | null>(null);
  const attempt = useRef(0);
  useEffect(() => {
    const cancel = () => {
      attempt.current += 1;
      if (timer.current) clearInterval(timer.current);
      timer.current = null;
      const activePopup = popup.current;
      popup.current = null;
      if (activePopup && !activePopup.closed) activePopup.close();
    };
    const credentialsChanged = () => {
      cancel();
      setPending(false);
      setApproved(false);
      setNotice("");
    };
    window.addEventListener("openagent-api-credentials-changed", credentialsChanged);
    return () => {
      window.removeEventListener("openagent-api-credentials-changed", credentialsChanged);
      cancel();
    };
  }, []);
  const definition = providers.find((item) => item.id === provider);
  // The provider navigates here without an API bearer header. The public UI
  // page lets the opener read the code; token exchange still uses apiPost.
  const redirectUri = `${window.location.origin}/`;
  const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(window.location.hostname);

  async function connect() {
    const opened = window.open("about:blank", "openagent-mail-oauth", "width=650,height=760");
    if (!opened) { setNotice("The sign-in window was blocked. Allow pop-ups for this site and try again."); return; }
    popup.current = opened;
    const currentAttempt = ++attempt.current;
    const cancelled = () => currentAttempt !== attempt.current;
    setPending(true); setNotice("");
    try {
      const proof = await pkce();
      if (cancelled()) return;
      const configured = await apiPost("/api/communication/oauth/accounts/configure", {
        provider, platform: "email", project: activeProject(), label: label.trim() || provider,
        client_id: clientId.trim(), auth_endpoint: definition?.auth_endpoint,
        token_endpoint: definition?.token_endpoint, redirect_uri: redirectUri,
      });
      if (cancelled()) return;
      const account = configured.account as JsonRecord;
      const authorization = await apiPost("/api/communication/oauth/authorize-url", {
        account_id: account.id, state: proof.state, code_challenge: proof.challenge,
      });
      if (cancelled()) return;
      opened.location.href = String(authorization.authorization_url);
      const started = Date.now();
      timer.current = setInterval(async () => {
        if (opened.closed || Date.now() - started > 120_000) {
          if (timer.current) clearInterval(timer.current);
          timer.current = null;
          if (popup.current === opened) popup.current = null;
          if (!opened.closed) opened.close();
          setPending(false);
          setNotice("Sign-in was cancelled or timed out. Try again when ready.");
          return;
        }
        let callback: URL;
        try { callback = new URL(opened.location.href); } catch { return; } // Provider page has a different origin.
        if (callback.origin !== window.location.origin || callback.pathname !== "/") return;
        if (timer.current) clearInterval(timer.current);
        timer.current = null;
        try { opened.history.replaceState(null, "", "/"); } catch { /* Closing the callback window still removes its URL. */ }
        opened.close(); popup.current = null;
        if (callback.searchParams.get("state") !== proof.state) { setNotice("Sign-in state did not match. No token was saved."); setPending(false); return; }
        const code = callback.searchParams.get("code");
        if (!code) { setNotice(callback.searchParams.get("error") || "The provider did not return an authorization code."); setPending(false); return; }
        try {
          await apiPost("/api/communication/oauth/refresh", {
            account_id: account.id, authorization_code: code, code_verifier: proof.verifier, allow_external: true,
          });
          if (cancelled()) return;
          await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("communications") });
          if (cancelled()) return;
          setNotice("Mailbox account connected. Select it under Sign in to your mailbox, then test login.");
          setApproved(false);
        } catch (error) { if (!cancelled()) setNotice(apiConnectionMessage(error)); }
        finally { if (!cancelled()) setPending(false); }
      }, 500);
    } catch (error) {
      if (cancelled()) return;
      opened.close(); popup.current = null;
      setNotice(apiConnectionMessage(error)); setPending(false);
    }
  }

  return <div className="p-record-section section-space">
    <h4>Connect a mail account with OAuth</h4>
    <p className="caption">Register this loopback redirect URL with a desktop/native OAuth client: <code>{redirectUri}</code>. Enter that app registration's client ID. Sign-in opens your provider in a separate window.</p>
    {!loopback && <p className="caption">Open OpenAgent at localhost or 127.0.0.1 on this computer to connect an OAuth mailbox.</p>}
    <div className="stack">
      <label className="demo-form-field">Mail provider<select className="input" value={provider} onChange={(event) => setProvider(event.target.value)}><option value="google">Google</option><option value="microsoft">Microsoft 365</option></select></label>
      <label className="demo-form-field">Account label<input className="input" value={label} onChange={(event) => setLabel(event.target.value)} placeholder="Work mail" /></label>
      <label className="demo-form-field">OAuth client ID<input className="input" value={clientId} onChange={(event) => setClientId(event.target.value)} autoComplete="off" /></label>
      <label className="caption"><input type="checkbox" checked={approved} onChange={(event) => setApproved(event.target.checked)} /> Open the provider sign-in page and exchange its code for a mail token</label>
      <button type="button" className="btn" disabled={!loopback || !approved || !clientId.trim() || pending || !definition} onClick={connect}>{pending ? "Connecting…" : "Connect account"}</button>
    </div>
    {notice && <p className="caption" role="status">{notice}</p>}
  </div>;
}
