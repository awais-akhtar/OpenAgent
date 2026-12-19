import { type LucideIcon, CloudOff } from 'lucide-react';
import { TabList } from '../../components/TabList';
import { useQueryClient, useQuery, useMutation } from '@tanstack/react-query';
import { useState, useEffect } from 'react';
import { getApiToken, apiGet, apiPost, setApiToken, apiConnectionMessage } from '../../api/client';

export { mergeEventPage as mergeAgentEventPage } from '../../api/eventPages';

export const pageMotion = {
  initial: { opacity: 0, y: 7 },
  animate: { opacity: 1, y: 0 },
  transition: { duration: 0.22, ease: "easeOut" as const },
};

export function Icon({ icon: Component, size = "sm" }: { icon: LucideIcon; size?: string }) {
  return <Component aria-hidden="true" className={`icon ${size}`} />;
}

export function Tabs({ items, selected, onSelect }: { items: string[]; selected: string; onSelect: (value: string) => void }) {
  return <TabList items={items} value={selected} onChange={onSelect} ariaLabel="View options" />;
}

export function PageHeading({ title, subtitle }: { title: string; subtitle: string }) {
  return <div className="page-heading"><div><h1>{title}</h1><p>{subtitle}</p></div></div>;
}

/** An empty state. `offline` is only for a service that did not answer, not for an empty result. */
export function Disconnected({ icon: IconComponent = CloudOff, title, detail, offline = false }: { icon?: LucideIcon; title: string; detail: string; offline?: boolean }) {
  return (
    <div className="empty" role="status">
      <Icon icon={IconComponent} size="lg" />
      <h3>{title}</h3>
      <p>{detail}</p>
      {offline && <div className="row gap6 caption"><span className="status-dot" style={{ background: "var(--muted-2)" }} />Backend connection not available</div>}
    </div>
  );
}

export function OwnerSessionCard() {
  const queryClient = useQueryClient();
  const [token, setToken] = useState(getApiToken);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [otpCode, setOtpCode] = useState("");
  const [message, setMessage] = useState("");
  useEffect(() => {
    const syncToken = () => setToken(getApiToken());
    window.addEventListener("openagent-api-credentials-changed", syncToken);
    return () => window.removeEventListener("openagent-api-credentials-changed", syncToken);
  }, []);
  const currentUser = useQuery({
    queryKey: ["auth", "current-user"],
    queryFn: ({ signal }) => apiGet<{ user?: Record<string, unknown> }>("/api/auth/me", signal),
    enabled: Boolean(token), retry: false,
  });
  const login = useMutation({
    mutationFn: () => apiPost<{ access_token?: string }>("/api/auth/login", { username_or_email: username.trim(), password, otp_code: otpCode.trim() }),
    onSuccess: async result => {
      if (!result.access_token) { setMessage("The backend did not return an authenticated session."); return; }
      setApiToken(result.access_token);
      setToken(result.access_token);
      setPassword("");
      setOtpCode("");
      setMessage("Signed in to this browser tab. Your session is stored for this tab only.");
      await queryClient.invalidateQueries();
    },
    onError: error => setMessage(`Sign-in failed: ${apiConnectionMessage(error)}`),
  });
  const refresh = useMutation({
    mutationFn: () => apiPost<{ access_token?: string }>("/api/auth/refresh", { refresh_token: getApiToken() }),
    onSuccess: async result => {
      if (!result.access_token) { setMessage("The backend did not return a refreshed session. Sign in again."); return; }
      setApiToken(result.access_token);
      setToken(result.access_token);
      setMessage("Session renewed.");
      await queryClient.invalidateQueries();
    },
    onError: error => setMessage(`Session renewal failed: ${apiConnectionMessage(error)} Sign in again to continue.`),
  });
  const logout = useMutation({
    mutationFn: () => apiPost<{ revoked?: boolean }>("/api/auth/logout", {}),
    onSuccess: result => setMessage(result.revoked ? "Signed out of this browser tab." : "Browser credentials cleared."),
    onError: error => setMessage(`The backend could not confirm sign-out: ${apiConnectionMessage(error)} Browser credentials were cleared.`),
    onSettled: () => {
      setApiToken("");
      setToken("");
      void queryClient.invalidateQueries();
    },
  });
  const user = currentUser.data?.user;
  const isSession = typeof user?.session_id === "string";
  return <div className="card setting-group" aria-label="Owner session">
    <h3>Owner sign-in</h3>
    <p className="muted small">Sign in with the owner account for this OpenAgent installation. Credentials stay in this browser tab; this does not create another account.</p>
    {currentUser.isLoading && <p className="caption" role="status">Checking this browser's session…</p>}
    {currentUser.isSuccess && <div className="settings-line"><span className="flex1"><strong>{String(user?.display_name ?? user?.username ?? "Owner")}</strong><small>{isSession ? "Authenticated owner session" : "Authenticated API token"}</small></span><span className="caption">Connected</span></div>}
    {currentUser.isError && token && <p className="caption" role="alert">Saved credentials are not accepted by the backend. Sign in again.</p>}
    {!currentUser.isSuccess && <form onSubmit={event => { event.preventDefault(); setMessage(""); login.mutate(); }}>
      <label className="demo-form-field">Username or email<input className="input" autoComplete="username" required value={username} onChange={event => setUsername(event.target.value)} /></label>
      <label className="demo-form-field">Password<input className="input" type="password" autoComplete="current-password" required value={password} onChange={event => setPassword(event.target.value)} /></label>
      <label className="demo-form-field">Authenticator code (if enabled)<input className="input" inputMode="numeric" autoComplete="one-time-code" value={otpCode} onChange={event => setOtpCode(event.target.value)} /></label>
      <button className="btn primary" type="submit" disabled={login.isPending}>{login.isPending ? "Signing in…" : "Sign in"}</button>
    </form>}
    {currentUser.isSuccess && <div className="row section-space">
      {isSession && <button className="btn" type="button" disabled={refresh.isPending} onClick={() => { setMessage(""); refresh.mutate(); }}>{refresh.isPending ? "Renewing…" : "Renew session"}</button>}
      <button className="btn" type="button" disabled={logout.isPending} onClick={() => { setMessage(""); logout.mutate(); }}>{logout.isPending ? "Signing out…" : isSession ? "Sign out" : "Clear browser token"}</button>
    </div>}
    {message && <p className="caption section-space" role={message.includes("failed") || message.includes("not accepted") ? "alert" : "status"}>{message}</p>}
  </div>;
}
