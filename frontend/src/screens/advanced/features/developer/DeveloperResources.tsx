import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { Answered } from "../../../../components/loadState";
import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ADVANCED_SECTION_ERROR, apiConnectionMessage, revokeDeveloperApiKey, type JsonRecord } from "../../../../api/client";
import { KeyRound, LockKeyhole, Network, Shield, X } from "lucide-react";
import { rowsOf } from '../../shared';
import { DeveloperApiKeyVerification } from './DeveloperApiKeyVerification';
import { DeveloperWebhookLifecycle } from './DeveloperWebhookLifecycle';
import * as Dialog from "../../../../components/ui/dialog";

export function DeveloperResources({ tab, data }: { tab: string; data?: Record<string, JsonRecord> }) {
  const client = useQueryClient();
  const [pendingRevoke, setPendingRevoke] = useState<JsonRecord | null>(null);
  const [revokeError, setRevokeError] = useState("");
  const [revokeFeedback, setRevokeFeedback] = useState("");
  const revoke = useMutation({
    mutationFn: (keyId: string) => revokeDeveloperApiKey(keyId),
    onSuccess: async () => {
      setRevokeError("");
      setRevokeFeedback("API key revoked. It can no longer authenticate requests.");
      setPendingRevoke(null);
      await client.invalidateQueries({ queryKey: advancedQueryKeys.route("developer") });
    },
    onError: cause => { setRevokeFeedback(""); setRevokeError(apiConnectionMessage(cause)); },
  });

  const rows = (name: string): JsonRecord[] => {
    const collection: Record<string, string> = { keys: "api_keys", webhooks: "webhooks", deliveries: "deliveries", scopes: "scopes", servers: "servers", plugins: "plugins", extensions: "packages" };
    const value = data?.[name]?.[collection[name] ?? name];
    return rowsOf(value);
  };
  // A refused or failed read is not an empty collection: say why instead.
  const failure = (name: string) => data?.[name]?.[ADVANCED_SECTION_ERROR] as string | undefined;
  const count = (name: string, records: JsonRecord[]) => failure(name) ? "unavailable" : `${records.length} records`;
  const empty = (name: string, text: string) => <p className="muted small" role={failure(name) ? "alert" : undefined}>{failure(name) ?? text}</p>;
  
  if (tab === "API keys") {
    const keys = rows("keys");
    const scopes = rows("scopes");
    return <><section className="p-card"><div className="p-card-heading"><h3>Issued API keys</h3><span className="p-fixture">{count("keys", keys)}</span></div>
      {revokeError && <p role="alert" className="caption">Could not revoke API key: {revokeError}</p>}{revokeFeedback && <p role="status" className="caption">{revokeFeedback}</p>}
      {!keys.length ? empty("keys", "No API keys are registered. New key tokens are shown once after creation.") : <div className="p-record-sections">{keys.map((key, index) => { const keyId = String(key.id ?? ""); const label = String(key.label ?? "API key"); const active = String(key.status ?? "unknown") === "active"; return <article className="p-record-section" key={keyId || index}><div className="row between"><h4>{label}</h4>{active && <button className="btn sm" type="button" disabled={revoke.isPending || !keyId} aria-label={`Revoke API key ${label}`} onClick={() => { setRevokeError(""); setRevokeFeedback(""); setPendingRevoke(key); }}><KeyRound className="icon sm" aria-hidden="true"/>Revoke</button>}</div><p className="caption">{String(key.status ?? "unknown")} · created {String(key.created_at ?? "date unavailable")} · last used {String(key.last_used_at || "never")}</p><p className="caption">Scopes: {Array.isArray(key.scopes) ? key.scopes.map(String).join(", ") : "not reported"}</p></article>; })}</div>}
      <div className="p-note section-space"><Shield className="icon sm" aria-hidden="true" /><span>{scopes.length ? `${scopes.length} permissions are available from the backend scope catalog. Choose only the permissions this key needs.` : "The backend scope catalog could not be read. Key creation is unavailable until the supported permissions can be verified."}</span></div>
    </section>
    <DeveloperApiKeyVerification />
    <Dialog.Root open={Boolean(pendingRevoke)} onOpenChange={open => { if (!open && !revoke.isPending) setPendingRevoke(null); }}>
      <Dialog.Portal><Dialog.Overlay/><Dialog.Content className="advanced-integration-dialog">
        <div className="advanced-integration-heading"><Dialog.Title className="second-app-dialog-title">Revoke this API key?</Dialog.Title><Dialog.Close asChild><button className="icon-button" type="button" aria-label="Close confirmation"><X size={16} aria-hidden="true"/></button></Dialog.Close></div>
        <Dialog.Description className="second-app-dialog-description">The key will immediately stop authenticating requests. Its audit record remains available; the secret cannot be recovered.</Dialog.Description>
        <p className="caption">{String(pendingRevoke?.label ?? "API key")} · {Array.isArray(pendingRevoke?.scopes) ? pendingRevoke.scopes.map(String).join(", ") : "scopes unavailable"}</p>
        <div className="advanced-integration-actions"><button type="button" className="btn" disabled={revoke.isPending} onClick={() => setPendingRevoke(null)}>Cancel</button><button type="button" className="btn danger" disabled={revoke.isPending} onClick={() => { const keyId = String(pendingRevoke?.id ?? ""); if (keyId) revoke.mutate(keyId); else { setRevokeError("The API key has no id."); setPendingRevoke(null); } }}>{revoke.isPending ? "Revoking…" : "Revoke API key"}</button></div>
      </Dialog.Content></Dialog.Portal>
    </Dialog.Root>
    </>;
  }
  if (tab === "Webhooks" || tab === "Activity") {
    const webhooks = rows("webhooks");
    const deliveries = rows("deliveries");
    return <>
      {tab === "Webhooks" && <section className="p-card"><div className="p-card-heading"><h3>Registered webhooks</h3><span className="p-fixture">{count("webhooks", webhooks)}</span></div>
        {!webhooks.length ? empty("webhooks", "No webhooks registered.") : <div className="p-record-sections">{webhooks.map((webhook, index) => <article className="p-record-section" key={String(webhook.id ?? index)}><h4>{String(webhook.event ?? "*")}</h4><p className="caption">{String(webhook.target_url ?? "Target unavailable")} · {webhook.enabled === true ? "enabled" : "disabled"}</p><p className="caption">Updated {String(webhook.updated_at ?? "date unavailable")}</p></article>)}</div>}
      </section>}
      {tab === "Webhooks" && <DeveloperWebhookLifecycle webhooks={webhooks} />}
      <section className="p-card"><div className="p-card-heading"><h3>Delivery history</h3><span className="p-fixture">{count("deliveries", deliveries)}</span></div>
        {!deliveries.length ? empty("deliveries", "No delivery records. This screen does not send test events.") : <div className="p-record-sections">{deliveries.slice(0, 50).map((delivery, index) => <article className="p-record-section" key={String(delivery.id ?? index)}><h4>{String(delivery.event ?? "Webhook event")}</h4><p className="caption">{String(delivery.status ?? "status unavailable")} · webhook {String(delivery.webhook_id ?? "unknown")} · {String(delivery.created_at ?? "date unavailable")}</p></article>)}</div>}
      </section>
    </>;
  }
  if (tab === "MCP") {
    const servers = rows("servers");
    return <section className="p-card"><div className="p-card-heading"><h3>MCP servers</h3><span className="p-fixture">{count("servers", servers)}</span></div>{!servers.length ? empty("servers", "No MCP servers registered.") : <div className="p-record-sections">{servers.map((server, index) => <article className="p-record-section" key={String(server.id ?? index)}><h4>{String(server.name ?? "MCP server")}</h4><p className="caption">{String(server.status ?? (server.enabled === false ? "disabled" : "registered"))}</p></article>)}</div>}<div className="p-note section-space"><LockKeyhole className="icon sm" aria-hidden="true" /><span>Server registration accepts executable commands and environment values. This workspace does not collect or persist command credentials.</span></div></section>;
  }
  if (tab === "Connections") {
    const status = data?.status ?? {};
    const plugins = rows("plugins");
    const extensions = rows("extensions");
    
    
    return <section className="p-card"><div className="p-card-heading"><h3>Developer connections</h3></div><div className="p-record-sections"><p className="caption">Backend platform status: {String(status.status ?? "response received; no status field reported")}</p>{failure("plugins") ?? failure("extensions") ? <p className="caption" role="alert">{failure("plugins") ?? failure("extensions")}</p> : <p className="caption">Registered plugins: {plugins.length} · extensions: {extensions.length}</p>}</div><div className="p-note section-space"><Network className="icon sm" aria-hidden="true" /><span>No general integration-connect endpoint is exposed by this service.</span></div></section>;
  }
  return <section className="p-card"><div className="p-card-heading"><h3>{tab}</h3></div><Answered><p className="muted small">No matching developer API resource is available.</p></Answered></section>;
}
