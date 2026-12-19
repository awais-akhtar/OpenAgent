# Developer Platform and Extensibility

The developer platform is a set of SQLite-backed registries and a small set of HTTP routes for programmatic access: API keys, webhooks, plugin and tool manifests, MCP server records, extension package records, a generated Python SDK, and an integration hub. Code: `openagent/domain/developer/developer.py`, `integration_hub.py`, and `routes/developer_routes.py`, `routes/integrations_routes.py`. It is separate from the main desktop workflow, which does not depend on it; the Settings and Advanced screens call some of these routes.

Shared tool execution, MCP invocation and compute planning are documented in `docs/unified-runtime-and-capability-routing.md`.

## Registries

| Registry | Routes (`/api/developer/`) | Notes |
|---|---|---|
| Status, schema | `GET status`, `GET schema` | Counts of each registry and the GraphQL field list |
| API keys | `GET`/`POST api-keys`, `DELETE api-keys/{id}`, `POST api-keys/verify` | Key format `oa_dev_` plus a random token; default scope `api.read`. Only the SHA-256 hash is stored and the key is returned once |
| Webhooks | `GET`/`POST webhooks`, `PUT`/`DELETE webhooks/{id}`, `POST webhooks/dispatch`, `GET webhook-deliveries` | Target scheme must be `http`, `https` or `log` |
| Plugins | `GET`/`POST plugins` | Manifest records; nothing is executed |
| Tools | `GET`/`POST tools`, `POST tools/invoke` | Built-in handlers: `echo`, `context.search`, `graphql.query`. Other registered handlers return the input and a `registered` flag |
| MCP | `GET mcp`, `GET`/`POST mcp/servers` | Name, command, args and environment records |
| Extensions | `GET`/`POST extensions` | Package records, seeded with one `starter-plugin` template |
| SDK | `GET`/`POST sdk` | Only language `python` |

A tool that declares permissions returns `approval_required` unless the invocation passes `approved`. The flag is supplied by the caller and is not checked against an approval record; use `/api/tools/runtime/execute` for approval-bound execution.

Webhook dispatch delivers to every enabled webhook whose event matches or is `*`. A `log://` target writes a delivery record only. An `http(s)` target is delivered only when the request sets `allow_network` true; otherwise the delivery is recorded as `blocked`.

## GraphQL-style endpoint

`POST /api/graphql` and `POST /api/developer/graphql` accept a query over root fields only (no mutations, no nested selection resolution beyond the root). Fields: `health`, `context`, `agents`, `models`, `workflows`, `workspace`, `assistant`, `semantic`, `media`, `voice`, `production`, `developerStatus`, `webhooks`, `plugins`, `tools`, `mcp`, `extensions`. The endpoint is read-only and makes no network call.

```bash
curl -X POST http://127.0.0.1:8765/api/graphql \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"{ health developerStatus tools }\"}"
```

## Generated Python SDK

`POST /api/developer/sdk` with `{"language":"python"}` returns `openagent_client.py`, `agent_sdk.py`, `workflow_sdk.py`, `plugin_sdk.py` and a `README.md`. The files use only the standard library. No package is published and no package signing exists.

## Integration hub

`/api/integrations/`: `status`, `parity`, `pairing-codes` (create, list, `redeem`), `preferences`, `diagnostics`, `backups`, `safe-shell`.

- Pairing codes are stored hashed, expire, and are shown in plaintext once at creation. Redeeming one returns a device token whose hint is recorded.
- `safe-shell` runs one of three fixed commands by key, without a shell: `python-version`, `storage-health`, `hard-check`. Arbitrary command strings are rejected.
- Backups are written under the local data directory.

## Limits

Registry records are configuration. A plugin or extension manifest does not load code. Developer API keys are checked only by `api-keys/verify`; no other route was found to require them. Records are not partitioned by project in this module.
