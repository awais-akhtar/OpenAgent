# Production Runtime Routes

`openagent/application/production_runtime.py` and `openagent/routes/production_routes.py` provide the `/api/production/` routes: a policy engine, a job queue, audit anchors, a vector index, reranking, OIDC/JWKS validation, encrypted envelopes and sync bundles, connector adapters, local automation, packaging records, and planning records for GPU, fine-tuning and federated rounds. Everything is stored in the local SQLite database. Most of it records or plans an operation; it does not run an external service. Hosted package registries, hardware security modules, signed installer distribution, mobile store distribution and live connector polling need credentials and infrastructure that the repository does not supply.

Every mutating route writes a `production.*` audit event.

## Boundaries

- Connector adapters default to `local_fixture` mode. A live adapter is polled only when the request sets `allow_external=true`; otherwise the policy engine refuses.
- OIDC/JWKS validation runs locally, covering HS256 keys and RS256 with RSA arithmetic from the Python standard library.
- Crypto envelopes use a key derived from a passphrase and an integrity check. Sync bundles are encrypted before they are written; no transport to another device exists.
- `POST /api/production/automation/browser` simulates form handling on HTML the caller supplies. It opens no browser and makes no network request. Optional Playwright control is a separate tool; see [browser-automation.md](browser-automation.md).
- Sandboxed plugin runs apply a profile to the declarative plugin path. Arbitrary package code is not isolated.
- Hardware security key records store metadata only; no key is used for authentication.
- Media analysis uses metadata and text supplied by the caller, such as a transcript or OCR text. It does not run OCR or speech recognition itself.

## Routes

| Area | Routes |
| --- | --- |
| Status | `GET /api/production/status?project=core` |
| Policies | `POST /api/production/policies`, `POST /api/production/policies/evaluate` |
| Queue | `POST /api/production/queue`, `POST /api/production/queue/run-next`, `GET /api/production/queue?project=core` |
| Audit anchors | `POST /api/production/audit-anchor`, `GET /api/production/audit-anchors?project=core` |
| Vector index | `POST /api/production/vector/indexes`, `.../vector/upsert`, `.../vector/search` |
| Science and reranking | `POST /api/production/semantic/science`, `POST /api/production/rag/rerank` |
| OIDC | `POST /api/production/oidc/validate` |
| Crypto and sync | `POST /api/production/crypto/encrypt`, `.../crypto/decrypt`, `.../sync/devices`, `.../sync/bundles` |
| Connectors | `POST /api/production/connectors/adapters`, `.../connectors/poll` |
| Automation | `POST /api/production/automation/desktop`, `.../automation/browser` |
| Packaging | `POST /api/production/packages/app`, `.../marketplace/agents`, `.../sdk/publish` |
| Local AI planning | `POST /api/production/gpu/plan`, `.../finetune/jobs` |
| Proactive and federated | `POST /api/production/proactive/jobs`, `.../proactive/run`, `.../federated/rounds` |
| Sandbox | `POST /api/production/sandbox/profiles`, `.../sandbox/run` |

`run-next` takes one due job from the named queue and runs it in the request. The marketplace route records a package entry locally; there is no hosted marketplace.

## Audit anchors

An anchor is a row in `production_audit_anchors` holding a Merkle root and the hash of the previous anchor. The table is in the same database as the events, so it does not protect against someone who can rewrite that database.

## Command-line entry points

```powershell
openagent-desktop --status-json
openagent-desktop --feature-manifest-json
openagent-desktop --feature-smoke-json --project core
openagent-desktop --hard-audit-json --project hard-audit
openagent-hard-check --pretty --project hard-audit
openagent-production-proof
openagent-backup --data-dir <folder> list
```

[production-readiness.md](production-readiness.md) records the results of `openagent-hard-check` (18 of 18) and `openagent-production-proof` (10 of 10) on the last run.
