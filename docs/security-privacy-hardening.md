# Security and Privacy Routes

This page documents the `/api/security/` routes: the secret vault, retention, sharing, egress records, audit chain, privacy reports and sandbox profiles. The model they belong to is described in [privacy-security.md](privacy-security.md). The code is in `openagent/routes/security_routes.py`, `openagent/domain/security/security_privacy.py` and `openagent/domain/security/crypto.py`.

## Routes

| Area | Routes |
| --- | --- |
| Status | `GET /api/security/status` |
| Secret vault | `GET`, `POST /api/security/secrets`; `POST /api/security/secrets/reveal`; `POST /api/security/secrets/rotate` |
| Retention | `GET`, `POST /api/security/retention`; `POST /api/security/retention/apply` |
| Sharing | `GET`, `POST /api/security/shares`; `POST /api/security/shares/resolve` |
| Egress | `GET /api/security/egress`; `POST /api/security/egress/request`; `POST /api/security/egress/resolve` |
| Audit chain | `GET /api/security/audit-chain`; `GET /api/security/audit-chain/verify`; `POST /api/security/audit-chain/seal` |
| Privacy reports | `GET /api/security/privacy-reports`; `POST /api/security/privacy-report` |
| Sandbox | `GET`, `POST /api/security/sandbox-profiles`; `POST /api/security/sandbox/evaluate` |

## Secret vault

Secrets are encrypted before they are written to SQLite. New records use a versioned AES-256-GCM envelope with a random nonce and authenticated purpose and key metadata, produced by `openagent.domain.security.crypto`. The key is derived from a passphrase with scrypt. List routes never return plaintext; the reveal route returns it only when the caller supplies the passphrase.

Records in the older authenticated format stay readable. A successful read of one is followed by a verified rewrite in the current format. Key versions are recorded for rotation. The provider interface allows an operating-system keyring, KMS or HSM, but no such adapter is included or tested.

## Retention

A policy targets one of four tables: `events` (as `context_events`), `agent_runs`, `workflow_runs` and `developer_webhook_deliveries`, each by `created_at`. Applying a policy is a dry run unless deletion is requested explicitly. Other tables cannot be targeted.

## Sharing and egress

A sharing grant records a permission-based sharing intent and its revocation state. An egress record states why data may leave the machine, where it goes, who asked and whether it was approved or denied. Both are records; the routes do not by themselves block a network call elsewhere in the program, which is controlled by `allow_external` and provider configuration.

## Audit chain

The sealer hashes audit events into a linked chain. Verification recomputes the event hashes and links and reports missing or modified sealed records. The chain lives in the same database as the events, so someone who can rewrite the whole database can rewrite the chain. Anchors in `production_audit_anchors` ([production-runtime.md](production-runtime.md)) add a Merkle root and the previous anchor hash but are stored locally too.

## Sandbox profiles

A profile lists allowed permissions, network access, filesystem scopes and environment metadata. `POST /api/security/sandbox/evaluate` checks a request against a profile and returns a decision. Sandboxed plugin runs (`POST /api/production/sandbox/run`) record local audit events.
