# Privacy and Security Model

This page states where user data lives, which actions can send it elsewhere, and which controls the code implements. The routes and storage details of those controls are in [security-privacy-hardening.md](security-privacy-hardening.md). The vulnerability reporting policy is in `SECURITY.md` at the repository root. There has been no independent security review ([production-readiness.md](production-readiness.md)).

## Defaults

- The server binds to loopback. A bind to a non-loopback address is refused unless the deployment mode is `team` or `enterprise` and authentication is enforced.
- The server answers only requests whose `Host` header names the local machine, and write requests carrying an `Origin` header must match `Host` or appear in `OPENAGENT_TRUSTED_ORIGINS` ([deployment.md](deployment.md)).
- Data is stored in the local SQLite database and data directory. The code starts no telemetry.
- External model providers and connectors are off until configured. Connector operations that would contact a remote service need `allow_external=true` in the request.
- Chat answers come from a local model when one is available, and otherwise from a built-in offline message. A configured external provider is used only when selected.

## Trust boundaries

| Boundary | Meaning |
| --- | --- |
| Local | The user's machine. The default. |
| Private network | A LAN, VPN or cluster reaching the server through a TLS proxy. Needs authentication. |
| External provider | A hosted model, mail, calendar or other API. Prompts and data sent there leave the machine. Providers that do this declare a privacy warning in the model gateway. |

## Implemented controls

- Encrypted secret vault (AES-256-GCM, scrypt-derived key), with reveal and rotation routes.
- Retention policies for four tables, applied as a dry run first.
- Sharing grants with revocation.
- Egress requests recorded with a decision.
- Audit events for mutating actions and a hash-chained audit seal that can be verified.
- Privacy reports and sandbox policy profiles that requests are evaluated against.
- Bearer-token authentication with scoped API tokens, login throttling and a per-client rate limit (360 general requests per minute per address by default).

## Not implemented

- Encryption of memory, events or backups. Only the secret vault encrypts its contents.
- Hardware security key authentication. The production runtime stores key metadata records only.
- A sandbox for arbitrary plugin code. The declarative plugin path is bounded; package code is not isolated.
- Per-account isolation of all data. Only routes that filter by owner isolate accounts ([production-readiness.md](production-readiness.md)).
- Anchoring of the audit chain outside the local database.
