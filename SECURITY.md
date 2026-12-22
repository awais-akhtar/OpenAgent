# Security policy

This page describes what the software does for security today, which deployments we support, what is still missing, and how to report a vulnerability. OpenAgent is built for one user on one machine.

## Supported use

The only supported setup is a single user on loopback. The server binds to `127.0.0.1` by default. We do not support shared or internet-facing deployments: multi-user load and tenant isolation have not been tested by anyone outside the project, and the container and Kubernetes files are starting points, not a reviewed deployment. What we did measure is in [docs/production-readiness.md](docs/production-readiness.md).

## What is in place

- **Network.** There is no telemetry service. Audit records and runtime metrics stay on the host. Outbound calls to public destinations go through one shared egress path and need explicit approval. Some older network integrations have not been moved onto that path yet, so check which connectors are enabled and look at the host firewall before exposing the service.
- **Models.** Chat, agents, research and workflows all reach models through the shared gateway. External providers stay off unless the caller approves them for that request.
- **Storage.** Data lives in the configured data directory, and SQLite is the store of record.
- **Authentication.** Passwords are hashed with Argon2id. When authentication is enforced, protected routes check bearer tokens and scopes. The default rate limit is 360 general API requests per minute per client address (`openagent/domain/security/http_security.py`).
- **Secrets.** The secret vault and the encrypted envelopes use authenticated encryption with integrity checks (`openagent/domain/security/crypto.py`). If you need certified cryptographic modules or hardware-backed keys, you have to supply and validate those yourself.
- **Webhooks.** Delivery to HTTP and HTTPS targets is blocked unless the caller passes an approval flag.
- **Processes.** A shared process policy limits selected local command paths. Not every older subprocess integration goes through it yet. Whoever runs the system is still responsible for reviewing enabled permissions and third-party packages.
- **Local records.** These are stored locally: RBAC records, retention policies, sharing grants, egress approvals, audit-chain seals, API key hashes, plugin manifests, MCP configuration and webhook delivery logs.

## Known gaps

- Nobody outside the project has reviewed the security of this code.
- Multi-user deployment is unfinished: there is no shared database backend, no tenant-isolation review, and no backup and restore drill.
- The egress and process policies do not yet cover every legacy integration.

## Reporting a vulnerability

Please report it privately first, either through a private GitHub security advisory on this repository or by contacting the maintainer directly. Do not open a public issue. Include the affected version or commit, steps to reproduce, the impact, and a suggested fix if you have one.
