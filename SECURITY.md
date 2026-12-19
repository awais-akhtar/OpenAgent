# Security policy

This policy describes the software's current security behavior, supported deployment scope, known limitations, and vulnerability reporting process. OpenAgent is designed for one user on one machine.

## Supported use

The supported configuration is a single user on loopback. The server binds to `127.0.0.1` by default. Shared or internet-facing deployment is not supported: multi-user load and tenant isolation have not been tested externally, and the container and Kubernetes files are starting points rather than a reviewed deployment. See [docs/production-readiness.md](docs/production-readiness.md) for what was measured.

## Observed security controls

- **Network.** No telemetry service is configured. Audit records and runtime metrics stay on the host. Outbound calls to public destinations go through a shared egress path that needs explicit approval. Some older network integrations have not been migrated to that path; review enabled connectors and the host firewall before exposing the service.
- **Models.** Chat, agents, research and workflows call models through the shared gateway. External providers are disabled unless the caller approves that boundary for the request.
- **Storage.** Data is kept in the configured data directory, with SQLite as the store of record.
- **Authentication.** Passwords are hashed with Argon2id. Bearer-token and scope checks apply to protected routes when authentication is enforced. The default rate limit is 360 general API requests per minute per client address (`openagent/domain/security/http_security.py`).
- **Secrets.** The secret vault and encrypted envelopes use authenticated encryption with integrity checks (`openagent/domain/security/crypto.py`). Deployments that need certified cryptographic modules or hardware-backed keys must supply and validate those separately.
- **Webhooks.** Delivery to HTTP and HTTPS targets is blocked unless the caller passes an approval flag.
- **Processes.** A shared process policy bounds selected local command paths. Not every older subprocess integration uses it yet. Operators remain responsible for reviewing enabled permissions and third-party packages.
- **Local records.** RBAC records, retention policies, sharing grants, egress approvals, audit-chain seals, API key hashes, plugin manifests, MCP configuration and webhook delivery logs are stored locally.

## Known gaps

- No external security review has been done.
- Multi-user deployment: shared database backend, tenant-isolation review and backup and restore drills are not complete.
- The egress and process policies do not yet cover every legacy integration.

## Reporting a vulnerability

Use a private GitHub security advisory on this repository, or contact the maintainer directly, before any public disclosure. Include the affected version or commit, reproduction steps, the impact, and a suggested fix if you have one.
