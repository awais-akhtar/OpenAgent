# Enterprise and Team Controls

This page describes the multi-user records, policy checks, audit export and backup routes under `/api/enterprise/`, and the Kubernetes manifests in `deploy/kubernetes`. Everything is stored in the local SQLite database. Multi-user operation is not a supported or load-tested configuration; see [production-readiness.md](production-readiness.md) for the verdict and [deployment.md](deployment.md) for the deployment profiles.

## What is implemented

- Users, roles, workspaces and workspace membership, with an access-check route.
- Organisation memory scoped to a workspace.
- Policy records and policy evaluation.
- SSO configuration records and validation of HS256 JWTs (signature, issuer, audience, `nbf`, `exp`). OIDC/JWKS validation (HS256 JWKS and RS256) is a separate route, `POST /api/production/oidc/validate`, described in [production-runtime.md](production-runtime.md).
- Audit export to JSONL, database backup manifests and disaster-recovery plan records. Exports and backups are written under the data directory.

Identity-provider claim mapping, federation rules and key rotation are not implemented; they are left to the deployment.

## Routes

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/enterprise/status` | Summary of enterprise records |
| GET, POST | `/api/enterprise/users` | List or create users |
| GET, POST | `/api/enterprise/roles` | List or create roles |
| GET, POST | `/api/enterprise/workspaces` | List or create workspaces |
| GET, POST | `/api/enterprise/workspace/members` | List or add workspace members |
| POST | `/api/enterprise/access/check` | Check whether a user may perform an action |
| GET, POST | `/api/enterprise/org-memory?workspace_id=...` | Read or write organisation memory |
| GET, POST | `/api/enterprise/policies` | List or create policies |
| POST | `/api/enterprise/policies/evaluate` | Evaluate a policy against a request |
| GET, POST | `/api/enterprise/sso` | List or save SSO configuration |
| POST | `/api/enterprise/sso/validate` | Validate an HS256 token against a configuration |
| POST | `/api/enterprise/audit/export` | Write audit events to JSONL |
| GET, POST | `/api/enterprise/backups` | List or create backup records |
| GET, POST | `/api/enterprise/disaster-recovery` | List or create recovery plans |

The routes are declared in `openagent/routes/enterprise_routes.py`. They require authentication to be enforced (`OPENAGENT_AUTH_ENFORCED=1`) and the scopes listed in `openagent/domain/security/auth.py`.

## Kubernetes manifests

```bash
kubectl apply -k deploy/kubernetes
```

The base deploys one replica with the `Recreate` strategy, a `ReadWriteOnce` persistent volume, health probes, resource limits, a network policy, a pod disruption budget and a backup CronJob. The CronJob is created suspended, because a backup destination and credential are deployment-specific. The manifests were never applied to a cluster or rendered with `kubectl` on the development machine ([production-readiness.md](production-readiness.md)). Add TLS ingress, secret management, off-node encrypted backup storage and retention yourself. The full description is in [deployment.md](deployment.md).
