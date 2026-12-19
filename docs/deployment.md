# Deployment

OpenAgent is built to run on one user's computer: as the Windows desktop application or from a source checkout, with the server on loopback and no sign-in (`single_user` mode). Nothing on this page makes it suitable for the public Internet; the measured verdict is in [production-readiness.md](production-readiness.md). The sections below describe the other deployment profiles that exist in the code (`personal_remote`, `team`, container, Kubernetes) so their behaviour is on record. They are not supported product workflows, and none was run on the development machine except where stated there.

The server speaks plain HTTP only and handles at most 128 connections at once, event streams included (`OPENAGENT_MAX_CONNECTIONS`). Above that it answers 503.

## Desktop and source checkout

Run the application on the local machine and keep the service on loopback (`127.0.0.1:8765`). Do not forward the port from a router, firewall or tunnel. See [windows-desktop.md](windows-desktop.md).

## Deployment modes

| `OPENAGENT_DEPLOYMENT_MODE` | Behaviour |
| --- | --- |
| `single_user` (default) | No sign-in. Loopback only. |
| `personal_remote` | One owner account, sign-in required, HTTPS must be terminated by a proxy in front, server still binds loopback only. |
| `team`, `enterprise` | Sign-in required (`OPENAGENT_AUTH_ENFORCED=1`). Permit a non-loopback bind. Per-object data isolation is incomplete; see [production-readiness.md](production-readiness.md). |

`openagent/config.py` refuses to start in `personal_remote` when authentication is disabled, when `OPENAGENT_PERSONAL_REMOTE_HTTPS_TERMINATED` is not `1`, when no hosts are listed, or when asked to bind to a non-loopback address. It also refuses a non-loopback bind in any mode other than `team` or `enterprise` with authentication enforced.

### personal_remote

```powershell
$env:OPENAGENT_DEPLOYMENT_MODE = "personal_remote"
$env:OPENAGENT_AUTH_ENFORCED = "1"
$env:OPENAGENT_PERSONAL_REMOTE_HTTPS_TERMINATED = "1"
$env:OPENAGENT_PERSONAL_REMOTE_HOSTS = "agent.example.private"
$env:OPENAGENT_TRUSTED_ORIGINS = "https://agent.example.private"
$env:OPENAGENT_BOOTSTRAP_TOKEN = "<at least 32 random characters>"
```

The proxy must terminate HTTPS, forward the configured `Host`, overwrite `X-Forwarded-Proto: https` rather than trusting the caller, and be reachable only over a private network or VPN. On first start the server refuses to create an owner unless the one-time bootstrap secret is set. Create the owner from the local machine with the bootstrap header (`X-OpenAgent-Bootstrap-Token`); do not put the secret in a URL or a browser page. Afterwards remove it from the environment. The browser signs in under Settings, Advanced. Sessions are tab-scoped. No second account can be registered in this profile, and the server refuses to start if the database already holds several accounts or an ambiguous owner. It never merges, deletes or picks an account.

The `personal_remote` profile and the browser sign-in were not exercised in the 15 December measurement run.

## TLS reverse proxy

[`deploy/reverse-proxy/Caddyfile`](../deploy/reverse-proxy/Caddyfile) is the supplied configuration. It uses a certificate from Caddy's own authority, so each client device must trust the Caddy root certificate. It has not been run against a Caddy binary.

```powershell
$env:OPENAGENT_DEPLOYMENT_MODE = "personal_remote"
$env:OPENAGENT_PERSONAL_REMOTE_HTTPS_TERMINATED = "1"
$env:OPENAGENT_PERSONAL_REMOTE_HOSTS = "agent.example.private"
$env:OPENAGENT_TRUSTED_PROXIES = "127.0.0.1"
$env:OPENAGENT_PUBLIC_HOST = "agent.example.private"   # read by the Caddyfile
caddy run --config deploy/reverse-proxy/Caddyfile
```

- `OPENAGENT_TRUSTED_PROXIES` is a comma-separated list of proxy addresses or CIDR networks (default none). Only requests arriving from a listed address have `X-Forwarded-For` or `Forwarded` honoured, taking the right-most address that is not itself a listed proxy. Without it every user behind the proxy shares one rate limit and looks like a local caller. List only the proxy: any program at a listed address can claim any client address.
- A proxy of your own must pass `Host` unchanged, overwrite `X-Forwarded-Proto`, set `X-Forwarded-For`, drop `Forwarded`, allow bodies up to `OPENAGENT_UPLOAD_LIMIT_BYTES`, not buffer responses, and wait long enough for model generation.
- Sign-in uses bearer tokens held by the browser tab. The server sets no cookies.
- Outside `personal_remote`, list the public name in `OPENAGENT_TRUSTED_HOSTS` and set `OPENAGENT_AUTH_ENFORCED=1`. A `single_user` server behind a proxy would otherwise serve everyone who can reach the proxy, without sign-in.

## Host and origin checks

By default the server answers only requests whose `Host` names the local machine (`localhost`, a `127.x.x.x` address or `::1`), which stops a web page reaching it through a rebound DNS name. To let a trusted proxy or name through:

```powershell
$env:OPENAGENT_TRUSTED_HOSTS = "agent.example.private,other.example.private"
```

Write requests carrying an `Origin` header must match `Host` or be listed in `OPENAGENT_TRUSTED_ORIGINS`. Requests without `Origin` (command-line tools, SDKs, the desktop launcher) are unaffected. The Host check is skipped when the server is deliberately bound to a non-loopback address, and in `personal_remote`, which has a stricter transport check of its own.

## Container

The `Dockerfile` has three stages: a Node stage that builds `frontend`, a stage that builds the Python wheel, and a runtime stage on `python:3.12.11-slim-bookworm`. The runtime image installs the wheel with the `media` and `security` extras, does not copy the source tree, runs as UID/GID 10001, keeps data under `/data`, and has an HTTP health check on `/api/health`. It starts in `team` mode with authentication enforced and listens on `0.0.0.0:8765` inside the container. `.dockerignore` keeps local data, credentials, test output and Git history out of the build context.

`docker-compose.yml` publishes only `127.0.0.1:8765`, requires `OPENAGENT_BOOTSTRAP_TOKEN`, mounts a named volume at `/data`, uses a read-only root filesystem with a 256 MB `/tmp`, drops all capabilities, sets `no-new-privileges`, and limits the service to 2 CPUs, 4 GB and 512 processes. It does not restart after a reboot.

```powershell
$env:OPENAGENT_BOOTSTRAP_TOKEN = "<long random value>"
docker compose up --build
```

The image build and run were not tested on the development machine (no Docker installed).

## Kubernetes

`deploy/kubernetes` is a Kustomize base; `overlays/development` uses a locally built `openagent:development` image and `overlays/production` selects the `0.13.0` tag of `ghcr.io/awais-akhtar/openagent`. Replace the tag with a registry digest before applying, or enforce tag immutability in the registry. Render before applying:

```bash
kubectl kustomize deploy/kubernetes/overlays/production > openagent.yaml
kubeconform -strict -summary openagent.yaml
```

- The network policy denies ingress and egress by default and permits DNS. The backup job may reach the OpenAgent service. External model, mail, calendar, research and webhook traffic stays blocked until an operator adds destination-specific egress rules.
- The backup CronJob is created with `suspend: true`. Its secret entry is a full HTTP authorization header mounted as a file, not placed in process arguments. Enable it only once a scoped credential, durable backup storage and a tested restore exist.
- One replica, `Recreate` strategy, `ReadWriteOnce` volume. This matches the single-writer SQLite store. Several replicas or a horizontal autoscaler are not safe with this store; no shared-state backend is implemented.

The manifests were not rendered or applied on the development machine (no `kubectl`).

## Checks that need no container tooling

```powershell
.\.venv\Scripts\python.exe -m unittest tests.product.test_deployment_config -v
.\.venv\Scripts\python.exe -m unittest tests.security.test_commercial_security tests.product.test_migrations -v
```

`tests/product/test_deployment_config.py` reads the Dockerfile and the Kubernetes files and checks properties such as the non-root user and the default-deny network policy.
