# Production readiness

Measurements taken on 14 and 15 December 2026 on one machine: Windows 11,
16 logical CPUs, 32 GB RAM, Python 3.14, the working tree installed the same day.
Each run used temporary data folders, random ports and no external network;
Ollama pointed at a closed port except in the chat runs.

## Verdict

| Use | Verdict |
| --- | --- |
| One person, desktop or source checkout, loopback | Suitable for daily use on the tested machine (15 December): the full Python suite (4,624 tests) passed, the installed copy was verified, backup and restore were run on a copy of real data, and a real local model was load tested. A fresh install into an empty folder took under 5 minutes and served requests. |
| A few trusted people on one private instance | Not proven. One internal review was done and no external review. Authenticated multi-user load was not tested. |
| Internet-facing or many concurrent users | No. |

The supported scope is desktop and local use. The container and Kubernetes files
are described in [deployment.md](deployment.md) and were not run here.

## Measured capacity

Mixed load: health, conversation list, event search and event write in equal
parts, 5,000 seeded events and 200 conversations. The load generator ran on the
same machine. This table has no model inference; chat is measured below. Uploads and media were
not load tested.

With the **default rate limit**, one client IP gets 360 general API requests per
minute (6 per second). Anything above that is answered 429. This is the real
ceiling of an unmodified install. Behind a reverse proxy every user shares it
unless `OPENAGENT_TRUSTED_PROXIES` names the proxy.

With the rate limit disabled in the test harness only, to find server capacity:

| Concurrent clients | OK requests/s | p95 health / list / write | p95 search |
| --- | --- | --- | --- |
| 1 | 303 to 490 | 3 ms or less | 11 ms or less |
| 10 | 301 to 327 | 5 to 24 ms | 0.15 s |
| 50 | 167 to 188 | 0.3 s | 1.2 to 1.5 s |
| 200 | 155 to 172 | 2.3 to 2.6 s | 3.0 s |

Measured with the maintainers' private load-drill script (`load` mode, rate limit disabled, 1, 10, 50 and 200 clients, 10 s per step);
ranges are two runs. No HTTP errors up to 50 clients. At 200 clients with a
listen backlog of 128, 35 to 44 of about 2,200 connections were refused. The
backlog is now 512 (`SERVER_LISTEN_BACKLOG`); one rerun at 200 clients answered
4,334 of 4,334 requests (346/s), none refused.

The knowledge graph's 20,000-node and 100,000-edge limits per project bound only
memory. Its database tables are not capped: nothing stored is deleted or refused,
so they grow with use.

Two-minute soak, 20 concurrent: 22,942 requests, 188/s, no errors, p95 27 ms
(write 45 ms, search 1.0 s), every acknowledged write present, `integrity_check`
ok, write-ahead log 57 MB at the end. The earlier five-minute soak (51/s) was
not repeated.

**What limits throughput.** The first statement on a new SQLite connection
reads the whole schema (281 tables, 467 indexes): about 1 ms alone, about 32 ms
each with 10 threads, against 3 ms with a one-table database. For that reason
the server keeps up to 32 idle connections and reuses them. A returned connection is committed, its
cursors are closed, and one whose session failed is closed instead.
`server_close` and restore close them. Command-line tools and the worker open
one per operation. Because connections stay open, the server truncates the
write-ahead log when it passes 64 MiB; without that it grew to 111 MB in two
minutes.

The server serves at most 128 connections at once (`OPENAGENT_MAX_CONNECTIONS`,
open event streams included) and answers 503 above that, health checks too.

Search scans events and is the slowest route. Practical scale on this machine:
a few users, or about 50 requests in flight. Not measured: databases larger
than a few thousand rows before the run, mixed-load soaks longer than five
minutes, memory and thread counts under the mixed load (`psutil` is not installed
in `.venv`).

## Chat with a real local model (2026-12-15)

Ollama on this machine (Intel Core Ultra 7 255H, 16 threads, 32 GB, CPU only,
one generation at a time), 512-token context, about 128 output tokens, the
default 35 s model timeout, a distinct prompt per request. Run with the maintainers'
private load-drill script in its `chat` mode (`load`, `abort` and `soak` sub-modes).
"Fallback" means HTTP 201 or a finished stream carrying the offline message
because the model did not answer in time.

| Model, concurrency | p50 send / stream | p50 first token | Fallbacks send / stream |
| --- | --- | --- | --- |
| qwen3:0.6b, 1 | 2.7 / 2.8 s | 2.6 s | 0 of 14 / 0 of 15 |
| qwen3:0.6b, 4 | 8.1 / 7.4 s | 7.3 s | 1 of 19 / 3 of 18 |
| qwen3:0.6b, 8 | 22.7 / 21.9 s | 21.7 s | 0 of 19 / 0 of 16 |
| qwen3:0.6b, 16 | 38.7 / 37.2 s | 37 s | 3 of 32 / 0 of 28 |
| qwen2.5-coder:3b, 1 | 4.8 / 5.3 s | 4.3 s | 0 of 13 / 0 of 12 |
| qwen2.5-coder:3b, 4 | 18.7 / 18.9 s | 17.9 s | 0 of 16 / 0 of 16 |
| qwen2.5-coder:3b, 8 | 26.9 / 20.3 s | 19.5 s | 9 of 23 / 5 of 26 |
| phi4-mini, 1 | 5.6 / 6.4 s | 5.9 s | 0 of 6 / 0 of 6 |
| phi4-mini, 2 | 17.7 / 11.3 s | 10.9 s | 0 of 6 / 0 of 8 |
| phi4-mini, 4 | 24.0 / 28.2 s | 27.9 s | 2 of 9 / 3 of 8 |

Throughput is flat at about 0.37 (0.6b) and 0.2 (3b) answers per second: more
users only wait longer. Practical limit for the 3b model: about 4 in flight.
Raise `OPENAGENT_MODEL_TIMEOUT_SECONDS` if callers should wait instead. Latency
percentiles count answered requests only. Phi4-mini (2.5 GB, 40 s per level, 6 to 9 requests per row, so the percentiles are coarse) answers about 0.1 to 0.18 requests per second and is already past its limit at 4 in flight (5 of 17 fell back); it was not run at 8. After 4 abandoned streams and 4 abandoned sends, alone and all at once, the next request answered normally (4 to 9 s), the server stayed at 143 to 146 MB with threads and handles back to the starting level, and no database lock, unhandled error or traceback appeared.

Ten-minute soak, qwen3:0.6b, 4 concurrent, send and stream mixed, one in ten
streams cancelled mid-answer: 186 requests, 165 answered, 17 cancelled, 4
fallbacks (timeouts), p50 12.7 s. Server memory 140 to 151 MB, threads and
handles back to the starting level, no unhandled errors, no database lock
errors, `integrity_check` ok.

Behaviour observed in these runs:

- A thinking model (qwen3) can spend the whole output budget on hidden
  reasoning. The gateway then asks once more with thinking off.
- A client that leaves a non-streaming `/api/chat` turn does not stop the model.
  With 6 abandoned 3b requests queued, the next request waited 6 to 8 s (29 to
  34 s before the gateway was changed to drop abandoned requests).

`/v1/chat/completions` serves only the native engine, which was not loaded, so
it was not load tested.

## Hardware and engine checks (2026-12-15)

| Check | Result |
| --- | --- |
| `openagent-hard-check` | 18 of 18 |
| `openagent-production-proof` | 10 of 10 |
| CPU budget check (private script; OpenVINO CPU, qwen2.5-1.5b int4, 8 GiB job) | passed, peak commit 2.33 GiB, 7 callers, reload after cancel |
| Hardware smoke script (loads one local OpenVINO model on each device) | CPU generated 24 tokens (load 2.7 s, 1.9 s); GPU and NPU refused: direct models are CPU only |
| OLMoE q8_0 capture, CPU against the NumPy reference | 2 tokens, max logit error 1.4e-05, within 0.001, 117 s |

The Arc 140T GPU and AI Boost NPU are visible to OpenVINO 2026.2 but no product
route runs on them. `platform_certification` covers Linux, CUDA, HIP and Metal
only, none present. Family captures other than OLMoE were not run: no checkpoint
for them was tried. The receipts from this run are not in the repository.

## Failure drills

| Drill | Result |
| --- | --- |
| Force-kill during 8 parallel writers, 5 rounds | 13,624 acknowledged writes, 0 lost, integrity ok, restart about 3 s |
| Backup, change data, restore | Database and media returned to the backup; a safety copy was written |
| Restore into an empty data folder | Worked |
| Restore while writers run | Server stayed up. Writes made after the backup are discarded even though they were answered 201. Stop writers first. |
| Damaged archive | 400 (answered 500 earlier in the measurement run) |
| Data folder is a file, on a missing drive, corrupt database, read-only database | Server refuses to start, exit 1, with a raw Python traceback |
| Database locked by another process | Write fails with a generic 500 after about 5.6 s; reads continue; writes resume on release |
| 600 connections that send nothing | Closed after 30 s; no more than 128 are served at once, others get 503 (earlier: 600 threads held indefinitely) |

Power loss was not simulated. `synchronous = NORMAL` can lose the most recent
commits on power loss, which a process kill does not show. The setting is
unchanged, but a busy or idle server now checkpoints (and syncs) less often than
when every operation closed its connection, so more recent commits are exposed.
A full disk was not simulated.

Restore accepts any readable `.zip` path on the server, including one outside
the data folder. It needs `backup:admin`; grant that scope accordingly. Backups
are not encrypted and not scheduled.

From a shell, without a running server:

```powershell
openagent-backup --data-dir <folder> create            # --no-media to leave media out
openagent-backup --data-dir <folder> list
openagent-backup --data-dir <folder> restore <name>    # dry run, changes nothing
openagent-backup --data-dir <folder> restore <name> --confirm
```

Stop the server and worker before a confirmed restore. A damaged current
database is kept byte for byte beside the backups as the safety copy.

## Authentication

Enable with:

```powershell
$env:OPENAGENT_DEPLOYMENT_MODE = "team"          # or personal_remote, see deployment.md
$env:OPENAGENT_AUTH_ENFORCED = "1"
$env:OPENAGENT_BOOTSTRAP_TOKEN = "<long random secret>"
```

Register the owner with `POST /api/auth/register` and the header
`X-OpenAgent-Bootstrap-Token`, then `POST /api/auth/login` and send
`Authorization: Bearer <access_token>`. The web UI has a sign-in form that keeps
the token in the browser tab.

Verified over HTTP in `team` mode: anonymous API calls get 401 (except
`/api/health` and static files), registration without the token is refused,
owner read and write work, logout revokes, repeated bad passwords get 429, a
scoped API token can trigger a backup with an empty POST, and a non-loopback
bind without team mode is refused at startup. A second account is refused backup
routes. In this run it could also read the owner's events; that cross-account
leak has since been fixed (a team member now sees only events that name their
account and their workspaces' organization memory). `personal_remote` and the browser
sign-in were not exercised in this run.

## Required configuration for anything beyond the desktop

- TLS: the server has none; run it on loopback behind
  `deploy/reverse-proxy/Caddyfile` (docs/deployment.md). Set
  `OPENAGENT_TRUSTED_PROXIES` to the proxy address so rate limits, login
  throttling and local-only checks use the real client. The proxy configuration
  has not yet been run against a Caddy binary.
- Auth enforced, as above. Remove the bootstrap token after setup.
- One process, one data folder on a local disk. No replicas, no network share.
- External process supervision: nothing restarts a crashed server.
- Scheduled `POST /api/backups/create`, copies kept off the machine, and
  rehearsed restores. Old backups are not pruned.

## Blockers for multi-user or internet-facing use

1. Python's standard-library threading HTTP server: a thread per connection
   (capped at 128), no TLS, no keep-alive.
2. Single SQLite file, one writer at a time, one process; see capacity above.
3. Data is not isolated per account outside the routes that filter by owner.
4. The rate limit is in memory, per client address, and not configurable.
5. No horizontal scaling and no failover.
6. No independent security review.

## Release gates run

The gate scripts are run from the maintainers' private `scripts/` tree, which is not published.

| Gate | Result |
| --- | --- |
| Product release gate (private script) | Pass (package integrity only) |
| Live route probe (private script) | 336 GET routes, no outright failures; 500 mutating routes not probed |
| CPU budget check (private script) | Passes: 7 callers, 2.3 GB peak under an 8 GB job limit. Needs `.accelerator-venv`; `.venv` lacks `psutil`. |
| Deployment, commercial security and migration tests | 62 pass |

## Not verifiable on this machine

Docker image build and run, Kubernetes manifests (no `docker` or `kubectl`),
Linux behaviour, a real TLS proxy or VPN, real network latency and hostile
clients, power loss, multi-day stability, model quality or inference throughput
under concurrency, and the installed desktop app (deliberately not touched).

## Historical source checkout gates on 2026-12-15

These results record an earlier private verification checkout. The test commands and test sources are not included in the current public source tree and cannot be reproduced from this checkout alone.

Python tests are collected from `tests/` only (`testpaths` in `pyproject.toml`).

| Gate | Result |
| --- | --- |
| `npm run check:web` | Pass |
| `npm run build:web` | Pass; Vite reported large output chunks |
| `npm run test:web` | 364 passed |
| `npm run test:e2e` | 173 passed, 16 skipped; an earlier run failed one Notes CRUD case during concurrent pytest, which passed alone and in the complete rerun |
| `python -m pytest -q tests/engine -x` | 1,737 passed, 200 skipped, 3,745 subtests passed; NumPy and cache warnings remain |
| Product release gate (private script) | Pass; package/source integrity scope only |
| `npm --prefix frontend run verify:production-live` | Pass |

The full Python run on 15 December (4,624 tests, 104 skipped for missing hardware or packages) passed. A speech-synthesis feature check depends on an installed Windows voice (`System.Speech`); on a host with no usable voice it reports local TTS as unavailable and does not substitute audio, and the two tests that need a real voice skip.

## Verification refresh — 2026-12-19

This refresh covers the supported single-user desktop/source-checkout path on
the available Windows host. It is not a certification for internet-facing,
multi-user, mobile, Linux, GPU, or NPU deployments.

| Gate | Result |
| --- | --- |
| Full Python suite before final dependency/installer edits | 4,795 passed, 197 skipped, 0 failed; 4,668 subtests passed |
| Full Python suite after security package floors | 4,769 passed, 210 skipped; 13 `tmp_path` fixture setups failed because shared Windows `%TEMP%\pytest-of-awais` returned access denied. All 13 exact cases passed when rerun with an isolated workspace temp directory |
| Focused backend suites (product, security, infrastructure, routes) | 854 passed, 4 skipped; 518 subtests passed |
| Windows desktop regression (`tests/product/test_desktop.py`) | 35 passed; 11 subtests passed |
| CI workflow contract tests | 3 passed; 3 subtests passed |
| Python source Ruff gate | Passed (`E9,F63,F7,F82`) |
| Python source compilation | Passed (`compileall -q openagent`) |
| Frontend type check | Passed |
| Frontend unit tests | 415 passed across 73 files |
| Frontend browser E2E | 173 passed, 16 skipped, 0 failed (189 total) |
| Frontend production build | Passed; oversized Monaco and language-worker chunks load with the lazy CodeQ editor, while initial-route chunks remain below 500 kB |
| Python wheel and source archive build | Passed; the source archive omits frontend source and is not a desktop release artifact |
| CI and security workflow YAML | Parsed successfully; CI checks source/build gates, and security scanning is a separate workflow |
| Root and frontend npm live audit | 0 findings after compatible lockfile updates and a DOMPurify override |
| Fresh Windows installer, default `[full]` extras | Passed in isolated staging after final pip/Chroma changes; installer completed and desktop status reported `ready`, health `ok`, and UI `ready` |
| Fresh `[full]` dependency environment audit | Passed: pip 26.3.1; no known advisories in the installed dependency set. ChromaDB and orjson are absent |
| Installer pip floor and vector-extra contract tests | 2 passed |
| Vector acceleration fallback tests | 5 passed |

The 4,795-test full-suite result predates the final dependency/installer edits.
The updated-dependency full run completed with 13 fixture setup errors caused
by access to the shared Windows temp folder; rerunning those exact cases with
an isolated workspace temp directory passed all 13. A subsequent full rerun
was stopped at 9% and is not counted. The Python suite skips tests requiring
unavailable optional packages, models, or hardware. E2E used desktop Chromium
viewports; physical-device and cross-browser coverage were not run. The final
installer smoke used a temporary install directory under `.tmp`; the existing
per-user runtime timestamp was unchanged. The startup report still marks
capability coverage partial (36 implemented, 17 partial). The clean
dependency audit covers the resolved `[full]` environment; the configured
index could not resolve the project's pinned CPU Torch build, so that stack is
not covered. ChromaDB is isolated behind the explicit `rag-chroma` extra due
four unresolved upstream advisories (two critical, two high; CVE-2026-45829,
CVE-2026-45833, CVE-2026-45831 and CVE-2026-45830). Standard `rag`, `full`,
and Windows `-SkipVoiceExtras` installs exclude ChromaDB and its orjson
dependency; SQLite remains authoritative and FAISS remains the optional local
accelerator. A focused read-only review found no
confirmed high or critical issue in the supported local desktop path, which
assumes a trusted local OS user because loopback API access is unauthenticated
by default. Non-loopback binds require team/enterprise mode with authentication.
The security workflow audits the default `[full]` Python extra and the
`frontend/package-lock.json` npm dependency tree, in addition to secret,
dependency-review and CodeQL checks when run in CI. The optional `rag-chroma`
extra is deliberately outside the production default audit/install path.

The release candidate remains scoped to one user on a local Windows desktop or
source checkout, with the service bound to loopback. The private test suite is
kept out of the tracked release tree by project policy; the public CI workflow
therefore runs source and build gates rather than those private tests. The
hardware-specific engine workflow and PyPI publishing workflow remain outside
the supported release path. The Git index was not normalized during this pass:
it contains 2,504 staged deletions and the worktree has 295 untracked entries.
Review those existing tree changes before making a release commit; the tested
workspace state is not itself a clean release snapshot.
