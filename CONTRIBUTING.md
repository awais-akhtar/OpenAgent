# Contributing to OpenAgent

OpenAgent is local-first. User data stays on the machine unless the user configures an external provider and approves a request to it, and contributions need to keep that boundary intact. This page lists what we ask of contributors. For where files go, see [docs/CONTRIBUTING-STRUCTURE.md](docs/CONTRIBUTING-STRUCTURE.md).

## Development setup

You need Python 3.11 or newer, and Node.js with npm.

```bash
pip install -e .
npm --prefix frontend ci
npm run build:web
python -m openagent --data-dir ./data --port 8765
```

For UI work, run `npm run dev`. That starts Vite on `127.0.0.1:5180` and proxies `/api` to the backend on port 8765. The frontend type check is `npm run check:web`. The Python, unit and end-to-end test suites are not in this repository (the maintainers keep them separately), so say in your pull request which checks you ran.

## Rules

- A feature is local-only unless the user has set up an external provider. Do not add telemetry, hosted callbacks or automatic cloud access.
- If a change crosses a trust boundary (network egress, file writes outside the project, process execution, credentials), it needs an approval path and an audit record.
- Changes to storage, permissions, agents, connectors or user data need tests.
- Prefer small modules and open formats.
- Write new privacy or security assumptions down in the relevant document under `docs/`.
- Look for an existing helper before writing a new one. See "No repeated code" in [docs/CONTRIBUTING-STRUCTURE.md](docs/CONTRIBUTING-STRUCTURE.md).

## Where code belongs

New code should fit one of the layers in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): local core, context engine, agent runtime, tool and action layer, knowledge and retrieval, model gateway, connectors, or user interface.

## Reporting problems

If a model, format or backend fails, use the model-route issue template. Other bugs can go in a plain issue. Do not report vulnerabilities in a public issue; follow [SECURITY.md](SECURITY.md).
