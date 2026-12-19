# Contributing to OpenAgent

OpenAgent is a local-first system. User data remains on the machine unless the user configures an external provider and approves a request. Contributions should preserve this boundary. This document records contribution requirements; file placement is described in [docs/contributing-structure.md](docs/contributing-structure.md).

## Development setup

Python 3.11 or newer and Node.js with npm are required.

```bash
pip install -e .
npm --prefix frontend ci
npm run build:web
python -m openagent --data-dir ./data --port 8765
```

For UI work, run `npm run dev` for Vite on `127.0.0.1:5180`, which proxies `/api` to the backend on port 8765. The frontend type check is `npm run check:web`. The Python, unit and end-to-end test suites are kept in the maintainers' working tree and are not part of the published repository; state in a pull request which checks you ran.

## Rules

- A feature is local-only unless the user has configured an external provider. Do not add telemetry, hosted callbacks or automatic cloud access.
- A change that crosses a trust boundary (network egress, file writes outside the project, process execution, credentials) needs an approval path and an audit record.
- Changes to storage, permissions, agents, connectors or user data need tests.
- Prefer small modules and open formats.
- Record new privacy or security assumptions in the relevant document under `docs/`.
- Reuse an existing helper before writing a new one; see "No repeated code" in [docs/contributing-structure.md](docs/contributing-structure.md).

## Where code belongs

New code fits one of the layers in [docs/architecture.md](docs/architecture.md): local core, context engine, agent runtime, tool and action layer, knowledge and retrieval, model gateway, connectors, or user interface.

## Reporting problems

Use the model-route issue template for a model, format or backend that fails; other bugs go in a plain issue. Report vulnerabilities as described in [SECURITY.md](SECURITY.md), not in a public issue.
