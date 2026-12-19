# Decision 0001: local-first standard-library core

## Status

Accepted as the initial design. The current setup procedure is in the root [README](../../README.md); the core no longer depends only on the standard library (see `pyproject.toml`).

## Context

The system covers agents, memory, knowledge, automation, communication and local models. The first version had to run without cloud services or infrastructure, so that the trust boundary was small enough to inspect.

## Decision

Build the core on the Python standard library:

- `http.server` for the local API.
- SQLite for durable storage.
- Static HTML, CSS and JavaScript for the first workspace.
- Deterministic starter agents.
- `unittest` for regression tests.

## Consequences

The first version ran on Python 3.11 or newer with no installed dependencies. Later work added dependencies behind optional extras (vector stores, media and voice runtimes, model runtimes), a React front end, and required packages for password hashing (`argon2-cffi`) and encryption (`cryptography`). The decisions that remain in force are local storage in SQLite, loopback binding by default, and no external call without approval.
