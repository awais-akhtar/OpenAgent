# Release Policy

A release is a tag on a reviewed snapshot of the repository, used either as the Windows desktop application (installed by `installers/windows/install.ps1`) or as a source checkout. `pyproject.toml` holds the version (currently 0.13.0), and versions follow semantic versioning. The Python package metadata, the Dockerfile and the Kubernetes manifests still in the tree are not release targets; no wheel, container image or PyPI package is published from this repository.

## Checks before tagging

1. Run the Python test suite.
2. Compile the package and build the web frontend (`frontend`) from its lockfile.
3. Run the browser tests.
4. Run the executable hard audit.
5. Check that the data directory, model weights, credentials and runtime files are not in the tree.
6. Check that [feature-status.md](feature-status.md) and the privacy documentation match the code.

Release notes should list behaviour changes, migration steps, known limits and security-relevant changes. Credentials come from the local environment and are never stored in the repository.

## Commands

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
.\.venv\Scripts\python.exe -m compileall -q openagent
npm ci --prefix frontend
npm run build --prefix frontend
.\.venv\Scripts\python.exe -m openagent.application.hard_audit
```

[production-readiness.md](production-readiness.md) records what these gates returned on the last full run, and which gates are narrower than their name suggests (the product release gate checks package and source integrity only).
