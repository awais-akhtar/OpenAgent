# Frontend

The `frontend/` directory contains the OpenAgent user interface, implemented with React 19, TypeScript, and Vite. The Python core serves the built `dist/` directory, and the application calls the core API on the same origin. Workspace data is supplied by the backend. No fixture provider or offline demo mode is configured; if the backend is unreachable, screens present loading, empty, or connection-error states.

## Source layout

- `src/App.tsx`, `src/main.tsx`: application shell, routing, React entry point.
- `src/api/`: API client (bearer-token handling), response helpers, file utilities, query keys.
- `src/components/`: shared UI components and accessible primitives.
- `src/screens/home/`, `codeq/`, `workspaces/`, `operations/`: workspace screens.
- `src/screens/advanced/features/`: advanced workspace screens and shared UI.
- `src/screens/shared/`: helpers shared by regular screens.
- `src/styles/`: application styles.
- `scripts/safe-build.mjs`: build wrapper; refuses to write into a Python-served `web/` or `openagent/web/` directory.

## Run in development

```powershell
npm ci
npm run dev
```

Vite serves on `http://127.0.0.1:5180` and proxies `/api/*` to `http://127.0.0.1:8765`. Start the backend from the repository root with `python -m openagent --port 8765`. Set `OPENAGENT_API_TARGET` in a local `.env` file to proxy to a different backend.

For a separately hosted build, set `VITE_OPENAGENT_API_ORIGIN` to the backend origin and add that origin to the backend's trusted origins (`OPENAGENT_TRUSTED_ORIGINS`). If the backend enforces authentication, enter a bearer token under Settings, Advanced, "OpenAgent API". The token is kept in the tab's `sessionStorage` and is cleared when the tab closes.

## Build and check

```powershell
npm run check      # tsc -b
npm run build      # tsc -b, then a Vite build into frontend/dist/
```

`npm run build` writes only to `dist/`. The backend serves `frontend/dist` when run from a source checkout, and `installers/windows/install.ps1` builds and installs the same output under `%LOCALAPPDATA%\OpenAgent\ui`. The public frontend manifest exposes development, type-check and build commands. Its test sources and test commands are maintained outside the public checkout.
