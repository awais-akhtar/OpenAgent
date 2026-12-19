# Browser Automation

Two separate features exist. One edits HTML text in memory; the other drives a real Chromium through Playwright.

## HTML form simulation

`POST /api/production/automation/browser` takes `html` and a list of `actions` and applies them to a parsed copy of that markup. Recognised actions are `open` (records the URL string only), `fill`, `click` (records the selector), `extract_title` and `inspect`. It starts no browser and makes no network request; `open` does not fetch anything. The result reports the resulting field values, forms, links and text. The workbench labels this action **HTML Form Simulation**.

## Playwright runtime

`BrowserRuntime` in `openagent/tools/browser.py` launches headless Chromium with Python Playwright, which is an optional dependency. Without it the call fails with an error that points to the installer. Install the browser in the application environment:

```powershell
.\installers\windows\install.ps1
& "$env:LOCALAPPDATA\OpenAgent\.venv\Scripts\playwright.exe" install chromium
```

A run opens a URL (waiting for `domcontentloaded`, timeout 120 s by default), applies up to 30 actions, takes a full-page screenshot and returns the final URL, title, console and page errors, and an evidence list. Actions are `click`, `fill` (`value`), `press` (`key`, default Enter) and `wait` (`ms`, capped at 10 000). Each non-wait action locates its element by `test_id`, `role` (with optional `name`) or `selector`. Screenshots are written to `browser-artifacts/` in the data directory; at most 200 files and 500 MiB are kept.

### Network boundary

- A loopback URL is allowed without approval. The browser may reach only the loopback port it was opened on, so a page cannot reach another local service, and OpenAgent's own server ports are always refused.
- Any other URL requires approval (`approved_external` in the request, the **Approve external URL** checkbox in the desktop app). The workbench test route writes a `runtime_tools.browser_test` audit event.
- The coding agent exposes the runtime as the `browser_automate` tool with the same policy. For a project, that policy additionally allows the ports of processes the project's workspace is running, so a page can call that project's own API server. A port that a process only prints is not included. Its artifacts go under the project's `.openagent` directory.

The workbench and desktop test is `POST /api/runtime-tools/browser-test` with a `url`; it passes no actions, so it loads the page and captures the screenshot and errors.

## Limits

No tunnels, cookies import, file downloads or multi-tab control are implemented. Chromium is the only browser.
