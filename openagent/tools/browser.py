"""Local browser automation with explicit network boundaries.

The runtime imports Python Playwright only when browser automation is used.
This keeps the base local-first install dependency-free while making browser
automation an opt-in capability.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import select
import socket
import socketserver
import threading
from typing import Any, Iterator
from urllib.parse import urlparse, urlsplit
from uuid import uuid4

from ..domain.security.egress import EgressDecision, EgressError, EgressPolicy
from ..infrastructure.util.files import prune_files
from ..infrastructure.util.limits import (
    BROWSER_ARTIFACTS_KEEP,
    BROWSER_ARTIFACTS_MAX_BYTES,
    BROWSER_CONSOLE_ERRORS_MAX,
)


MAX_WAIT_MS = 10_000
MAX_REQUEST_HEAD_BYTES = 64 * 1024


class BrowserRuntimeError(RuntimeError):
    """Raised when browser automation cannot run safely or locally."""


# Ports this process serves OpenAgent on: no browser it drives may reach them.
_OWN_PORTS: list[int] = []


def register_own_port(port: int) -> None:
    _OWN_PORTS.append(port)


def release_own_port(port: int) -> None:
    if port in _OWN_PORTS:
        _OWN_PORTS.remove(port)


@contextmanager
def own_server_port(port: int) -> Iterator[None]:
    register_own_port(port)
    try:
        yield
    finally:
        release_own_port(port)


class BrowserPolicy:
    """Validate browser destinations before a browser process is started."""

    def __init__(
        self,
        allowed_domains: set[str] | None = None,
        *,
        preview_origins: set[str] | None = None,
    ) -> None:
        self.allowed_domains = {
            domain.lower().strip()
            for domain in (allowed_domains or set())
            if domain.strip()
        }
        self.egress = EgressPolicy()
        # Local previews a page may reach besides the one it was opened on.
        self.preview_origins = set(preview_origins or ())

    def loopback_ports(self, start_url: str, *, approved: bool) -> set[int]:
        """The local ports a browser opened on *start_url* may connect to."""
        previews = [
            origin
            for origin in self.preview_origins
            if urlparse(origin).port not in _OWN_PORTS
        ]
        decisions = [
            self.decide(url, approved=approved) for url in (start_url, *previews) if url
        ]
        return {decision.port for decision in decisions if decision.local}

    def authorize(self, url: str, *, approved: bool = False) -> str:
        return self.decide(url, approved=approved).hostname

    def decide(self, url: str, *, approved: bool = False) -> EgressDecision:
        """The permitted destination of *url*, with the addresses it may be reached on."""
        try:
            host = urlparse(url).hostname or ""
            domain_approved = host.casefold() in self.allowed_domains
            decision = self.egress.authorize(
                url, approved=approved or domain_approved, allow_loopback=True
            )
        except EgressError as exc:
            raise BrowserRuntimeError(str(exc)) from exc
        if decision.local and decision.port in _OWN_PORTS:
            raise BrowserRuntimeError(
                "The browser may not open OpenAgent's own server."
            )
        if (
            self.allowed_domains
            and not decision.local
            and decision.hostname not in self.allowed_domains
            and not approved
        ):
            raise PermissionError(
                f"Browser navigation to '{decision.hostname}' is outside the configured allowlist."
            )
        return decision


def _relay(client: socket.socket, upstream: socket.socket) -> None:
    peers = {client: upstream, upstream: client}
    while True:
        for source in select.select(list(peers), [], [])[0]:
            data = source.recv(65536)
            if not data:
                return
            peers[source].sendall(data)


@contextmanager
def guarded_launch(
    policy: BrowserPolicy, *, approved: bool, url: str = ""
) -> Iterator[dict[str, Any]]:
    """Chromium launch options that put every connection of the browser through *policy*.

    They name a loopback proxy that lives as long as this context.

    Playwright's request routing does not see redirect hops, so the check is made
    where the connection is opened, and the address checked is the one used.
    A refused request is closed without an answer.

    Loopback is reachable only on the port of *url*, the page being opened, when
    that is itself local, and on the policy's preview origins: a public page can
    not redirect, frame or fetch its way into this computer.
    """
    local_ports = policy.loopback_ports(url, approved=approved)

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            try:
                self._forward()
            except (OSError, ValueError, PermissionError, BrowserRuntimeError):
                return

        def _forward(self) -> None:
            data = b""
            delimiter = b"\r\n\r\n"
            while True:
                chunk = self.request.recv(65536)
                if not chunk:
                    return
                data += chunk
                head_end = data.find(delimiter)
                if head_end >= 0:
                    if head_end > MAX_REQUEST_HEAD_BYTES:
                        return
                    break
                if len(data) > MAX_REQUEST_HEAD_BYTES:
                    return
            head, _, rest = data.partition(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            method, target, version = lines[0].split(" ")
            tunnel = method == "CONNECT"
            decision = policy.decide(
                f"https://{target}/" if tunnel else target, approved=approved
            )
            if decision.local and decision.port not in local_ports:
                return
            upstream = None
            for address in decision.addresses:
                try:
                    upstream = socket.create_connection(
                        (address, decision.port), timeout=30
                    )
                    break
                except OSError:
                    continue
            if upstream is None:
                return
            with upstream:
                upstream.settimeout(None)
                if tunnel:
                    self.request.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
                else:
                    # One request per connection, so the next one is checked again.
                    parts = urlsplit(target)
                    path = (parts.path or "/") + (
                        f"?{parts.query}" if parts.query else ""
                    )
                    kept = [
                        line
                        for line in lines[1:]
                        if line.split(":", 1)[0].lower()
                        not in {"connection", "proxy-connection"}
                    ]
                    request = "\r\n".join(
                        [f"{method} {path} {version}", *kept, "Connection: close"]
                    )
                    rest = request.encode("latin-1") + b"\r\n\r\n" + rest
                upstream.sendall(rest)
                _relay(self.request, upstream)

    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True
        block_on_close = False

    with Server(("127.0.0.1", 0), Handler) as server:
        threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        ).start()
        try:
            yield {
                # "<-loopback>": loopback and link-local requests go through the proxy too.
                "proxy": {
                    "server": f"http://127.0.0.1:{server.server_address[1]}",
                    "bypass": "<-loopback>",
                },
                "args": ["--force-webrtc-ip-handling-policy=disable_non_proxied_udp"],
            }
        finally:
            server.shutdown()


class BrowserRuntime:
    """Execute a short browser action sequence and retain its local evidence."""

    def __init__(
        self, data_dir: Path | str, *, policy: BrowserPolicy | None = None
    ) -> None:
        self.artifact_dir = Path(data_dir).expanduser().resolve() / "browser-artifacts"
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.policy = policy or BrowserPolicy()

    def run(
        self,
        url: str,
        *,
        actions: list[dict[str, Any]] | None = None,
        approved: bool = False,
        timeout_seconds: int = 120,
    ) -> dict[str, Any]:
        hostname = self.policy.authorize(url, approved=approved)
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise BrowserRuntimeError(
                "Browser automation is optional. Rerun `installers/windows/install.ps1` from the repository checkout to restore browser dependencies, then install Chromium in that environment with `playwright install chromium`."
            ) from exc

        run_id = uuid4().hex
        screenshot_path = self.artifact_dir / f"{run_id}.png"
        try:
            with (
                guarded_launch(self.policy, approved=approved, url=url) as options,
                sync_playwright() as playwright,
            ):
                browser = playwright.chromium.launch(headless=True, **options)
                try:
                    page = browser.new_page()
                    console_errors: list[str] = []
                    page.on(
                        "console",
                        lambda message: console_errors.append(message.text)
                        if message.type == "error"
                        and len(console_errors) < BROWSER_CONSOLE_ERRORS_MAX
                        else None,
                    )
                    page.on(
                        "pageerror",
                        lambda error: console_errors.append(str(error))
                        if len(console_errors) < BROWSER_CONSOLE_ERRORS_MAX
                        else None,
                    )
                    page.goto(
                        url,
                        wait_until="domcontentloaded",
                        timeout=max(1, int(timeout_seconds)) * 1000,
                    )
                    evidence = [
                        {"action": "navigate", "url": page.url, "title": page.title()}
                    ]
                    for action in list(actions or [])[:30]:
                        self._apply_action(page, action)
                        evidence.append(
                            {"action": str(action.get("action", "")), "url": page.url}
                        )
                    page.screenshot(path=str(screenshot_path), full_page=True)
                    prune_files(
                        self.artifact_dir,
                        "*.png",
                        keep=BROWSER_ARTIFACTS_KEEP,
                        max_total_bytes=BROWSER_ARTIFACTS_MAX_BYTES,
                    )
                    browser_evidence = {
                        "url": page.url,
                        "title": page.title(),
                        "console_errors": console_errors,
                        "evidence": evidence,
                    }
                finally:
                    browser.close()
        except BrowserRuntimeError:
            raise
        except Exception as exc:
            raise BrowserRuntimeError(str(exc) or "Browser automation failed.") from exc
        return {
            "run_id": run_id,
            "hostname": hostname,
            "approved": bool(approved),
            "browser": browser_evidence,
            "artifact": str(screenshot_path) if screenshot_path.is_file() else "",
        }

    @staticmethod
    def _apply_action(page: Any, action: dict[str, Any]) -> None:
        kind = str(action.get("action", "")).strip()
        if kind == "wait":
            # Actions may be written by a model: one wait must not hold the run for hours.
            try:
                pause = int(action.get("ms", 250))
            except (TypeError, ValueError, OverflowError) as exc:
                raise BrowserRuntimeError(
                    "Browser wait needs a whole number of milliseconds."
                ) from exc
            page.wait_for_timeout(max(0, min(pause, MAX_WAIT_MS)))
            return
        if action.get("test_id"):
            locator = page.get_by_test_id(str(action["test_id"]))
        elif action.get("role"):
            locator = page.get_by_role(str(action["role"]), name=action.get("name"))
        elif action.get("selector"):
            locator = page.locator(str(action["selector"]))
        else:
            raise BrowserRuntimeError(
                "Browser actions need selector, test_id, or role."
            )
        if kind == "click":
            locator.click()
        elif kind == "fill":
            locator.fill(str(action.get("value", "")))
        elif kind == "press":
            locator.press(str(action.get("key", "Enter")))
        else:
            raise BrowserRuntimeError(f"Unsupported browser action '{kind}'.")
