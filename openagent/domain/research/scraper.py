"""Privacy-first web scraper for knowledge ingestion.

Features
--------
* Fetches web pages using stdlib only (urllib.request)
* Converts HTML → clean text using stdlib html.parser
* Respects robots.txt (cached, privacy-first)
* Extracts metadata: title, description, author, keywords, open-graph
* Scheduled scraping with configurable intervals
* Feeds directly into the KnowledgeEngine
* Monitors URL content changes (diff summary)
* No external tracking; all HTTP requests use a minimal User-Agent
* Rate limiting: max 1 request per domain per 2 seconds

Security
--------
* URL validation: only http/https allowed
* Private network IP ranges are blocked (no SSRF)
* Max response size enforced (5 MB)
* Timeout enforced (15 s)
"""

from __future__ import annotations

import hashlib
import uuid
from collections import OrderedDict
import ipaddress
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone, timedelta
from html.parser import HTMLParser
from typing import Any
from urllib.robotparser import RobotFileParser

from ..security.egress import EgressClient, EgressError, EgressPolicy
from ...infrastructure.persistence.models import AuditEvent, utc_now
from ...infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.hashing import sha256_hex
from openagent.infrastructure.util.limits import MIB, SCHEDULE_INTERVAL_MAX_SECONDS


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


class RobotsUnavailable(RuntimeError):
    """robots.txt could not be read, so the crawl must not proceed (RFC 9309)."""


ROBOTS_CACHE_MAX_ENTRIES = 512
_UA = "OpenAgent/1.0 (self-hosted; privacy-first; +https://github.com/openagent)"
_MAX_BYTES = 5 * MIB  # 5 MB
_TIMEOUT = 15  # seconds
_RATE_LIMIT_SECONDS = 2  # min gap between requests to same domain

_domain_last_request: dict[str, float] = {}


# ---------------------------------------------------------------------------
# HTML → text parser
# ---------------------------------------------------------------------------


class _TextExtractor(HTMLParser):
    """Minimal HTML → plain-text converter."""

    _SKIP = {"script", "style", "noscript"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._buf: list[str] = []
        self.title = ""
        self.description = ""
        self.author = ""
        self.keywords: list[str] = []
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_dict = dict(attrs)
        if tag in self._SKIP:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True
        if tag == "meta":
            name = (attr_dict.get("name") or attr_dict.get("property") or "").lower()
            content = attr_dict.get("content") or ""
            if name in ("description", "og:description", "twitter:description"):
                self.description = content
            elif name == "author":
                self.author = content
            elif name == "keywords":
                self.keywords = [k.strip() for k in content.split(",") if k.strip()]
            elif name in ("og:title", "twitter:title") and not self.title:
                self.title = content
        if tag in ("p", "br", "div", "h1", "h2", "h3", "h4", "li"):
            self._buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title and not self.title:
            self.title = data.strip()
        self._buf.append(data)

    def get_text(self) -> str:
        raw = "".join(self._buf)
        # Collapse whitespace
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        raw = re.sub(r"[ \t]+", " ", raw)
        return raw.strip()


def extract_html_title(html: str) -> str:
    """Return the parsed document title, or an empty string when absent."""
    extractor = _TextExtractor()
    extractor.feed(html or "")
    return extractor.title


# ---------------------------------------------------------------------------
# Security helpers
# ---------------------------------------------------------------------------


def _validate_url(url: str) -> str:
    """Raise ValueError if the URL is invalid or targets private networks."""
    try:
        return EgressPolicy().authorize(url, approved=True).url
    except EgressError as exc:
        raise ValueError(str(exc)) from exc


def _validate_scheduled_url(url: str) -> str:
    """Validate a URL for storage without performing DNS or network access.

    DNS and resolved-address policy are rechecked immediately before every
    fetch by ``_validate_url`` and ``EgressClient``. Scheduling a job must work
    offline and must never resolve or contact its destination.
    """
    value = str(url or "").strip()
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Outbound destinations must use a complete HTTP or HTTPS URL.")
    if parsed.username or parsed.password:
        raise ValueError("Outbound URLs cannot contain credentials.")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("Outbound URL has an invalid port.") from exc
    hostname = parsed.hostname.rstrip(".").casefold()
    if hostname == "localhost" or hostname.endswith((".localhost", ".local")):
        raise ValueError("Local and private outbound destinations are blocked.")
    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        literal = None
    if literal is not None and not literal.is_global:
        raise ValueError(
            "Private, link-local, reserved, multicast, and loopback destinations are blocked."
        )
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path or "/", parsed.query, "")
    )


def _rate_limit(domain: str) -> None:
    """Block if we've hit the same domain too recently."""
    last = _domain_last_request.get(domain, 0)
    elapsed = time.monotonic() - last
    if elapsed < _RATE_LIMIT_SECONDS:
        time.sleep(_RATE_LIMIT_SECONDS - elapsed)
    _domain_last_request[domain] = time.monotonic()


# ---------------------------------------------------------------------------
# WebScraper
# ---------------------------------------------------------------------------


class WebScraper:
    """Privacy-first web scraper for knowledge ingestion."""

    def __init__(self, store: OpenAgentStore) -> None:
        self.store = store
        self.egress = EgressClient()
        self._robots_cache: OrderedDict[str, tuple[float, RobotFileParser]] = (
            OrderedDict()
        )
        self.initialize()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        self.store.initialize()

    # ------------------------------------------------------------------
    # Core scrape
    # ------------------------------------------------------------------

    def scrape_url(
        self,
        url: str,
        *,
        project: str = "default",
        respect_robots: bool = True,
        ingest_to_knowledge: bool = True,
        include_text: bool = False,
        allow_external: bool = False,
        job_id: str = "",
    ) -> dict[str, Any]:
        """Fetch a URL, extract text, optionally ingest it, and record the outcome in history.

        A manual extraction has no *job_id*; a scheduled one passes its job.
        Every outcome (fetched, blocked by robots.txt, failed) is recorded, so
        the history shows what actually happened.
        """
        result = self._fetch_and_extract(
            url,
            project=project,
            respect_robots=respect_robots,
            ingest_to_knowledge=ingest_to_knowledge,
            include_text=include_text,
            allow_external=allow_external,
        )
        self._record_result(job_id, project, str(result.get("url") or url), result)
        return result

    def _record_result(
        self, job_id: str, project: str, url: str, result: dict[str, Any]
    ) -> None:
        with self.store.session() as conn:
            content_hash = (
                result.get("content_hash", "") if result.get("status") == "ok" else ""
            )
            previous = conn.execute(
                "SELECT content_hash FROM scrape_results WHERE project=? AND url=? AND content_hash<>'' "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (project, url),
            ).fetchone()
            changed = bool(content_hash) and (
                previous is None or previous[0] != content_hash
            )
            result["changed"] = changed
            conn.execute(
                "INSERT INTO scrape_results VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    uuid.uuid4().hex,
                    job_id,
                    project,
                    url,
                    result.get("status_code", 0),
                    result.get("title", ""),
                    content_hash,
                    result.get("word_count", 0),
                    int(changed),
                    result.get("knowledge_doc_id", ""),
                    result.get("error", ""),
                    utc_now(),
                ),
            )

    def _fetch_and_extract(
        self,
        url: str,
        *,
        project: str,
        respect_robots: bool,
        ingest_to_knowledge: bool,
        include_text: bool,
        allow_external: bool,
    ) -> dict[str, Any]:
        url = _validate_url(url.strip())
        parsed = urllib.parse.urlparse(url)
        domain = parsed.netloc or parsed.hostname or url

        # Robots.txt check
        try:
            allowed = not respect_robots or self._is_allowed(
                url, domain, project=project, allow_external=allow_external
            )
        except RobotsUnavailable as exc:
            result = {"url": url, "status": "robots_unavailable", "error": str(exc)}
            self._record_scrape_audit(project, result)
            return result
        if not allowed:
            result = {
                "url": url,
                "status": "blocked_by_robots",
                "error": "robots.txt disallows this URL.",
            }
            self._record_scrape_audit(project, result)
            return result

        _rate_limit(domain)

        # Fetch
        try:

            def check_redirect(destination: str) -> None:
                try:
                    destination = _validate_url(destination)
                except ValueError as exc:
                    raise EgressError(str(exc)) from exc
                target = urllib.parse.urlparse(destination)
                target_domain = target.netloc or target.hostname or destination
                try:
                    redirect_allowed = not respect_robots or self._is_allowed(
                        destination,
                        target_domain,
                        project=project,
                        allow_external=allow_external,
                    )
                except RobotsUnavailable as exc:
                    raise EgressError(str(exc)) from exc
                if not redirect_allowed:
                    raise EgressError("robots.txt disallows the redirect destination.")
                _rate_limit(target_domain)

            response = self.egress.fetch(
                url,
                approved=allow_external,
                purpose="knowledge web scrape",
                headers={
                    "User-Agent": _UA,
                    "Accept": "text/html,application/xhtml+xml",
                    "Accept-Language": "en-US,en;q=0.9",
                },
                timeout_seconds=_TIMEOUT,
                max_response_bytes=_MAX_BYTES,
                on_redirect=check_redirect,
                allowed_content_types={
                    "text/html",
                    "application/xhtml+xml",
                    "text/plain",
                },
            )
            status_code = response.status
            raw = response.body
            content_type = response.headers.get("content-type", "")
            if status_code < 200 or status_code >= 300:
                raise EgressError(f"Scrape destination returned HTTP {status_code}.")
        except (EgressError, PermissionError) as exc:
            result = {
                "url": url,
                "status": "error",
                "status_code": 0,
                "error": str(exc),
            }
            self._record_scrape_audit(project, result)
            return result

        # Decode
        charset = "utf-8"
        media_type, _, parameters = content_type.partition(";")
        declared = re.search(
            r"charset\s*=\s*[\"']?([^\s;\"']+)", parameters, re.IGNORECASE
        )
        if declared:
            charset = declared.group(1)
        try:
            html = raw.decode(charset, errors="replace")
        except LookupError:
            html = raw.decode("utf-8", errors="replace")

        # Parse
        extractor = _TextExtractor()
        # Plain text is not markup: parsing it would drop "<...>" and rewrite entities.
        plain = media_type.strip().lower() == "text/plain"
        if not plain:
            try:
                extractor.feed(html)
            except Exception:
                pass
        text = html.strip() if plain else extractor.get_text()
        title = extractor.title or url
        description = extractor.description

        content_hash = sha256_hex(text)[:32]
        word_count = len(text.split())

        result: dict[str, Any] = {
            "url": url,
            "status": "ok",
            "status_code": status_code,
            "title": title,
            "description": description,
            "author": extractor.author,
            "keywords": extractor.keywords,
            "text_preview": text[:500],
            "word_count": word_count,
            "content_hash": content_hash,
            "knowledge_doc_id": "",
        }
        if include_text:
            result["text"] = text[:100_000]

        # Ingest into knowledge engine
        if ingest_to_knowledge and text.strip():
            try:
                from ..knowledge.knowledge import KnowledgeEngine

                knowledge = KnowledgeEngine(self.store)
                doc = knowledge.ingest_text(
                    title=title,
                    content=text[:50_000],
                    project=project,
                    source="web-scrape",
                    source_path=url,
                    metadata={
                        "url": url,
                        "description": description,
                        "author": extractor.author,
                        "keywords": extractor.keywords,
                        "content_hash": content_hash,
                    },
                )
                result["knowledge_doc_id"] = doc.get("id", "")
            except Exception as exc:
                result["ingest_error"] = str(exc)

        self._record_scrape_audit(project, result)
        return result

    # ------------------------------------------------------------------
    # Scheduled scraping
    # ------------------------------------------------------------------

    def schedule_scrape(
        self,
        url: str,
        *,
        project: str = "default",
        interval_hours: float = 24.0,
        label: str = "",
        allow_external: bool = False,
    ) -> dict[str, Any]:
        """Register a URL for periodic scraping."""
        if (
            isinstance(interval_hours, bool)
            or not isinstance(interval_hours, (int, float))
            or not math.isfinite(interval_hours)
            or not 0 < interval_hours <= SCHEDULE_INTERVAL_MAX_SECONDS / 3600
        ):
            raise ValueError("interval_hours must be a finite positive number")
        interval_hours = float(interval_hours)
        url = _validate_scheduled_url(url)
        now = utc_now()
        job_id = hashlib.md5(f"scrape-{project}-{url}".encode()).hexdigest()
        next_run = (datetime.now(timezone.utc) + timedelta(hours=0.001)).isoformat()
        status = "scheduled" if allow_external else "awaiting_approval"
        with self.store.session() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO scrape_jobs VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job_id,
                    project,
                    url,
                    "",
                    interval_hours,
                    "",
                    next_run,
                    status,
                    json.dumps(
                        {"label": label, "external_approved": bool(allow_external)}
                    ),
                    now,
                    now,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="scraper",
                action="scraper.schedule",
                resource=f"scraper:job:{job_id}",
                project=project,
                metadata={"url": url, "interval_hours": interval_hours},
            )
        )
        return {
            "job_id": job_id,
            "url": url,
            "interval_hours": interval_hours,
            "next_run": next_run,
            "status": status,
            "external_approved": bool(allow_external),
        }

    def list_scheduled(self, *, project: str = "default") -> list[dict[str, Any]]:
        with self.store.session() as conn:
            rows = conn.execute(
                "SELECT id,project,url,interval_hours,last_run,next_run,status,metadata_json,created_at "
                "FROM scrape_jobs WHERE project=? ORDER BY next_run LIMIT 100",
                (project,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "project": r[1],
                "url": r[2],
                "interval_hours": r[3],
                "last_run": r[4],
                "next_run": r[5],
                "status": r[6],
                "metadata": json.loads(r[7] or "{}"),
                "created_at": r[8],
            }
            for r in rows
        ]

    def cancel_scheduled(
        self, job_id: str, *, project: str = "default"
    ) -> dict[str, Any] | None:
        """Cancel a pending recurring fetch without deleting its history.

        A running fetch is not interruptible; its state is returned unchanged
        so the caller can report that cancellation arrived too late.
        """
        job_id = str(job_id).strip()
        project = str(project).strip() or "default"
        if not job_id:
            return None
        now = utc_now()
        cancelled = False
        with self.store.session() as conn:
            row = conn.execute(
                "SELECT id,project,url,interval_hours,last_run,next_run,status,metadata_json,created_at "
                "FROM scrape_jobs WHERE id=? AND project=?",
                (job_id, project),
            ).fetchone()
            if row is None:
                return None
            status = str(row[6] or "")
            if status in {"scheduled", "awaiting_approval"}:
                cursor = conn.execute(
                    "UPDATE scrape_jobs SET status='cancelled', updated_at=? "
                    "WHERE id=? AND project=? AND status IN ('scheduled','awaiting_approval')",
                    (now, job_id, project),
                )
                if cursor.rowcount == 1:
                    status = "cancelled"
                    cancelled = True
                else:
                    # A due-job worker may have claimed the row after our
                    # initial read. Return the committed status so callers do
                    # not report a stale pending state as cancelled.
                    current = conn.execute(
                        "SELECT status FROM scrape_jobs WHERE id=? AND project=?",
                        (job_id, project),
                    ).fetchone()
                    status = str(current[0] or "") if current else ""
            result = {
                "id": row[0],
                "project": row[1],
                "url": row[2],
                "interval_hours": row[3],
                "last_run": row[4],
                "next_run": row[5],
                "status": status,
                "metadata": json.loads(row[7] or "{}"),
                "created_at": row[8],
            }
        if cancelled:
            self.store.add_audit_event(
                AuditEvent(
                    actor="scraper",
                    action="scraper.schedule.cancel",
                    resource=f"scraper:job:{job_id}",
                    project=project,
                    status="allowed",
                    metadata={"status": "cancelled"},
                )
            )
        return result

    def recover_interrupted_schedules(self) -> int:
        """Requeue schedules left in running state by an interrupted process."""
        now = utc_now()
        with self.store.session() as conn:
            cursor = conn.execute(
                "UPDATE scrape_jobs SET status='scheduled', updated_at=? WHERE status='running'",
                (now,),
            )
            recovered = cursor.rowcount
        if recovered:
            self.store.add_audit_event(
                AuditEvent(
                    actor="scraper",
                    action="scraper.schedule.recover",
                    resource="scraper:jobs",
                    status="allowed",
                    metadata={"recovered_count": recovered},
                )
            )
        return recovered

    def run_due_jobs(self, *, project: str = "default") -> dict[str, Any]:
        """Run all scheduled scrape jobs that are due."""
        now = utc_now()
        with self.store.session() as conn:
            rows = conn.execute(
                "SELECT id, url, interval_hours, metadata_json FROM scrape_jobs "
                "WHERE project=? AND next_run <= ? AND status='scheduled' LIMIT 10",
                (project, now),
            ).fetchall()
        ran = 0
        errors = 0
        for row in rows:
            job_id, url, interval_hours, metadata_json = row
            # A concurrent cancellation either wins first, or sees running
            # and reports that the current fetch cannot be interrupted.
            with self.store.session() as conn:
                claim = conn.execute(
                    "UPDATE scrape_jobs SET status='running', updated_at=? "
                    "WHERE id=? AND project=? AND status='scheduled' AND next_run<=?",
                    (now, job_id, project, now),
                )
                if claim.rowcount != 1:
                    continue
            metadata = json.loads(metadata_json or "{}")
            try:
                result = self.scrape_url(
                    url,
                    project=project,
                    allow_external=bool(metadata.get("external_approved")),
                    job_id=job_id,
                )
            except Exception as exc:  # noqa: BLE001 - a claimed job must not stay "running"
                result = {
                    "url": url,
                    "status": "error",
                    "status_code": 0,
                    "error": str(exc),
                }
                self._record_scrape_audit(project, result)
                self._record_result(job_id, project, url, result)
            status = result.get("status", "error")
            next_run = (
                datetime.now(timezone.utc) + timedelta(hours=interval_hours)
            ).isoformat()
            with self.store.session() as conn:
                conn.execute(
                    "UPDATE scrape_jobs SET last_run=?, next_run=?, status='scheduled', updated_at=? WHERE id=? AND project=?",
                    (now, next_run, now, job_id, project),
                )
            if status == "ok":
                ran += 1
            else:
                errors += 1
        return {"ran": ran, "errors": errors, "total_due": len(rows)}

    def get_scrape_history(
        self, url: str = "", *, project: str = "default", limit: int = 20
    ) -> list[dict[str, Any]]:
        """Return recent scrape history for a project, optionally narrowed to a URL."""
        limit = max(1, min(int(limit), 500))
        with self.store.session() as conn:
            if url:
                rows = conn.execute(
                    "SELECT id,url,status_code,title,content_hash,word_count,changed,"
                    "knowledge_doc_id,error,created_at "
                    "FROM scrape_results WHERE project=? AND url=? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                    (project, url, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id,url,status_code,title,content_hash,word_count,changed,"
                    "knowledge_doc_id,error,created_at "
                    "FROM scrape_results WHERE project=? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                    (project, limit),
                ).fetchall()
        return [
            {
                "id": r[0],
                "url": r[1],
                "status_code": r[2],
                "title": r[3],
                "content_hash": r[4],
                "word_count": r[5],
                "changed": bool(r[6]),
                "knowledge_doc_id": r[7],
                "error": r[8],
                "created_at": r[9],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # robots.txt
    # ------------------------------------------------------------------

    def _is_allowed(
        self, url: str, domain: str, *, project: str, allow_external: bool
    ) -> bool:
        """Whether robots.txt lets this crawler fetch *url*, following RFC 9309.

        A 2xx robots.txt is obeyed; a 4xx means the site set no rules, so
        fetching is allowed. A 5xx or an unreachable robots.txt cannot be
        read, so nothing is fetched and RobotsUnavailable says why. A refusal
        because external access was not approved is raised as such, never
        reported as a robots rule. Only definite answers are cached (1 hour).
        """
        now = time.monotonic()
        parsed = urllib.parse.urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        cached = self._robots_cache.get(origin)
        if cached and (now - cached[0]) < 3600:
            self._robots_cache.move_to_end(origin)
            return cached[1].can_fetch(_UA, url)
        if cached:
            self._robots_cache.pop(origin, None)
        try:
            response = self.egress.fetch(
                f"{origin}/robots.txt",
                approved=allow_external,
                purpose="robots.txt policy check",
                headers={"User-Agent": _UA, "Accept": "text/plain"},
                timeout_seconds=min(_TIMEOUT, 5),
                max_response_bytes=256 * 1024,
                allowed_content_types={
                    "text/plain",
                    "text/html",
                    "application/octet-stream",
                },
            )
        except PermissionError:
            raise
        except Exception as exc:
            raise RobotsUnavailable(
                f"robots.txt at {origin} could not be read ({exc}); nothing was fetched."
            ) from exc
        if response.status >= 500:
            raise RobotsUnavailable(
                f"robots.txt at {origin} answered HTTP {response.status}; nothing was fetched."
            )
        rules = RobotFileParser()
        # parse() also marks the rules as read; an unread parser refuses every URL.
        rules.parse(
            response.body.decode("utf-8", errors="replace").splitlines()
            if 200 <= response.status < 300
            else []
        )
        self._robots_cache[origin] = (now, rules)
        self._robots_cache.move_to_end(origin)
        while len(self._robots_cache) > ROBOTS_CACHE_MAX_ENTRIES:
            self._robots_cache.popitem(last=False)
        return rules.can_fetch(_UA, url)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self, *, project: str = "default") -> dict[str, Any]:
        with self.store.session() as conn:
            n_jobs = conn.execute(
                "SELECT COUNT(*) FROM scrape_jobs WHERE project=?", (project,)
            ).fetchone()[0]
            n_results = conn.execute(
                "SELECT COUNT(*) FROM scrape_results WHERE project=?", (project,)
            ).fetchone()[0]
        return {
            "scheduled_jobs": n_jobs,
            "total_scrapes": n_results,
            "project": project,
            "features": [
                "robots-txt-compliant",
                "ssrf-protected",
                "rate-limited",
                "html-to-text",
                "metadata-extraction",
                "scheduled-scraping",
                "knowledge-ingest",
                "change-detection",
                "content-hashing",
            ],
        }

    def _record_scrape_audit(self, project: str, result: dict[str, Any]) -> None:
        self.store.add_audit_event(
            AuditEvent(
                actor="scraper",
                action="scraper.fetch",
                resource=f"scraper:fetch:{result.get('url', '')}",
                project=project,
                status="ok" if result.get("status") == "ok" else "error",
                metadata={
                    "url": result.get("url", ""),
                    "title": result.get("title", ""),
                    "status": result.get("status", ""),
                    "status_code": result.get("status_code", 0),
                    "word_count": result.get("word_count", 0),
                    "error": result.get("error", ""),
                },
            )
        )
