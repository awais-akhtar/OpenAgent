"""Stage 12 production runtime foundations.

This module keeps the project dependency-light while turning the remaining
production checklist into local, testable, auditable runtime surfaces.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import threading
from typing import Any

from openagent.application.app_packages import write_app_package_files
from openagent.application.browser_document import (
    BrowserDocument,
    render_filled_html,
    resolve_field_selector,
)
from openagent.application.production_policy import (
    conditions_match,
    validate_policy_conditions,
)
from openagent.application.production_rows import (
    agent_package_row,
    app_package_row,
    audit_anchor_row,
    connector_adapter_row,
    crypto_envelope_row,
    finetune_job_row,
    policy_rule_row,
    proactive_job_row,
    queue_job_row,
    vector_index_row,
    vector_record_row,
)
from openagent.domain.communications.communication import CommunicationHub
from openagent.domain.developer.developer import DeveloperPlatform
from openagent.domain.models.local_ai import LocalAIInfrastructure
from openagent.domain.media.media import MediaManager
from openagent.domain.security.egress import EgressError
from openagent.domain.security.install_secret import install_key
from openagent.domain.security.jwks import (
    validate_jwt_with_jwks,
    verify_rs256 as verify_rs256,
)
from openagent.domain.security.security_privacy import (
    SecurityPrivacyManager,
    decrypt_text,
    encrypt_text,
)
from openagent.infrastructure.persistence.data_paths import (
    migrate_column,
    resolve_stored_path_or_empty,
    storable_path,
)
from openagent.infrastructure.persistence.models import (
    AuditEvent,
    ContextEvent,
    decode_base64url as b64url_decode,  # noqa: F401 - compatibility export
    hash_json,
    sha256,  # noqa: F401 - compatibility export
    stable_id,
    unique_id,
    utc_now,
    without_vector,
)
from openagent.infrastructure.persistence.owner_space import ACCOUNT_SPACE_SEPARATOR
from openagent.infrastructure.persistence.production_schema import PRODUCTION_SCHEMA
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.files import is_within
from openagent.infrastructure.util.text import stored_error_text
from openagent.model_gateway import ModelGateway, local_hash_embedding

# The constant public key old packages were signed with; read-only, never used to sign.
LEGACY_PACKAGE_KEY = b"openagent-agent-marketplace"


JOB_LEASE_SECONDS = 900


class ProductionRuntimeError(RuntimeError):
    """Raised when a production runtime operation is invalid or unsafe."""


class _JobLease:
    """Refreshes a running job's lease (updated_at) so a long job is not recovered and run twice.

    `token` is the updated_at value last written by the holder; every write is guarded by it, so a job that
    was recovered and re-claimed by someone else can no longer be touched by this holder.
    """

    def __init__(
        self,
        store: OpenAgentStore,
        job_id: str,
        token: str,
        *,
        interval: float | None = None,
    ) -> None:
        self.store = store
        self.job_id = job_id
        self.token = token
        self.interval = (
            interval if interval is not None else max(1.0, JOB_LEASE_SECONDS / 3.0)
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._beat, name=f"queue-heartbeat-{job_id[:8]}", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _beat(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                stamp = utc_now()
                with self.store.session() as connection:
                    cursor = connection.execute(
                        "UPDATE production_queue_jobs SET updated_at = ? WHERE id = ? AND status = 'running' AND updated_at = ?",
                        (stamp, self.job_id, self.token),
                    )
                if cursor.rowcount != 1:
                    return
                self.token = stamp
            except Exception:  # noqa: BLE001 - a missed beat must not kill the job
                pass


class ProductionRuntime:
    """Local production-depth systems with explicit privacy boundaries."""

    def __init__(self, store: OpenAgentStore, gateway: ModelGateway | None = None):
        self.store = store
        self.gateway = gateway or ModelGateway()
        self.package_root = (self.store.data_dir / "packages").resolve()
        self.package_root.mkdir(parents=True, exist_ok=True)
        self.initialize()
        self.seed_defaults()

    def initialize(self) -> None:
        with self.store.session() as connection:
            connection.executescript(PRODUCTION_SCHEMA)
            # Packages live in this data folder; rows record them relative to
            # it so a copied or moved data folder uses its own copy.
            migrate_column(
                connection,
                table="production_app_packages",
                key="id",
                column="package_path",
                data_dir=self.store.data_dir,
                managed_dirs=("packages",),
            )

    def _package_path(self, stored: Any) -> str:
        """The absolute folder a row's package_path names here, or '' when it is refused."""
        return resolve_stored_path_or_empty(self.store.data_dir, stored)

    def seed_defaults(self, project: str = "default") -> None:
        """Install the baseline for each protected scope that has no rules yet."""
        if not self.policy_rules(project=project, scope="external.model"):
            self.upsert_policy_rule(
                scope="external.model",
                effect="deny",
                project=project,
                conditions={"unless": "allow_external"},
                description="External model calls require explicit approval.",
                audit=False,
            )
        if not self.policy_rules(project=project, scope="connector.poll"):
            self.upsert_policy_rule(
                scope="connector.poll",
                effect="deny",
                project=project,
                conditions={"unless": "allow_external"},
                description="Live provider polling requires explicit approval.",
                audit=False,
            )

    def status(self, *, project: str = "default") -> dict[str, Any]:
        with self.store.session() as connection:
            tables = {
                "policy_rules": "production_policy_rules",
                "queued_jobs": "production_queue_jobs",
                "audit_anchors": "production_audit_anchors",
                "vector_indexes": "production_vector_indexes",
                "crypto_envelopes": "production_crypto_envelopes",
                "automation_runs": "production_automation_runs",
                "app_packages": "production_app_packages",
                "agent_packages": "production_agent_marketplace",
                "finetune_jobs": "production_finetune_jobs",
                "proactive_jobs": "production_proactive_jobs",
                "federated_rounds": "production_federated_rounds",
                "sync_bundles": "production_sync_bundles",
                "sdk_packages": "production_sdk_packages",
                "sandbox_runs": "production_sandbox_runs",
            }
            counts = {
                key: connection.execute(
                    f"SELECT count(*) FROM {table} WHERE project = ?", (project,)
                ).fetchone()[0]
                for key, table in tables.items()
            }
            counts["connector_adapters"] = connection.execute(
                "SELECT count(*) FROM production_connector_adapters"
            ).fetchone()[0]
            counts["hardware_keys"] = connection.execute(
                "SELECT count(*) FROM production_hardware_keys WHERE project = ?",
                (project,),
            ).fetchone()[0]
        return {
            "project": project,
            **counts,
            "privacy_boundary": "Stage 12 production runtime stores all records locally and gates external effects.",
        }

    def upsert_policy_rule(
        self,
        *,
        scope: str,
        effect: str,
        project: str = "default",
        conditions: dict[str, Any] | None = None,
        priority: int = 100,
        description: str = "",
        audit: bool = True,
    ) -> dict[str, Any]:
        if effect not in {"allow", "deny"}:
            raise ValueError("Policy effect must be allow or deny.")
        validate_policy_conditions(conditions or {})
        rule_id = stable_id("production-policy", project, scope, str(priority), effect)
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO production_policy_rules (
                    id, project, scope, effect, conditions_json, priority,
                    description, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM production_policy_rules WHERE id = ?), ?), ?)
                """,
                (
                    rule_id,
                    project,
                    scope,
                    effect,
                    json.dumps(conditions or {}, sort_keys=True),
                    priority,
                    description,
                    rule_id,
                    now,
                    now,
                ),
            )
        if audit:
            self._audit(
                "production.policy.upsert",
                rule_id,
                project=project,
                metadata={"scope": scope, "effect": effect},
            )
        return self.policy_rule(rule_id) or {}

    def policy_rule(self, rule_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM production_policy_rules WHERE id = ?", (rule_id,)
            ).fetchone()
        return policy_rule_row(row) if row else None

    def policy_rules(
        self, *, project: str = "default", scope: str = ""
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        params: list[Any] = [project]
        if scope:
            clauses.append("scope = ?")
            params.append(scope)
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM production_policy_rules WHERE {' AND '.join(clauses)} ORDER BY priority ASC, effect DESC, id ASC",
                tuple(params),
            ).fetchall()
        return [policy_rule_row(row) for row in rows]

    def evaluate_policy(
        self,
        *,
        scope: str,
        context: dict[str, Any] | None = None,
        project: str = "default",
    ) -> dict[str, Any]:
        context = context or {}
        matched = []
        protected = scope in {"external.model", "connector.poll"}
        decision = (
            "deny"
            if protected and context.get("allow_external") is not True
            else "allow"
        )
        self.seed_defaults(project)
        for rule in self.policy_rules(project=project, scope=scope):
            try:
                validate_policy_conditions(rule["conditions"])
            except ValueError:
                matched.append(rule)
                decision = "deny"
                break
            if conditions_match(rule["conditions"], context):
                matched.append(rule)
                decision = rule["effect"]
                break
        result = {
            "allowed": decision == "allow",
            "decision": decision,
            "scope": scope,
            "matched_rules": matched,
        }
        self._audit(
            "production.policy.evaluate", scope, project=project, metadata=result
        )
        return result

    def enqueue_job(
        self,
        *,
        kind: str,
        payload: dict[str, Any],
        project: str = "default",
        queue: str = "default",
        max_attempts: int = 3,
        next_run_at: str = "",
    ) -> dict[str, Any]:
        job_id = unique_id(
            "production-job",
            project,
            queue,
            kind,
            json.dumps(payload, sort_keys=True),
            utc_now(),
        )
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO production_queue_jobs (
                    id, project, queue, kind, payload_json, status, attempts,
                    max_attempts, next_run_at, result_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    project,
                    queue,
                    kind,
                    json.dumps(payload, sort_keys=True),
                    "queued",
                    0,
                    max(1, int(max_attempts)),
                    next_run_at,
                    "{}",
                    now,
                    now,
                ),
            )
        self._audit(
            "production.queue.enqueue",
            job_id,
            project=project,
            metadata={"kind": kind, "queue": queue},
        )
        return self.get_job(job_id) or {}

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM production_queue_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return queue_job_row(row) if row else None

    def jobs(
        self, *, project: str = "default", status: str = "", limit: int = 100
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        params: list[Any] = [project]
        if status:
            clauses.append("status = ?")
            params.append(status)
        params.append(max(1, min(limit, 500)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM production_queue_jobs WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [queue_job_row(row) for row in rows]

    def is_installation_owner(self, user_id: str) -> bool:
        """Whether *user_id* is an active installation owner (False when unknown or accounts are absent)."""
        try:
            with self.store.session() as connection:
                row = connection.execute(
                    "SELECT role, status FROM auth_users WHERE id = ?", (user_id,)
                ).fetchone()
        except Exception:
            return False
        return row is not None and row[0] == "owner" and row[1] == "active"

    def _recover_stale_jobs(self, *, queue: str, project: str, now: str) -> int:
        """Return 'running' jobs whose lease (updated_at) expired to 'queued', or 'failed' once attempts are used up."""
        cutoff = (
            (datetime.now(timezone.utc) - timedelta(seconds=JOB_LEASE_SECONDS))
            .replace(microsecond=0)
            .isoformat()
        )
        with self.store.session() as connection:
            cursor = connection.execute(
                """
                UPDATE production_queue_jobs
                SET attempts = attempts + 1,
                    status = CASE WHEN attempts + 1 >= max_attempts THEN 'failed' ELSE 'queued' END,
                    result_json = CASE WHEN attempts + 1 >= max_attempts
                        THEN '{"error": "lease expired"}' ELSE result_json END,
                    updated_at = ?
                WHERE project = ? AND queue = ? AND status = 'running' AND updated_at < ?
                """,
                (now, project, queue, cutoff),
            )
            return cursor.rowcount or 0

    def run_next_job(
        self,
        *,
        queue: str = "default",
        project: str = "default",
        privileged: bool = True,
    ) -> dict[str, Any]:
        now = utc_now()
        self._recover_stale_jobs(queue=queue, project=project, now=now)
        row = None
        for _ in range(8):
            with self.store.session() as connection:
                candidate = connection.execute(
                    """
                    SELECT * FROM production_queue_jobs
                    WHERE project = ? AND queue = ? AND status = 'queued'
                      AND (next_run_at = '' OR next_run_at <= ?)
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (project, queue, now),
                ).fetchone()
                if candidate is None:
                    break
                # Atomic claim: only one caller flips queued -> running.
                claim_stamp = utc_now()
                claimed = connection.execute(
                    "UPDATE production_queue_jobs SET status = 'running', updated_at = ? WHERE id = ? AND status = 'queued'",
                    (claim_stamp, candidate["id"]),
                )
                if claimed.rowcount == 1:
                    row = candidate
                    break
        if row is None:
            return {"ran": False, "reason": "no_due_job"}
        job = queue_job_row(row)
        attempts = job["attempts"] + 1
        lease = _JobLease(self.store, job["id"], claim_stamp)
        lease.start()
        try:
            if not privileged and job["kind"] in PRIVILEGED_JOB_KINDS:
                raise PermissionError(
                    "This job type can only be run by the installation owner."
                )
            result = self._run_job_payload(job)
            status = "completed"
        except PermissionError as exc:
            result = {
                "error": stored_error_text(
                    exc, "The job was not permitted.", keep=(PermissionError,)
                )
            }
            status = "failed"
            attempts = job["max_attempts"]
        except Exception as exc:
            result = {
                "error": stored_error_text(
                    exc,
                    "The job failed.",
                    keep=(ValueError, LookupError, ProductionRuntimeError, EgressError),
                )
            }
            status = "failed" if attempts >= job["max_attempts"] else "queued"
        finally:
            lease.stop()
        # Only the current lease holder may finish the job: a recovered/re-queued job is left alone.
        with self.store.session() as connection:
            finished = connection.execute(
                """
                UPDATE production_queue_jobs
                SET status = ?, attempts = ?, result_json = ?, updated_at = ?
                WHERE id = ? AND status = 'running' AND updated_at = ?
                """,
                (
                    status,
                    attempts,
                    json.dumps(result, sort_keys=True),
                    utc_now(),
                    job["id"],
                    lease.token,
                ),
            )
        if finished.rowcount != 1:
            self._audit(
                "production.queue.lease_lost",
                job["id"],
                project=project,
                status="denied",
                metadata={"kind": job["kind"]},
            )
            return {
                "ran": False,
                "reason": "lease_lost",
                "job": self.get_job(job["id"]),
            }
        self._audit(
            "production.queue.run",
            job["id"],
            project=project,
            status=status,
            metadata={"kind": job["kind"], "attempts": attempts},
        )
        return {"ran": True, "job": self.get_job(job["id"])}

    def anchor_audit_log(
        self, *, project: str = "default", storage_mode: str = "local-append-only"
    ) -> dict[str, Any]:
        events = self.store.list_audit_events(
            project=None if project == "*" else project, limit=500
        )
        if not events:
            raise ValueError("No audit events are available to anchor.")
        event_hashes = [
            hash_json(event)
            for event in sorted(
                events, key=lambda item: (item["created_at"], item["id"])
            )
        ]
        merkle_root = merkle(event_hashes)
        previous = self.audit_anchors(project=project, limit=1)
        previous_hash = previous[0]["anchor_hash"] if previous else "0" * 64
        anchor_id = unique_id(
            "audit-anchor", project, merkle_root, previous_hash, utc_now()
        )
        anchor_hash = sha256(f"{previous_hash}:{merkle_root}:{len(event_hashes)}")
        created_at = utc_now()
        ordered_events = sorted(
            events, key=lambda item: (item["created_at"], item["id"])
        )
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO production_audit_anchors (
                    id, project, from_event_id, to_event_id, event_count, merkle_root,
                    previous_anchor_hash, anchor_hash, storage_mode, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    anchor_id,
                    project,
                    ordered_events[0]["id"],
                    ordered_events[-1]["id"],
                    len(event_hashes),
                    merkle_root,
                    previous_hash,
                    anchor_hash,
                    storage_mode,
                    created_at,
                ),
            )
        self._audit(
            "production.audit.anchor",
            anchor_id,
            project=project,
            metadata={"event_count": len(event_hashes)},
        )
        return self.audit_anchors(project=project, limit=1)[0]

    def audit_anchors(
        self, *, project: str = "default", limit: int = 50
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM production_audit_anchors WHERE project = ? ORDER BY created_at DESC LIMIT ?",
                (project, max(1, min(limit, 200))),
            ).fetchall()
        return [audit_anchor_row(row) for row in rows]

    def create_vector_index(
        self,
        *,
        name: str,
        project: str = "default",
        dimensions: int = 64,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        name = name.strip() or "default"
        dimensions = max(1, min(int(dimensions), 4096))
        index_id = stable_id("production-vector-index", project, name)
        now = utc_now()
        with self.store.session() as connection:
            existing = connection.execute(
                "SELECT dimensions FROM production_vector_indexes WHERE id = ?",
                (index_id,),
            ).fetchone()
            if existing is not None and int(existing["dimensions"]) != dimensions:
                records = connection.execute(
                    "SELECT 1 FROM production_vector_records WHERE index_id = ? LIMIT 1",
                    (index_id,),
                ).fetchone()
                if records is not None:
                    raise ValueError(
                        "Vector index dimensions cannot change while records exist."
                    )
            connection.execute(
                """
                INSERT INTO production_vector_indexes (
                    id, project, name, dimensions, metric, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM production_vector_indexes WHERE id = ?), ?), ?)
                ON CONFLICT(id) DO UPDATE SET
                    dimensions = excluded.dimensions,
                    metric = excluded.metric,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    index_id,
                    project,
                    name,
                    dimensions,
                    "cosine",
                    json.dumps(metadata or {}, sort_keys=True),
                    index_id,
                    now,
                    now,
                ),
            )
        self._audit(
            "production.vector.index.upsert",
            index_id,
            project=project,
            metadata={"dimensions": dimensions},
        )
        return self.get_vector_index(index_id) or {}

    def get_vector_index(self, index_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM production_vector_indexes WHERE id = ?", (index_id,)
            ).fetchone()
        return vector_index_row(row) if row else None

    def upsert_vector(
        self,
        index_id: str,
        *,
        external_id: str,
        content: str,
        namespace: str = "default",
        vector: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        index = self.get_vector_index(index_id)
        if index is None:
            raise ValueError(f"Unknown vector index '{index_id}'.")
        vector = (
            local_hash_embedding(content, dimensions=index["dimensions"])
            if vector is None
            else vector
        )
        if len(vector) != index["dimensions"]:
            raise ValueError(f"Vector must have {index['dimensions']} dimensions.")
        try:
            vector = [float(item) for item in vector]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Vector values must be finite numbers.") from exc
        if not all(math.isfinite(item) for item in vector):
            raise ValueError("Vector values must be finite numbers.")
        record_id = stable_id("production-vector", index_id, namespace, external_id)
        now = utc_now()
        magnitude = vector_magnitude(vector)
        if not math.isfinite(magnitude):
            raise ValueError("Vector magnitude must be finite.")
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO production_vector_records (
                    id, index_id, project, namespace, external_id, content, vector_json,
                    magnitude, metadata_json, tombstoned, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, COALESCE((SELECT created_at FROM production_vector_records WHERE id = ?), ?), ?)
                """,
                (
                    record_id,
                    index_id,
                    index["project"],
                    namespace,
                    external_id,
                    content,
                    json.dumps(vector),
                    magnitude,
                    json.dumps(metadata or {}, sort_keys=True),
                    record_id,
                    now,
                    now,
                ),
            )
        self._audit(
            "production.vector.upsert",
            record_id,
            project=index["project"],
            metadata={"index_id": index_id},
        )
        return self.get_vector(record_id) or {}

    def get_vector(self, record_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM production_vector_records WHERE id = ?", (record_id,)
            ).fetchone()
        return vector_record_row(row) if row else None

    def vector_search(
        self,
        index_id: str,
        *,
        query: str,
        namespace: str = "default",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        index = self.get_vector_index(index_id)
        if index is None:
            raise ValueError(f"Unknown vector index '{index_id}'.")
        query_vector = local_hash_embedding(query, dimensions=index["dimensions"])
        query_mag = vector_magnitude(query_vector)
        with self.store.session() as connection:
            rows = connection.execute(
                """
                SELECT * FROM production_vector_records
                WHERE index_id = ? AND namespace = ? AND tombstoned = 0
                """,
                (index_id, namespace),
            ).fetchall()
        scored = []
        for row in rows:
            item = vector_record_row(row)
            score = cosine_with_magnitude(
                query_vector, query_mag, item["vector"], item["magnitude"]
            )
            scored.append((score, item))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {**without_vector(item), "score": round(score, 6)}
            for score, item in scored[: max(1, min(limit, 100))]
        ]

    def semantic_memory_science(self, *, project: str = "default") -> dict[str, Any]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT memory_type, content, tags_json, confidence FROM semantic_memories WHERE project = ?",
                (project,),
            ).fetchall()
        type_counts = Counter(row["memory_type"] for row in rows)
        tag_counts: Counter[str] = Counter()
        lengths = []
        confidence = []
        for row in rows:
            tag_counts.update(json.loads(row["tags_json"]))
            lengths.append(len(row["content"]))
            confidence.append(float(row["confidence"]))
        result = {
            "project": project,
            "memory_count": len(rows),
            "type_distribution": dict(type_counts),
            "top_tags": tag_counts.most_common(20),
            "average_content_length": round(sum(lengths) / len(lengths), 3)
            if lengths
            else 0,
            "average_confidence": round(sum(confidence) / len(confidence), 4)
            if confidence
            else 0,
            "diversity_score": round(shannon(type_counts), 6),
            "recommendations": memory_recommendations(
                len(rows), type_counts, tag_counts
            ),
        }
        self._audit(
            "production.semantic.science",
            f"project:{project}",
            project=project,
            metadata=result,
        )
        return result

    def rerank_sources(
        self,
        *,
        query: str,
        candidates: list[dict[str, Any]],
        project: str = "default",
        limit: int = 10,
    ) -> dict[str, Any]:
        query_terms = terms(query)
        query_vector = local_hash_embedding(query, dimensions=64)
        ranked = []
        for index, candidate in enumerate(candidates):
            content = str(candidate.get("content") or candidate.get("text") or "")
            title = str(candidate.get("title") or candidate.get("id") or index)
            candidate_vector = local_hash_embedding(
                f"{title}\n{content}", dimensions=64
            )
            lexical = lexical_score(query_terms, f"{title} {content}")
            semantic = cosine(query_vector, candidate_vector)
            authority = float(candidate.get("authority", 0.5) or 0.5)
            recency = float(candidate.get("recency", 0.5) or 0.5)
            score = 0.45 * semantic + 0.30 * lexical + 0.15 * authority + 0.10 * recency
            ranked.append(
                {
                    **candidate,
                    "score": round(score, 6),
                    "ranker": "production-local-reranker-v1",
                }
            )
        ranked.sort(key=lambda item: float(item["score"]), reverse=True)
        result = {
            "project": project,
            "query": query,
            "results": ranked[: max(1, min(limit, 100))],
        }
        self._audit(
            "production.rag.rerank",
            f"query:{query[:80]}",
            project=project,
            metadata={"candidates": len(candidates)},
        )
        return result

    def analyze_media_production(self, asset_id: str) -> dict[str, Any]:
        media = MediaManager(self.store)
        asset = media.get_asset(asset_id)
        if asset is None:
            raise ValueError(f"Unknown media asset '{asset_id}'.")
        analyses = media.analyses(project=asset["project"], asset_id=asset_id, limit=1)
        latest = analyses[0] if analyses else media.analyze_asset(asset_id)
        findings = dict(latest["findings"])
        metadata = asset["metadata"]
        if metadata.get("ocr_text"):
            findings["ocr_text"] = str(metadata["ocr_text"])
            findings["ocr_provider"] = "local-metadata"
        if metadata.get("transcript"):
            findings["transcript"] = str(metadata["transcript"])
            findings["transcription_provider"] = "local-metadata"
        result = {
            "asset_id": asset_id,
            "project": asset["project"],
            "media_type": asset["media_type"],
            "findings": findings,
            "summary": latest["summary"],
            "privacy_boundary": "Production media analysis uses local metadata, local text extraction, and explicit user-provided transcripts/OCR.",
        }
        self._audit(
            "production.media.analyze",
            asset_id,
            project=asset["project"],
            metadata={"media_type": asset["media_type"]},
        )
        return result

    def register_connector_adapter(
        self,
        *,
        platform: str,
        mode: str = "local_fixture",
        endpoint_url: str = "",
        credentials_ref: str = "",
        enabled: bool = True,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        adapter_id = stable_id(
            "connector-adapter", platform, mode, endpoint_url or "local"
        )
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO production_connector_adapters (
                    id, platform, mode, endpoint_url, poll_interval_seconds,
                    credentials_ref, enabled, config_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM production_connector_adapters WHERE id = ?), ?), ?)
                """,
                (
                    adapter_id,
                    platform,
                    mode,
                    endpoint_url,
                    int((config or {}).get("poll_interval_seconds", 300)),
                    credentials_ref,
                    1 if enabled else 0,
                    json.dumps(config or {}, sort_keys=True),
                    adapter_id,
                    now,
                    now,
                ),
            )
        self._audit(
            "production.connector.adapter.upsert",
            adapter_id,
            metadata={"platform": platform, "mode": mode},
        )
        return self.connector_adapter(adapter_id) or {}

    def connector_adapter(self, adapter_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM production_connector_adapters WHERE id = ?",
                (adapter_id,),
            ).fetchone()
        return connector_adapter_row(row) if row else None

    def poll_connector(
        self,
        adapter_id: str,
        *,
        project: str = "default",
        allow_external: bool = False,
        owner: str = "",
    ) -> dict[str, Any]:
        adapter = self.connector_adapter(adapter_id)
        if adapter is None:
            raise ValueError(f"Unknown connector adapter '{adapter_id}'.")
        if not adapter["enabled"]:
            raise ProductionRuntimeError("Connector adapter is disabled.")
        if adapter["mode"] != "local_fixture" and not allow_external:
            raise ProductionRuntimeError(
                "Live connector polling requires allow_external=true."
            )
        if adapter["mode"] != "local_fixture":
            policy = self.evaluate_policy(
                scope="connector.poll",
                project=project,
                context={
                    "allow_external": allow_external is True,
                    "platform": adapter["platform"],
                },
            )
            if not policy["allowed"]:
                raise ProductionRuntimeError("Connector polling was denied by policy.")
        payload = adapter["config"].get("fixture_payload", {})
        run = CommunicationHub(self.store).sync_connector(
            adapter["platform"],
            project=project,
            owner=owner or space_owner(project),
            payload=payload if isinstance(payload, dict) else {},
            allow_external=allow_external,
        )
        poll_id = unique_id("connector-poll", adapter_id, project, utc_now())
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO production_connector_poll_runs (
                    id, adapter_id, project, status, imported_json, error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    poll_id,
                    adapter_id,
                    project,
                    "completed",
                    json.dumps(run, sort_keys=True),
                    "",
                    created_at,
                ),
            )
        self._audit(
            "production.connector.poll",
            adapter_id,
            project=project,
            metadata={"run_id": run["id"]},
        )
        return {
            "id": poll_id,
            "adapter_id": adapter_id,
            "project": project,
            "sync_run": run,
            "created_at": created_at,
        }

    def validate_oidc_jwks(
        self,
        *,
        token: str,
        jwks: dict[str, Any],
        issuer: str,
        audience: str,
        project: str = "security",
    ) -> dict[str, Any]:
        result = validate_jwt_with_jwks(token, jwks, issuer=issuer, audience=audience)
        self._audit(
            "production.oidc.jwks.validate",
            issuer,
            project=project,
            status="allowed" if result["valid"] else "denied",
            metadata={"valid": result["valid"]},
        )
        return result

    def encrypt_envelope(
        self,
        *,
        label: str,
        plaintext: str,
        passphrase: str,
        recipients: list[str],
        project: str = "default",
    ) -> dict[str, Any]:
        envelope_id = unique_id("crypto-envelope", project, label, utc_now())
        payload = encrypt_text(plaintext, passphrase)
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO production_crypto_envelopes (
                    id, project, label, recipients_json, envelope_json, provider, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    envelope_id,
                    project,
                    label,
                    json.dumps(recipients, sort_keys=True),
                    json.dumps(payload, sort_keys=True),
                    "aes-256-gcm+scrypt",
                    created_at,
                ),
            )
        self._audit(
            "production.crypto.encrypt",
            envelope_id,
            project=project,
            metadata={"recipients": recipients},
        )
        return self.crypto_envelope(envelope_id) or {}

    def decrypt_envelope(self, envelope_id: str, *, passphrase: str) -> dict[str, Any]:
        envelope = self.crypto_envelope(envelope_id)
        if envelope is None:
            raise ValueError(f"Unknown crypto envelope '{envelope_id}'.")
        plaintext = decrypt_text(envelope["envelope"], passphrase)
        migrated = envelope.get("provider") != "aes-256-gcm+scrypt"
        if migrated:
            replacement = encrypt_text(plaintext, passphrase)
            with self.store.session() as connection:
                connection.execute(
                    "UPDATE production_crypto_envelopes SET envelope_json = ?, provider = ? WHERE id = ?",
                    (
                        json.dumps(replacement, sort_keys=True),
                        "aes-256-gcm+scrypt",
                        envelope_id,
                    ),
                )
            envelope = self.crypto_envelope(envelope_id) or envelope
        self._audit(
            "production.crypto.decrypt",
            envelope_id,
            project=envelope["project"],
            metadata={"status": "allowed", "envelope_migrated": migrated},
        )
        return {**envelope, "plaintext": plaintext, "envelope_migrated": migrated}

    def crypto_envelope(self, envelope_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM production_crypto_envelopes WHERE id = ?", (envelope_id,)
            ).fetchone()
        return crypto_envelope_row(row) if row else None

    def register_hardware_key(
        self,
        *,
        name: str,
        public_key: str,
        project: str = "default",
        key_type: str = "webauthn",
        enclave_hint: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        key_id = stable_id("hardware-key", project, name, public_key)
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO production_hardware_keys (
                    id, project, name, key_type, public_key, enclave_hint, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key_id,
                    project,
                    name,
                    key_type,
                    public_key,
                    enclave_hint,
                    json.dumps(metadata or {}, sort_keys=True),
                    created_at,
                ),
            )
        self._audit(
            "production.hardware_key.register",
            key_id,
            project=project,
            metadata={"key_type": key_type},
        )
        return {
            "id": key_id,
            "project": project,
            "name": name,
            "key_type": key_type,
            "public_key": public_key,
            "enclave_hint": enclave_hint,
            "metadata": metadata or {},
            "created_at": created_at,
        }

    def run_desktop_automation(
        self,
        *,
        actions: list[dict[str, Any]],
        project: str = "default",
        allow_desktop: bool = False,
    ) -> dict[str, Any]:
        # ``project`` comes from the caller; it must not move the root elsewhere.
        desktop_root = safe_child_path(
            (self.store.data_dir / "desktop_automation").resolve(), project
        )
        desktop_root.mkdir(parents=True, exist_ok=True)
        result_actions = []
        for index, action in enumerate(actions, start=1):
            kind = str(action.get("action", "record"))
            if kind in {"record", "wait", "note"}:
                result_actions.append(
                    {
                        "index": index,
                        "action": kind,
                        "status": "completed",
                        "metadata": action,
                    }
                )
            elif kind == "write_file":
                target = safe_child_path(desktop_root, str(action.get("path", "")))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(str(action.get("content", "")), encoding="utf-8")
                result_actions.append(
                    {
                        "index": index,
                        "action": kind,
                        "status": "completed",
                        "path": str(target),
                    }
                )
            elif kind == "read_file":
                target = safe_child_path(desktop_root, str(action.get("path", "")))
                content = target.read_text(encoding="utf-8")
                result_actions.append(
                    {
                        "index": index,
                        "action": kind,
                        "status": "completed",
                        "path": str(target),
                        "content": content,
                    }
                )
            elif kind == "list_dir":
                target = safe_child_path(desktop_root, str(action.get("path", ".")))
                items = (
                    sorted(child.name for child in target.iterdir())
                    if target.exists() and target.is_dir()
                    else []
                )
                result_actions.append(
                    {
                        "index": index,
                        "action": kind,
                        "status": "completed",
                        "path": str(target),
                        "items": items,
                    }
                )
            elif not allow_desktop:
                result_actions.append(
                    {
                        "index": index,
                        "action": kind,
                        "status": "blocked",
                        "reason": "desktop approval required",
                    }
                )
            else:
                result_actions.append(
                    {
                        "index": index,
                        "action": kind,
                        "status": "approved_recorded",
                        "metadata": action,
                    }
                )
        return self._save_automation_run(
            project=project,
            runtime="desktop",
            actions=actions,
            result={
                "root": str(desktop_root),
                "actions": result_actions,
                "privacy_boundary": "Desktop automation executes only approved local file actions inside the OpenAgent data directory.",
            },
        )

    def run_browser_automation(
        self,
        *,
        actions: list[dict[str, Any]],
        project: str = "default",
        html: str = "",
    ) -> dict[str, Any]:
        document = BrowserDocument.parse(html)
        state = {
            "url": "",
            "title": document.title,
            "fields": dict(document.fields),
            "clicks": [],
            "forms": document.forms,
            "links": document.links,
            "text": document.text,
        }
        outputs = []
        for index, action in enumerate(actions, start=1):
            kind = str(action.get("action", "inspect"))
            if kind == "open":
                state["url"] = str(action.get("url", ""))
            elif kind == "fill":
                selector = str(action.get("selector", ""))
                value = str(action.get("value", ""))
                field_key = resolve_field_selector(selector, state["fields"])
                state["fields"][field_key] = value
                outputs.append(
                    {
                        "index": index,
                        "action": kind,
                        "selector": selector,
                        "field": field_key,
                        "value": value,
                        "status": "completed",
                    }
                )
            elif kind == "click":
                state["clicks"].append(str(action.get("selector", "")))
            elif kind == "extract_title":
                outputs.append({"title": state["title"]})
            elif kind == "extract_text":
                outputs.append({"text": state["text"]})
            elif kind == "assert_text":
                expected = str(action.get("text", ""))
                if expected not in state["text"] and expected not in json.dumps(
                    state["fields"], sort_keys=True
                ):
                    outputs.append(
                        {
                            "index": index,
                            "action": kind,
                            "status": "failed",
                            "expected": expected,
                        }
                    )
                    continue
            else:
                outputs.append(
                    {
                        "index": index,
                        "action": kind,
                        "status": "failed",
                        "reason": "unknown action",
                    }
                )
                continue
            if not (kind == "fill" and outputs and outputs[-1].get("index") == index):
                outputs.append({"index": index, "action": kind, "status": "completed"})
        filled_html = render_filled_html(html, state["fields"])
        return self._save_automation_run(
            project=project,
            runtime="browser",
            actions=actions,
            result={
                "state": state,
                "outputs": outputs,
                "filled_html": filled_html,
                "privacy_boundary": "Browser automation parses and mutates caller-provided local HTML; no browser or network is opened.",
            },
        )

    def package_app(
        self,
        *,
        app_type: str,
        platform: str,
        project: str = "default",
        manifest: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if app_type not in {"desktop", "mobile", "pwa"}:
            raise ValueError("app_type must be desktop, mobile, or pwa.")
        package_id = unique_id("app-package", project, app_type, platform, utc_now())
        entrypoint = (
            "openagent-desktop"
            if app_type == "desktop"
            else "python -m openagent --port 8765"
        )
        manifest = {
            **(manifest or {}),
            "name": "OpenAgent",
            "app_type": app_type,
            "platform": platform,
            "entrypoint": entrypoint,
            "offline_capable": True,
            "browser_required": app_type != "desktop",
            "privacy_boundary": "Package manifest keeps OpenAgent self-hosted and local-first.",
        }
        package_path = self.package_root / package_id
        package_path.mkdir(parents=True, exist_ok=True)
        write_app_package_files(package_path, manifest)
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO production_app_packages (
                    id, project, app_type, platform, manifest_json, package_path, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    package_id,
                    project,
                    app_type,
                    platform,
                    json.dumps(manifest, sort_keys=True),
                    storable_path(self.store.data_dir, package_path),
                    "packaged",
                    created_at,
                ),
            )
        self._audit(
            "production.app.package",
            package_id,
            project=project,
            metadata={"app_type": app_type, "platform": platform},
        )
        return self.app_package(package_id) or {}

    def app_package(self, package_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM production_app_packages WHERE id = ?", (package_id,)
            ).fetchone()
        if not row:
            return None
        package = app_package_row(row)
        package["package_path"] = self._package_path(row["package_path"])
        return package

    def publish_agent_package(
        self,
        *,
        name: str,
        version: str,
        manifest: dict[str, Any],
        project: str = "default",
        author: str = "",
    ) -> dict[str, Any]:
        package_id = stable_id("agent-package", project, name, version, author)
        legacy_id = stable_id("agent-package", name, version, author)
        signature = self._manifest_signature(manifest)
        created_at = utc_now()
        with self.store.session() as connection:
            # A pre-project-id row of this same project is superseded; other projects' rows are untouched.
            connection.execute(
                "DELETE FROM production_agent_marketplace WHERE id = ? AND project = ?",
                (legacy_id, project),
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO production_agent_marketplace (
                    id, project, name, version, author, manifest_json, signature, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    package_id,
                    project,
                    name,
                    version,
                    author,
                    json.dumps(manifest, sort_keys=True),
                    signature,
                    "available",
                    created_at,
                ),
            )
        self._audit(
            "production.agent_marketplace.publish",
            package_id,
            project=project,
            metadata={"name": name, "version": version},
        )
        return self.agent_package(package_id) or {}

    def _manifest_signature(
        self, manifest: dict[str, Any], *, legacy: bool = False
    ) -> str:
        """HMAC-SHA256 of the manifest: a LOCAL INTEGRITY check, not authorship.

        The key is a per-install secret (``install_key``), so a stored manifest
        that was edited without this install's key no longer verifies. It proves
        the manifest is unchanged since this install signed it; it says nothing
        about who wrote the package and cannot be checked by anyone else.
        ``legacy`` computes the old signature made with a constant public key,
        which only guards against accidental corruption.
        """
        key = (
            LEGACY_PACKAGE_KEY
            if legacy
            else install_key(self.store.data_dir, "agent-package-signature")
        )
        return hmac.new(
            key, json.dumps(manifest, sort_keys=True).encode("utf-8"), hashlib.sha256
        ).hexdigest()

    def _signature_status(self, package: dict[str, Any]) -> str:
        """``valid`` (this install's key), ``legacy`` (old constant key, re-signed on next save) or ``invalid``."""
        stored = str(package.get("signature", ""))
        if hmac.compare_digest(stored, self._manifest_signature(package["manifest"])):
            return "valid"
        if hmac.compare_digest(
            stored, self._manifest_signature(package["manifest"], legacy=True)
        ):
            return "legacy"
        return "invalid"

    def agent_package(self, package_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM production_agent_marketplace WHERE id = ?", (package_id,)
            ).fetchone()
        if not row:
            return None
        package = agent_package_row(row)
        package["signature_status"] = self._signature_status(package)
        package["signature_legacy"] = package["signature_status"] == "legacy"
        return package

    def plan_gpu_management(
        self,
        *,
        model_id: str,
        project: str = "default",
        target_tokens_per_second: float = 20.0,
    ) -> dict[str, Any]:
        local_ai = LocalAIInfrastructure(self.store, self.gateway)
        hardware = local_ai.detect_hardware()
        adapters = local_ai.adapters()
        available = [adapter for adapter in adapters if adapter["available"]]
        plan = {
            "model_id": model_id,
            "target_tokens_per_second": target_tokens_per_second,
            "hardware": hardware,
            "selected_adapter": available[0]["id"] if available else "cpu",
            "fallback_adapter": "cpu",
            "privacy_boundary": "GPU planning uses local hardware detection only.",
        }
        profile_id = unique_id("gpu-plan", project, model_id, utc_now())
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                "INSERT INTO production_gpu_profiles (id, project, profile_json, plan_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    profile_id,
                    project,
                    json.dumps(hardware, sort_keys=True),
                    json.dumps(plan, sort_keys=True),
                    created_at,
                ),
            )
        self._audit(
            "production.gpu.plan",
            profile_id,
            project=project,
            metadata={"model_id": model_id},
        )
        return {
            "id": profile_id,
            "project": project,
            "plan": plan,
            "created_at": created_at,
        }

    @staticmethod
    def _table_exists(connection: Any, table: str) -> bool:
        return (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            ).fetchone()
            is not None
        )

    def _base_model_names(self) -> set[str]:
        try:
            return {
                str(item.get("model", ""))
                for item in self.gateway.discover_models()
                if item.get("model")
            }
        except Exception:
            return set()

    def create_finetune_job(
        self,
        *,
        model_id: str,
        dataset_ref: str,
        project: str = "default",
        job_type: str = "lora",
        hyperparameters: dict[str, Any] | None = None,
        require_owned_refs: bool = False,
    ) -> dict[str, Any]:
        if require_owned_refs:
            # Where accounts exist the dataset must be this space's own, and the model
            # must be an installation-wide base model or this space's own adapter or
            # fine-tune job. A foreign adapter id and an unknown id read identically.
            with self.store.session() as connection:
                dataset_ok = connection.execute(
                    "SELECT 1 FROM finetune_datasets WHERE id = ? AND project = ?",
                    (dataset_ref, project),
                ).fetchone()
                own_model = any(
                    connection.execute(
                        f"SELECT 1 FROM {table} WHERE id = ? AND project = ?",
                        (model_id, project),
                    ).fetchone()
                    for table in (
                        "lora_adapters",
                        "finetune_jobs",
                        "production_finetune_jobs",
                    )
                )
                foreign_model = not own_model and any(
                    connection.execute(
                        f"SELECT 1 FROM {table} WHERE id = ?", (model_id,)
                    ).fetchone()
                    for table in (
                        "lora_adapters",
                        "finetune_jobs",
                        "production_finetune_jobs",
                    )
                )
                registered = (
                    connection.execute(
                        "SELECT 1 FROM local_models WHERE id = ? OR name = ?",
                        (model_id, model_id),
                    ).fetchone()
                    if self._table_exists(connection, "local_models")
                    else None
                )
            if not dataset_ok:
                raise ValueError(f"Unknown dataset '{dataset_ref}'.")
            if foreign_model or not (
                own_model or registered or model_id in self._base_model_names()
            ):
                raise ValueError(f"Unknown model '{model_id}'.")
        job_id = unique_id(
            "finetune", project, model_id, dataset_ref, job_type, utc_now()
        )
        artifact = {
            "adapter_type": job_type,
            "status": "planned",
            "output_dir": str(self.package_root / f"{job_id}-adapter"),
            "privacy_boundary": "Fine-tuning job metadata is local; training executes only when a local trainer is attached.",
        }
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO production_finetune_jobs (
                    id, project, model_id, job_type, dataset_ref, hyperparameters_json,
                    status, artifact_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    project,
                    model_id,
                    job_type,
                    dataset_ref,
                    json.dumps(hyperparameters or {}, sort_keys=True),
                    "planned",
                    json.dumps(artifact, sort_keys=True),
                    now,
                    now,
                ),
            )
        self._audit(
            "production.finetune.create",
            job_id,
            project=project,
            metadata={"model_id": model_id, "job_type": job_type},
        )
        return self.finetune_job(job_id) or {}

    def finetune_job(self, job_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM production_finetune_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return finetune_job_row(row) if row else None

    def create_proactive_job(
        self,
        *,
        name: str,
        query: str,
        project: str = "default",
        cadence_seconds: int = 3600,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if type(cadence_seconds) is not int or cadence_seconds <= 0:
            raise ValueError("cadence_seconds must be positive.")
        job_id = stable_id("proactive-job", project, name)
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO production_proactive_jobs (
                    id, project, name, query, cadence_seconds, enabled, last_run_at,
                    metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, COALESCE((SELECT last_run_at FROM production_proactive_jobs WHERE id = ?), ''), ?, COALESCE((SELECT created_at FROM production_proactive_jobs WHERE id = ?), ?), ?)
                """,
                (
                    job_id,
                    project,
                    name,
                    query,
                    int(cadence_seconds),
                    1,
                    job_id,
                    json.dumps(metadata or {}, sort_keys=True),
                    job_id,
                    now,
                    now,
                ),
            )
        self._audit(
            "production.proactive.upsert",
            job_id,
            project=project,
            metadata={"query": query},
        )
        return self.proactive_job(job_id) or {}

    def proactive_job(self, job_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM production_proactive_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return proactive_job_row(row) if row else None

    def run_proactive_job(self, job_id: str) -> dict[str, Any]:
        job = self.proactive_job(job_id)
        if job is None:
            raise ValueError(f"Unknown proactive job '{job_id}'.")
        events = self.store.search_events(
            job["query"], project=job["project"], limit=10
        )
        insight = {
            "query": job["query"],
            "matched_events": len(events),
            "top_titles": [event["title"] for event in events[:5]],
            "recommendation": "Review matched local context and update goals if needed.",
        }
        run_id = unique_id("proactive-run", job_id, utc_now())
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                "INSERT INTO production_proactive_runs (id, job_id, project, insight_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    run_id,
                    job_id,
                    job["project"],
                    json.dumps(insight, sort_keys=True),
                    created_at,
                ),
            )
            connection.execute(
                "UPDATE production_proactive_jobs SET last_run_at = ?, updated_at = ? WHERE id = ?",
                (created_at, created_at, job_id),
            )
        self.store.add_event(
            ContextEvent(
                title=f"Proactive insight: {job['name']}",
                content=json.dumps(insight, sort_keys=True),
                type="proactive_insight",
                source="production-runtime",
                project=job["project"],
                metadata={"job_id": job_id, "run_id": run_id},
            )
        )
        self._audit(
            "production.proactive.run",
            run_id,
            project=job["project"],
            metadata={"job_id": job_id},
        )
        return {
            "id": run_id,
            "job_id": job_id,
            "project": job["project"],
            "insight": insight,
            "created_at": created_at,
        }

    def aggregate_federated_round(
        self,
        *,
        objective: str,
        updates: list[dict[str, float]],
        project: str = "default",
    ) -> dict[str, Any]:
        if not updates:
            raise ValueError("At least one federated update is required.")
        if any(not isinstance(update, dict) for update in updates):
            raise ValueError("Federated updates must be objects of numeric values.")
        normalized_updates: list[dict[str, float]] = []
        for update in updates:
            normalized: dict[str, float] = {}
            for key, value in update.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("Federated update keys must be non-empty strings.")
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("Federated update values must be finite numbers.")
                try:
                    numeric = float(value)
                except (OverflowError, ValueError) as exc:
                    raise ValueError(
                        "Federated update values must be finite numbers."
                    ) from exc
                if not math.isfinite(numeric):
                    raise ValueError("Federated update values must be finite numbers.")
                normalized[key] = numeric
            normalized_updates.append(normalized)
        keys = sorted({key for update in normalized_updates for key in update})
        aggregate: dict[str, float] = {}
        for key in keys:
            mean = 0.0
            for position, update in enumerate(normalized_updates, start=1):
                mean = (
                    mean * ((position - 1) / position) + update.get(key, 0.0) / position
                )
            if not math.isfinite(mean):
                raise ValueError("Federated aggregate must remain finite.")
            aggregate[key] = round(mean, 8)
        privacy = {
            "raw_updates_stored": False,
            "secure_aggregation": "local-average",
            "participant_count": len(normalized_updates),
        }
        round_id = unique_id("federated-round", project, objective, utc_now())
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO production_federated_rounds (
                    id, project, objective, participant_count, aggregate_json, privacy_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    round_id,
                    project,
                    objective,
                    len(normalized_updates),
                    json.dumps(aggregate, sort_keys=True),
                    json.dumps(privacy, sort_keys=True),
                    created_at,
                ),
            )
        self._audit(
            "production.federated.aggregate",
            round_id,
            project=project,
            metadata={"participant_count": len(normalized_updates)},
        )
        return {
            "id": round_id,
            "project": project,
            "objective": objective,
            "aggregate": aggregate,
            "privacy": privacy,
            "created_at": created_at,
        }

    def register_sync_device(
        self,
        *,
        name: str,
        public_key: str,
        project: str = "default",
        trust_level: str = "trusted",
    ) -> dict[str, Any]:
        device_id = stable_id("sync-device", project, name, public_key)
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO production_sync_devices (id, project, name, public_key, trust_level, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (device_id, project, name, public_key, trust_level, created_at),
            )
        self._audit(
            "production.sync.device.register",
            device_id,
            project=project,
            metadata={"name": name},
        )
        return {
            "id": device_id,
            "project": project,
            "name": name,
            "public_key": public_key,
            "trust_level": trust_level,
            "created_at": created_at,
        }

    def create_sync_bundle(
        self,
        *,
        from_device_id: str,
        to_device_id: str,
        data: dict[str, Any],
        passphrase: str,
        project: str = "default",
    ) -> dict[str, Any]:
        with self.store.session() as connection:
            for device_id in (from_device_id, to_device_id):
                if (
                    connection.execute(
                        "SELECT 1 FROM production_sync_devices WHERE id = ? AND project = ?",
                        (device_id, project),
                    ).fetchone()
                    is None
                ):
                    raise ValueError("Unknown sync device.")
        envelope = self.encrypt_envelope(
            label=f"sync:{from_device_id}:{to_device_id}",
            plaintext=json.dumps(data, sort_keys=True),
            passphrase=passphrase,
            recipients=[to_device_id],
            project=project,
        )
        bundle_id = stable_id(
            "sync-bundle", project, from_device_id, to_device_id, envelope["id"]
        )
        manifest = {
            "tables": sorted(data.keys()),
            "encrypted": True,
            "privacy_boundary": "Sync bundles are encrypted before transport and stored locally.",
        }
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO production_sync_bundles (
                    id, project, from_device_id, to_device_id, envelope_id, status, manifest_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bundle_id,
                    project,
                    from_device_id,
                    to_device_id,
                    envelope["id"],
                    "created",
                    json.dumps(manifest, sort_keys=True),
                    created_at,
                ),
            )
        self._audit(
            "production.sync.bundle.create",
            bundle_id,
            project=project,
            metadata={"to_device_id": to_device_id},
        )
        return {
            "id": bundle_id,
            "project": project,
            "from_device_id": from_device_id,
            "to_device_id": to_device_id,
            "envelope_id": envelope["id"],
            "manifest": manifest,
            "status": "created",
            "created_at": created_at,
        }

    def publish_sdk_package(
        self,
        *,
        language: str,
        version: str,
        project: str = "default",
    ) -> dict[str, Any]:
        developer = DeveloperPlatform(self.store)
        artifacts = developer.generate_sdk(language=language)
        package_id = stable_id("sdk-package", project, language, version)
        artifact = {
            "language": language,
            "version": version,
            "files": artifacts["files"],
            "publish_mode": "local-artifact",
            "privacy_boundary": "SDK package publishing writes a local artifact manifest only.",
        }
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO production_sdk_packages (id, project, language, version, artifact_json, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    package_id,
                    project,
                    language,
                    version,
                    json.dumps(artifact, sort_keys=True),
                    "published-local",
                    created_at,
                ),
            )
        self._audit(
            "production.sdk.publish",
            package_id,
            project=project,
            metadata={"language": language, "version": version},
        )
        return {
            "id": package_id,
            "project": project,
            "language": language,
            "version": version,
            "artifact": artifact,
            "status": "published-local",
            "created_at": created_at,
        }

    def create_sandbox_profile(
        self,
        *,
        owner: str,
        name: str,
        permissions: list[str] | None = None,
        network_allowed: bool = False,
        shared: bool = False,
    ) -> dict[str, Any]:
        return SecurityPrivacyManager(self.store).create_sandbox_profile(
            name=name,
            permissions=permissions,
            network_allowed=network_allowed,
            owner=owner,
            shared=shared,
        )

    def sandbox_profiles_for(
        self, owner: str, *, include_local: bool = False
    ) -> list[dict[str, Any]]:
        return SecurityPrivacyManager(self.store).sandbox_profiles(
            owner=owner or None, include_local=include_local
        )

    def run_sandboxed_plugin(
        self,
        *,
        plugin_id: str,
        profile_id: str,
        input: dict[str, Any],
        project: str = "default",
        owner: str = "",
        include_local: bool = False,
    ) -> dict[str, Any]:
        security = SecurityPrivacyManager(self.store)
        # With an enforced account (*owner*) only its own, shared and built-in
        # profiles resolve; foreign and unknown ids raise the identical error.
        evaluation = security.evaluate_sandbox_request(
            profile_id=profile_id,
            owner=owner or None,
            include_local=include_local,
            permissions=[str(item) for item in input.get("permissions", [])]
            if isinstance(input.get("permissions"), list)
            else [],
            network=bool(input.get("network", False)),
        )
        status = "completed" if evaluation["allowed"] else "blocked"
        output = {"echo": input, "sandbox": evaluation}
        run_id = unique_id("sandbox-run", project, plugin_id, profile_id, utc_now())
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                "INSERT INTO production_sandbox_runs (id, project, plugin_id, profile_id, status, result_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    project,
                    plugin_id,
                    profile_id,
                    status,
                    json.dumps(output, sort_keys=True),
                    created_at,
                ),
            )
        self._audit(
            "production.plugin.sandbox.run",
            run_id,
            project=project,
            status=status,
            metadata={"plugin_id": plugin_id},
        )
        return {
            "id": run_id,
            "project": project,
            "plugin_id": plugin_id,
            "profile_id": profile_id,
            "status": status,
            "result": output,
            "created_at": created_at,
        }

    def _run_job_payload(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = job["payload"]
        if job["kind"] == "connector.poll":
            return self.poll_connector(
                str(payload["adapter_id"]),
                project=job["project"],
                allow_external=bool(payload.get("allow_external", False)),
            )
        if job["kind"] == "webhook.retry":
            return DeveloperPlatform(self.store).dispatch_webhook(
                event=str(payload.get("event", "")),
                payload=payload.get("payload")
                if isinstance(payload.get("payload"), dict)
                else {},
                allow_network=bool(payload.get("allow_network", False)),
            )
        if job["kind"] == "proactive.run":
            stored = self.proactive_job(str(payload["job_id"]))
            if stored is not None and stored["project"] != job["project"]:
                raise ValueError("Unknown proactive job.")
            return self.run_proactive_job(str(payload["job_id"]))
        if job["kind"] in {"noop", "desktop.check"}:
            return {"status": "completed", "payload": payload}
        raise ValueError(f"Unsupported production job kind: {job['kind']}")

    def _save_automation_run(
        self,
        *,
        project: str,
        runtime: str,
        actions: list[dict[str, Any]],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        run_id = unique_id(
            "automation-run",
            project,
            runtime,
            json.dumps(actions, sort_keys=True),
            utc_now(),
        )
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO production_automation_runs (
                    id, project, runtime, status, actions_json, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    project,
                    runtime,
                    "completed",
                    json.dumps(actions, sort_keys=True),
                    json.dumps(result, sort_keys=True),
                    created_at,
                ),
            )
        self._audit(
            "production.automation.run",
            run_id,
            project=project,
            metadata={"runtime": runtime, "action_count": len(actions)},
        )
        return {
            "id": run_id,
            "project": project,
            "runtime": runtime,
            "status": "completed",
            "actions": actions,
            "result": result,
            "created_at": created_at,
        }

    def _audit(
        self,
        action: str,
        resource: str,
        *,
        project: str = "default",
        status: str = "allowed",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.store.add_audit_event(
            AuditEvent(
                actor="production-runtime",
                action=action,
                resource=resource,
                project=project,
                status=status,
                metadata=metadata or {},
            )
        )


# Job kinds with outbound or installation-wide effects (webhooks and connectors are installation records).
PRIVILEGED_JOB_KINDS = frozenset({"webhook.retry", "connector.poll"})


def space_owner(project: str) -> str:
    """Account that owns an account-space project key ('' / local in single-user mode)."""
    _, separator, owner = str(project).rpartition(ACCOUNT_SPACE_SEPARATOR)
    return owner if separator and owner else "local"


def merkle(hashes: list[str]) -> str:
    if not hashes:
        return "0" * 64
    layer = list(
        hashes
    )  # never pad the caller's list: its length is the anchored event count
    while len(layer) > 1:
        if len(layer) % 2:
            layer.append(layer[-1])
        layer = [
            sha256(layer[index] + layer[index + 1]) for index in range(0, len(layer), 2)
        ]
    return layer[0]


def vector_magnitude(vector: list[float]) -> float:
    return math.hypot(*vector)


def cosine(left: list[float], right: list[float]) -> float:
    return cosine_with_magnitude(
        left, vector_magnitude(left), right, vector_magnitude(right)
    )


def cosine_with_magnitude(
    left: list[float], left_mag: float, right: list[float], right_mag: float
) -> float:
    if (
        not left
        or not right
        or len(left) != len(right)
        or not left_mag
        or not right_mag
    ):
        return 0.0
    return sum((a / left_mag) * (b / right_mag) for a, b in zip(left, right))


def terms(text: str) -> list[str]:
    return [part.lower() for part in text.replace("\n", " ").split() if len(part) > 2]


def lexical_score(query_terms: list[str], text: str) -> float:
    if not query_terms:
        return 0.0
    counts = Counter(terms(text))
    hits = sum(counts.get(term, 0) for term in query_terms)
    return min(1.0, hits / len(query_terms))


def shannon(counter: Counter[str]) -> float:
    total = sum(counter.values())
    if not total:
        return 0.0
    return -sum(
        (count / total) * math.log(count / total, 2) for count in counter.values()
    )


def memory_recommendations(
    count: int, type_counts: Counter[str], tag_counts: Counter[str]
) -> list[str]:
    recommendations = []
    if count < 5:
        recommendations.append(
            "Add more typed memories before relying on long-horizon predictions."
        )
    if "preference" not in type_counts:
        recommendations.append("Capture explicit user preferences.")
    if not tag_counts:
        recommendations.append("Add tags to improve retrieval and consolidation.")
    return recommendations or [
        "Memory profile has enough local structure for current foundation workflows."
    ]


def safe_child_path(root: Path, relative: str) -> Path:
    relative = relative.strip().replace("\\", "/")
    if not relative or relative == ".":
        candidate = root
    else:
        candidate = (root / relative).resolve()
    if not is_within(candidate, root):
        raise ValueError(
            "Desktop automation path escaped the OpenAgent data directory."
        )
    return candidate
