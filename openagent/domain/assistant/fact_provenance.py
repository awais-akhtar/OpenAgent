"""Fact provenance service for tracking sources and retractions."""

from __future__ import annotations

from typing import Any

from openagent.infrastructure.persistence.models import stable_id, unique_id, utc_now
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.sql import like_escape


class FactProvenanceService:
    """Manages fact provenance tracking with sources and retractions."""

    def __init__(self, store: OpenAgentStore) -> None:
        self.store = store

    def record_fact(
        self,
        *,
        fact: str,
        project: str,
        fact_type: str = "statement",
        confidence: float = 1.0,
        sources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Record a fact with provenance sources.

        Args:
            fact: The fact statement to record
            project: Project ID for scoping
            fact_type: Type of fact (statement, observation, inference, etc)
            confidence: Confidence score 0.0-1.0
            sources: List of source references {source_type, source_reference, confidence}

        Returns:
            Recorded fact record with ID
        """
        if not fact or not fact.strip():
            raise ValueError("Fact cannot be empty.")
        if not project or not project.strip():
            raise ValueError("Project is required.")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0.0 and 1.0.")

        fact = fact.strip()
        normalized_sources: list[dict[str, Any]] = []
        for source in sources or []:
            if not isinstance(source, dict):
                continue
            source_type = str(source.get("source_type", "")).strip()
            source_ref = str(source.get("source_reference", "")).strip()
            try:
                source_confidence = float(source.get("confidence", 1.0))
            except (TypeError, ValueError):
                continue
            if source_type and source_ref and 0.0 <= source_confidence <= 1.0:
                normalized_sources.append(
                    {
                        "source_type": source_type,
                        "source_reference": source_ref,
                        "confidence": source_confidence,
                    }
                )

        # A profile-field association needs a separate stable identity from an
        # otherwise identical fact attached to another field. Ordinary facts
        # retain their historical project+text identity.
        field_refs = sorted(
            {
                item["source_reference"]
                for item in normalized_sources
                if item["source_type"] == "personal_context_profile_field"
            }
        )
        fact_id = stable_id("fact", project, fact, *field_refs)
        now = utc_now()

        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO fact_provenance (
                    id, project, fact, fact_type, confidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    fact_type = excluded.fact_type,
                    confidence = excluded.confidence
                """,
                (fact_id, project, fact, fact_type, confidence, now),
            )

            # Keep already recorded source lineage when the same fact is
            # submitted again; update confidence for a repeated source only.
            for source in normalized_sources:
                source_id = stable_id(
                    "source", fact_id, source["source_type"], source["source_reference"]
                )
                connection.execute(
                    """
                    INSERT INTO fact_sources (
                        id, fact_id, source_type, source_reference, confidence, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET confidence = excluded.confidence
                    """,
                    (
                        source_id,
                        fact_id,
                        source["source_type"],
                        source["source_reference"],
                        source["confidence"],
                        now,
                    ),
                )

        return self.get_fact(fact_id, project=project) or {}

    def get_fact(
        self, fact_id: str, project: str | None = None
    ) -> dict[str, Any] | None:
        """Get a fact with its sources and retraction status."""
        query = "SELECT * FROM fact_provenance WHERE id = ?"
        params: tuple[Any, ...] = (fact_id,)
        if project is not None:
            query += " AND project = ?"
            params = (fact_id, project)

        with self.store.session() as connection:
            row = connection.execute(query, params).fetchone()
            if not row:
                return None

            fact = dict(row)
            # Get sources
            sources = connection.execute(
                """
                SELECT id, source_type, source_reference, confidence, created_at
                FROM fact_sources WHERE fact_id = ? ORDER BY created_at ASC
                """,
                (fact_id,),
            ).fetchall()
            fact["sources"] = [dict(s) for s in sources]

            # Get retractions
            retractions = connection.execute(
                """
                SELECT id, retracted_by, reason, evidence, restored_at, created_at
                FROM fact_retractions WHERE fact_id = ? ORDER BY created_at DESC
                """,
                (fact_id,),
            ).fetchall()
            fact["retractions"] = [dict(r) for r in retractions]

        return fact

    def list_facts(
        self, project: str, limit: int = 100, active_only: bool = True
    ) -> list[dict[str, Any]]:
        """List facts for a project."""
        limit = max(1, min(limit, 500))
        query = "SELECT * FROM fact_provenance WHERE project = ?"
        if active_only:
            query += " AND retracted_at = ''"
        query += " ORDER BY created_at DESC LIMIT ?"

        with self.store.session() as connection:
            rows = connection.execute(query, (project, limit)).fetchall()

        facts = []
        for row in rows:
            fact = dict(row)
            with self.store.session() as connection:
                sources = connection.execute(
                    "SELECT source_type, source_reference, confidence FROM fact_sources WHERE fact_id = ?",
                    (fact["id"],),
                ).fetchall()
                fact["sources"] = [dict(s) for s in sources]
            facts.append(fact)

        return facts

    def retract_fact(
        self,
        fact_id: str,
        project: str,
        *,
        retracted_by: str,
        reason: str,
        evidence: str = "",
    ) -> dict[str, Any]:
        """Retract a fact with reasoning."""
        if not reason or not reason.strip():
            raise ValueError("Retraction reason is required.")
        if not project or not project.strip():
            raise ValueError("Project is required.")

        fact = self.get_fact(fact_id, project=project)
        if not fact:
            raise ValueError(f"Fact {fact_id} not found.")
        if fact.get("retracted_at"):
            raise ValueError(f"Fact {fact_id} is already retracted.")

        now = utc_now()
        # utc_now() has one-second resolution, so retract/restore/retract inside
        # one second would reuse a deterministic id and fail on the primary key.
        retraction_id = unique_id("retraction", fact_id)

        with self.store.session() as connection:
            # Update fact with retraction timestamp
            changed = connection.execute(
                """
                UPDATE fact_provenance SET retracted_at = ?, retraction_reason = ?
                WHERE id = ? AND project = ? AND retracted_at = ''
                """,
                (now, reason.strip(), fact_id, project),
            ).rowcount
            if not changed:
                raise ValueError(f"Fact {fact_id} is already retracted.")

            # Record retraction details
            connection.execute(
                """
                INSERT INTO fact_retractions (
                    id, fact_id, retracted_by, reason, evidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    retraction_id,
                    fact_id,
                    retracted_by,
                    reason.strip(),
                    evidence.strip(),
                    now,
                ),
            )

        return self.get_fact(fact_id, project=project) or {}

    def restore_fact(self, fact_id: str, project: str) -> dict[str, Any]:
        """Restore a retracted fact."""
        if not project or not project.strip():
            raise ValueError("Project is required.")
        fact = self.get_fact(fact_id, project=project)
        if not fact:
            raise ValueError(f"Fact {fact_id} not found.")
        if not fact.get("retracted_at"):
            raise ValueError(f"Fact {fact_id} is not retracted.")

        now = utc_now()

        with self.store.session() as connection:
            # Clear retraction on fact
            changed = connection.execute(
                """
                UPDATE fact_provenance SET retracted_at = '', retraction_reason = ''
                WHERE id = ? AND project = ? AND retracted_at != ''
                """,
                (fact_id, project),
            ).rowcount
            if not changed:
                raise ValueError(f"Fact {fact_id} is not retracted.")

            # Mark restoration in retractions
            connection.execute(
                """
                UPDATE fact_retractions SET restored_at = ?
                WHERE id = (
                    SELECT id FROM fact_retractions
                    WHERE fact_id = ? AND restored_at = ''
                    ORDER BY created_at DESC, id DESC LIMIT 1
                )
                """,
                (now, fact_id),
            )

        return self.get_fact(fact_id, project=project) or {}

    def search_facts(
        self, project: str, query: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Search facts by content."""
        query = query.strip()
        if not query:
            return self.list_facts(project, limit=limit)

        limit = max(1, min(limit, 200))
        search_term = f"%{like_escape(query, escape=chr(92), lowercase=True)}%"

        with self.store.session() as connection:
            rows = connection.execute(
                """
                SELECT * FROM fact_provenance
                WHERE project = ? AND lower(fact) LIKE ? ESCAPE '\\'
                ORDER BY created_at DESC LIMIT ?
                """,
                (project, search_term, limit),
            ).fetchall()

        return [dict(row) for row in rows]

    def get_fact_statistics(self, project: str) -> dict[str, Any]:
        """Get provenance statistics for a project."""
        with self.store.session() as connection:
            total = connection.execute(
                "SELECT COUNT(*) as count FROM fact_provenance WHERE project = ?",
                (project,),
            ).fetchone()["count"]

            active = connection.execute(
                "SELECT COUNT(*) as count FROM fact_provenance WHERE project = ? AND retracted_at = ''",
                (project,),
            ).fetchone()["count"]

            retracted = total - active

            total_sources = connection.execute(
                """
                SELECT COUNT(*) as count FROM fact_sources
                WHERE fact_id IN (SELECT id FROM fact_provenance WHERE project = ?)
                """,
                (project,),
            ).fetchone()["count"]

            total_retractions = connection.execute(
                """
                SELECT COUNT(*) as count FROM fact_retractions
                WHERE fact_id IN (SELECT id FROM fact_provenance WHERE project = ?)
                """,
                (project,),
            ).fetchone()["count"]

        return {
            "total_facts": total,
            "active_facts": active,
            "retracted_facts": retracted,
            "total_sources": total_sources,
            "total_retractions": total_retractions,
        }
