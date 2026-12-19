"""Stage 11 semantic memory, vector, rerank, and graph analytics runtime."""

from __future__ import annotations

from collections import Counter
import heapq
import math
import json
import sqlite3
from typing import Any
from uuid import uuid4

from openagent.domain.assistant.context import STOPWORDS, TOKEN_RE
from openagent.domain.knowledge.embeddings import cosine_similarity as cosine
from openagent.model_gateway import local_hash_embedding
from openagent.infrastructure.persistence.models import (
    AuditEvent,
    ContextEvent,
    sha256,
    stable_id,
    utc_now,
    without_vector,
)
from openagent.infrastructure.persistence.retention import keep_newest
from openagent.infrastructure.persistence.storage import OpenAgentStore


MAX_RERANK_RUNS_PER_PROJECT = 2000
MAX_GRAPH_SNAPSHOTS_PER_PROJECT = 50


class SemanticMemoryManager:
    """Local semantic memory and vector retrieval without external services."""

    def __init__(self, store: OpenAgentStore):
        self.store = store
        self.initialize()

    def initialize(self) -> None:
        self.store.initialize()

    def add_memory(
        self,
        *,
        title: str,
        content: str,
        project: str = "default",
        memory_type: str = "semantic",
        profile_id: str = "",
        tags: list[str] | None = None,
        source: str = "manual",
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        title = title.strip() or "Untitled memory"
        content = content.strip()
        if not content:
            raise ValueError("Memory content is required.")
        project = project.strip() or "default"
        normalized_tags = sorted(
            {tag.strip().lower() for tag in tags or [] if tag.strip()}
        )
        now = utc_now()
        memory_id = uuid4().hex
        vector = local_hash_embedding(f"{title}\n{content}", dimensions=64)
        record = {
            "id": memory_id,
            "project": project,
            "memory_type": memory_type.strip() or "semantic",
            "title": title,
            "content": content,
            "profile_id": profile_id.strip(),
            "tags": normalized_tags,
            "source": source.strip() or "manual",
            "confidence": max(0.0, min(float(confidence), 1.0)),
            "metadata": metadata or {},
            "embedding": vector,
            "version": 1,
            "created_at": now,
            "updated_at": now,
        }
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO semantic_memories (
                    id, project, memory_type, title, content, profile_id, tags_json, source,
                    confidence, metadata_json, embedding_json, version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["project"],
                    record["memory_type"],
                    record["title"],
                    record["content"],
                    record["profile_id"],
                    json.dumps(record["tags"], sort_keys=True),
                    record["source"],
                    record["confidence"],
                    json.dumps(record["metadata"], sort_keys=True),
                    json.dumps(record["embedding"]),
                    record["version"],
                    record["created_at"],
                    record["updated_at"],
                ),
            )
            self._save_version(connection, record)
            event = ContextEvent(
                title=f"Semantic memory: {title}",
                content=content,
                type=f"memory:{record['memory_type']}",
                source=f"semantic:{record['source']}",
                project=project,
                metadata={
                    "memory_id": memory_id,
                    "tags": normalized_tags,
                    "profile_id": record["profile_id"],
                },
            )
            audit = AuditEvent(
                actor="semantic-memory",
                action="memory.add",
                resource=f"memory:{memory_id}",
                project=project,
                metadata={
                    "memory_type": record["memory_type"],
                    "source": record["source"],
                },
            )
            # Keep the searchable event and audit trail atomic with the memory
            # and its version snapshot. A failed secondary insert must not leave
            # a write that appears successful but has no corresponding records.
            self._insert_event(connection, event)
            self._insert_audit_event(connection, audit)
        return without_embedding(record)

    @staticmethod
    def _insert_event(connection: Any, event: ContextEvent) -> None:
        connection.execute(
            "INSERT INTO events (id, type, source, project, title, content, metadata_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.id,
                event.type,
                event.source,
                event.project,
                event.title,
                event.content,
                json.dumps(event.metadata, sort_keys=True),
                event.created_at,
            ),
        )

    @staticmethod
    def _insert_audit_event(connection: Any, event: AuditEvent) -> None:
        connection.execute(
            "INSERT INTO audit_events (id, actor, action, resource, project, status, metadata_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.id,
                event.actor,
                event.action,
                event.resource,
                event.project,
                event.status,
                json.dumps(event.metadata, sort_keys=True),
                event.created_at,
            ),
        )

    def list_memories(
        self,
        *,
        project: str = "default",
        memory_type: str = "",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        params: list[Any] = [project]
        if memory_type:
            clauses.append("memory_type = ?")
            params.append(memory_type)
        params.append(max(1, min(limit, 200)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM semantic_memories
                WHERE {" AND ".join(clauses)}
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [without_embedding(memory_row(row)) for row in rows]

    def search_memories(
        self, query: str, *, project: str = "default", limit: int = 10
    ) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return self.list_memories(project=project, limit=limit)
        query_vector = local_hash_embedding(query, dimensions=64)
        query_terms = useful_terms(query)
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM semantic_memories WHERE project = ?",
                (project,),
            ).fetchall()
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            item = memory_row(row)
            lexical = lexical_score(
                query_terms,
                f"{item['title']} {item['content']} {' '.join(item['tags'])}",
            )
            semantic = cosine(query_vector, item["embedding"])
            score = (
                (0.55 * semantic)
                + (0.35 * lexical)
                + (0.10 * float(item["confidence"]))
            )
            scored.append((score, item))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                **without_embedding(item),
                "score": round(score, 6),
                "retrieval": ["semantic", "lexical"],
            }
            for score, item in scored[: max(1, min(limit, 50))]
        ]

    def consolidate(
        self, *, project: str = "default", limit: int = 100
    ) -> dict[str, Any]:
        memories = self.list_memories(project=project, limit=limit)
        events = self.store.list_events(project=project, limit=limit)
        terms = Counter()
        by_type = Counter(memory["memory_type"] for memory in memories)
        for memory in memories:
            terms.update(useful_terms(f"{memory['title']} {memory['content']}"))
        for event in events:
            terms.update(useful_terms(f"{event['title']} {event['content']}"))
        summary = {
            "project": project,
            "memory_count": len(memories),
            "event_count": len(events),
            "memory_types": dict(by_type),
            "top_terms": terms.most_common(20),
        }
        consolidated = self.add_memory(
            title=f"Consolidated memory: {project}",
            content=json.dumps(summary, sort_keys=True),
            project=project,
            memory_type="long_term",
            source="consolidation",
            tags=["consolidated", "long-term"],
            metadata=summary,
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="semantic-memory",
                action="memory.consolidate",
                resource=f"project:{project}",
                project=project,
                metadata={
                    "memory_id": consolidated["id"],
                    "memory_count": len(memories),
                },
            )
        )
        return {"summary": summary, "memory": consolidated}

    def create_collection(
        self,
        name: str,
        *,
        project: str = "default",
        dimensions: int = 64,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        name = name.strip() or "default"
        project = project.strip() or "default"
        # The local hash embedding implementation and shared vector APIs cap
        # usable vectors at 1,024 dimensions. Do not admit a collection that can
        # be created successfully but cannot later generate its query vector.
        dimensions = max(8, min(int(dimensions), 1024))
        now = utc_now()
        collection_id = stable_id("vector-collection", project, name)
        with self.store.session() as connection:
            # Look the collection up by its current name: a renamed collection
            # keeps its original id, and INSERT OR REPLACE on an existing id
            # deletes the row, which cascades to (and so wipes) its vector
            # records and silently un-archives it. The write lock is taken first
            # so two concurrent creates of one name cannot both insert.
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT id, dimensions FROM vector_collections WHERE project = ? AND name = ? ORDER BY created_at LIMIT 1",
                (project, name),
            ).fetchone()
            if existing is not None:
                collection_id = str(existing["id"])
                has_records = (
                    connection.execute(
                        "SELECT 1 FROM vector_records WHERE collection_id = ? LIMIT 1",
                        (collection_id,),
                    ).fetchone()
                    is not None
                )
                if has_records:
                    # Existing vectors were built with these dimensions.
                    dimensions = int(existing["dimensions"])
                connection.execute(
                    "UPDATE vector_collections SET dimensions = ?, metadata_json = ?, updated_at = ? "
                    "WHERE id = ? AND project = ?",
                    (
                        dimensions,
                        json.dumps(metadata or {}, sort_keys=True),
                        now,
                        collection_id,
                        project,
                    ),
                )
            else:
                if (
                    connection.execute(
                        "SELECT 1 FROM vector_collections WHERE id = ?",
                        (collection_id,),
                    ).fetchone()
                    is not None
                ):
                    # The deterministic id now belongs to a renamed collection.
                    collection_id = stable_id(
                        "vector-collection", project, name, uuid4().hex
                    )
                connection.execute(
                    """
                    INSERT INTO vector_collections (
                        id, project, name, dimensions, distance, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        collection_id,
                        project,
                        name,
                        dimensions,
                        "cosine",
                        json.dumps(metadata or {}, sort_keys=True),
                        now,
                        now,
                    ),
                )
        self.store.add_audit_event(
            AuditEvent(
                actor="semantic-memory",
                action="vector.collection.upsert",
                resource=f"collection:{collection_id}",
                project=project,
                metadata={"dimensions": dimensions},
            )
        )
        return self.get_collection(collection_id) or {}

    def get_collection(self, collection_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM vector_collections WHERE id = ?", (collection_id,)
            ).fetchone()
        return collection_row(row) if row else None

    def collections(
        self, *, project: str = "default", include_archived: bool = False
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        params: list[Any] = [project]
        if not include_archived:
            clauses.append("archived = 0")
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM vector_collections WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC",
                tuple(params),
            ).fetchall()
        return [collection_row(row) for row in rows]

    def set_collection_archived(
        self,
        name: str,
        *,
        archived: bool,
        project: str = "default",
    ) -> dict[str, Any]:
        """Archive or restore a collection without removing its vectors or identity."""
        name = name.strip()
        project = project.strip() or "default"
        if not name:
            raise ValueError("Collection name is required.")
        now = utc_now()
        with self.store.session() as connection:
            current = connection.execute(
                "SELECT id FROM vector_collections WHERE project = ? AND name = ?",
                (project, name),
            ).fetchone()
            if current is None:
                raise KeyError(name)
            connection.execute(
                "UPDATE vector_collections SET archived = ?, archived_at = ?, updated_at = ? "
                "WHERE id = ? AND project = ?",
                (
                    1 if archived else 0,
                    now if archived else "",
                    now,
                    current["id"],
                    project,
                ),
            )
            row = connection.execute(
                "SELECT * FROM vector_collections WHERE id = ? AND project = ?",
                (current["id"], project),
            ).fetchone()
        self.store.add_audit_event(
            AuditEvent(
                actor="semantic-memory",
                action="vector.collection.archive"
                if archived
                else "vector.collection.restore",
                resource=f"collection:{current['id']}",
                project=project,
                metadata={"name": name},
            )
        )
        return collection_row(row)

    def rename_collection(
        self, name: str, *, new_name: str, project: str = "default"
    ) -> dict[str, Any]:
        """Rename a semantic vector collection without changing its identity or records."""
        name = name.strip()
        new_name = new_name.strip()
        project = project.strip() or "default"
        if not name or not new_name or name == new_name:
            raise ValueError("A different, non-empty collection name is required.")
        now = utc_now()
        with self.store.session() as connection:
            current = connection.execute(
                "SELECT id FROM vector_collections WHERE project = ? AND name = ?",
                (project, name),
            ).fetchone()
            if current is None:
                raise KeyError(name)
            duplicate = connection.execute(
                "SELECT 1 FROM vector_collections WHERE project = ? AND name = ? AND id <> ?",
                (project, new_name, current["id"]),
            ).fetchone()
            if duplicate is not None:
                raise ValueError(
                    "A collection with that name already exists in this project."
                )
            connection.execute(
                "UPDATE vector_collections SET name = ?, updated_at = ? WHERE id = ? AND project = ?",
                (new_name, now, current["id"], project),
            )
            row = connection.execute(
                "SELECT * FROM vector_collections WHERE id = ?", (current["id"],)
            ).fetchone()
        self.store.add_audit_event(
            AuditEvent(
                actor="semantic-memory",
                action="vector.collection.rename",
                resource=f"collection:{current['id']}",
                project=project,
                metadata={"old_name": name, "new_name": new_name},
            )
        )
        return collection_row(row)

    def delete_collection(
        self, name: str, *, project: str = "default"
    ) -> dict[str, Any]:
        """Delete a semantic collection and its vectors within the explicit project."""
        name = name.strip()
        project = project.strip() or "default"
        if not name:
            raise ValueError("Collection name is required.")
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT id FROM vector_collections WHERE project = ? AND name = ?",
                (project, name),
            ).fetchone()
            if row is None:
                raise KeyError(name)
            collection_id = str(row["id"])
            count = int(
                connection.execute(
                    "SELECT count(*) FROM vector_records WHERE collection_id = ? AND project = ?",
                    (collection_id, project),
                ).fetchone()[0]
            )
            connection.execute(
                "DELETE FROM vector_records WHERE collection_id = ? AND project = ?",
                (collection_id, project),
            )
            connection.execute(
                "DELETE FROM vector_collections WHERE id = ? AND project = ?",
                (collection_id, project),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="semantic-memory",
                action="vector.collection.delete",
                resource=f"collection:{collection_id}",
                project=project,
                metadata={"name": name, "records_removed": count},
            )
        )
        return {
            "deleted": True,
            "name": name,
            "collection_id": collection_id,
            "records_removed": count,
        }

    def upsert_vector_record(
        self,
        collection_id: str,
        *,
        content: str,
        project: str = "default",
        external_id: str = "",
        vector: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        collection = self.get_collection(collection_id)
        if collection is None:
            raise ValueError(f"Unknown vector collection '{collection_id}'.")
        project = project.strip() or collection["project"]
        if project != collection["project"]:
            raise ValueError("Vector collection does not belong to this project.")
        content = content.strip()
        if not content:
            raise ValueError("Vector record content is required.")
        dimensions = int(collection["dimensions"])
        if vector is None:
            vector = local_hash_embedding(content, dimensions=dimensions)
        elif not isinstance(vector, list) or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in vector
        ):
            raise ValueError("Vector values must be finite numbers.")
        try:
            vector = [float(value) for value in vector]
        except (ValueError, OverflowError):
            raise ValueError("Vector values must be finite numbers.") from None
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Vector values must be finite numbers.")
        if len(vector) != dimensions:
            raise ValueError(f"Vector must have {dimensions} dimensions.")
        now = utc_now()
        record_id = stable_id("vector-record", collection_id, external_id or content)
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO vector_records (
                    id, collection_id, project, external_id, content, content_hash,
                    metadata_json, vector_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM vector_records WHERE id = ?), ?), ?)
                """,
                (
                    record_id,
                    collection_id,
                    project,
                    external_id,
                    content,
                    sha256(content),
                    json.dumps(metadata or {}, sort_keys=True),
                    json.dumps([float(value) for value in vector]),
                    record_id,
                    now,
                    now,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="semantic-memory",
                action="vector.record.upsert",
                resource=f"vector-record:{record_id}",
                project=project,
                metadata={"collection_id": collection_id, "external_id": external_id},
            )
        )
        return self.get_vector_record(record_id) or {}

    def get_vector_record(self, record_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM vector_records WHERE id = ?", (record_id,)
            ).fetchone()
        return vector_record_row(row) if row else None

    def vector_search(
        self,
        collection_id: str,
        query: str,
        *,
        project: str = "default",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        collection = self.get_collection(collection_id)
        project = project.strip() or "default"
        if collection is None or collection["project"] != project:
            raise ValueError(f"Unknown vector collection '{collection_id}'.")
        query_vector = local_hash_embedding(
            query, dimensions=int(collection["dimensions"])
        )
        limit = max(1, min(limit, 50))
        best: list[tuple[float, int, dict[str, Any]]] = []
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM vector_records WHERE collection_id = ? AND project = ? ORDER BY rowid",
                (collection_id, project),
            )
            for index, row in enumerate(rows):
                item = vector_record_row(row)
                score = cosine(query_vector, item["vector"])
                entry = (score, -index, without_vector(item))
                if len(best) < limit:
                    heapq.heappush(best, entry)
                elif entry[:2] > best[0][:2]:
                    heapq.heapreplace(best, entry)
        return [
            {**item, "score": round(score, 6)}
            for score, _, item in sorted(
                best, key=lambda entry: entry[:2], reverse=True
            )
        ]

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        project: str = "default",
        limit: int = 10,
    ) -> dict[str, Any]:
        query = query.strip()
        query_vector = local_hash_embedding(query, dimensions=64)
        query_terms = useful_terms(query)
        ranked = []
        for index, candidate in enumerate(candidates):
            content = str(
                candidate.get("content")
                or candidate.get("body")
                or candidate.get("text")
                or ""
            )
            title = str(
                candidate.get("title") or candidate.get("id") or f"candidate-{index}"
            )
            vector = local_hash_embedding(f"{title}\n{content}", dimensions=64)
            score = (0.6 * cosine(query_vector, vector)) + (
                0.4 * lexical_score(query_terms, f"{title} {content}")
            )
            ranked.append(
                {
                    "id": str(
                        candidate.get("id")
                        or stable_id("candidate", str(index), title, content)
                    ),
                    "title": title,
                    "content": content,
                    "metadata": candidate.get("metadata")
                    if isinstance(candidate.get("metadata"), dict)
                    else {},
                    "score": round(score, 6),
                    "ranker": "local-hybrid-reranker",
                }
            )
        ranked.sort(key=lambda item: item["score"], reverse=True)
        result = ranked[: max(1, min(limit, 50))]
        run_id = uuid4().hex
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO semantic_rerank_runs (id, project, query, input_count, result_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    project,
                    query,
                    len(candidates),
                    json.dumps(result, sort_keys=True),
                    created_at,
                ),
            )
            keep_newest(
                connection,
                "semantic_rerank_runs",
                {"project": project},
                MAX_RERANK_RUNS_PER_PROJECT,
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="semantic-memory",
                action="retrieval.rerank",
                resource=f"rerank:{run_id}",
                project=project,
                metadata={"input_count": len(candidates), "returned": len(result)},
            )
        )
        return {
            "id": run_id,
            "project": project,
            "query": query,
            "results": result,
            "created_at": created_at,
        }

    def graph_analytics(self, *, project: str = "default") -> dict[str, Any]:
        entity_counts: Counter[str] = Counter()
        relationship_counts: Counter[str] = Counter()
        tag_counts: Counter[str] = Counter()
        try:
            with self.store.session() as connection:
                memory_rows = connection.execute(
                    "SELECT tags_json FROM semantic_memories WHERE project = ?",
                    (project,),
                ).fetchall()
                for row in memory_rows:
                    tag_counts.update(json.loads(row["tags_json"]))
                entity_rows = connection.execute(
                    "SELECT name FROM knowledge_entities WHERE project = ?",
                    (project,),
                ).fetchall()
                relationship_rows = connection.execute(
                    "SELECT subject, object FROM knowledge_relationships WHERE project = ?",
                    (project,),
                ).fetchall()
        except sqlite3.OperationalError:
            entity_rows = []
            relationship_rows = []
        for row in entity_rows:
            entity_counts[row["name"]] += 1
        for row in relationship_rows:
            relationship_counts[row["subject"]] += 1
            relationship_counts[row["object"]] += 1
        central_entities = [
            {"name": name, "score": count}
            for name, count in (relationship_counts or entity_counts).most_common(20)
        ]
        summary = {
            "project": project,
            "entities": sum(entity_counts.values()),
            "relationships": len(relationship_rows),
            "central_entities": central_entities,
            "top_tags": [
                {"tag": tag, "count": count}
                for tag, count in tag_counts.most_common(20)
            ],
            "analytics": ["degree_centrality", "tag_frequency", "entity_frequency"],
        }
        snapshot_id = uuid4().hex
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                "INSERT INTO graph_analytics_snapshots (id, project, summary_json, created_at) VALUES (?, ?, ?, ?)",
                (snapshot_id, project, json.dumps(summary, sort_keys=True), created_at),
            )
            keep_newest(
                connection,
                "graph_analytics_snapshots",
                {"project": project},
                MAX_GRAPH_SNAPSHOTS_PER_PROJECT,
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="semantic-memory",
                action="graph.analytics",
                resource=f"graph-analytics:{snapshot_id}",
                project=project,
                metadata={
                    "entities": summary["entities"],
                    "relationships": summary["relationships"],
                },
            )
        )
        return {"id": snapshot_id, "created_at": created_at, **summary}

    def status(self, *, project: str = "default") -> dict[str, Any]:
        with self.store.session() as connection:
            memories = connection.execute(
                "SELECT count(*) FROM semantic_memories WHERE project = ?",
                (project,),
            ).fetchone()[0]
            collections = connection.execute(
                "SELECT count(*) FROM vector_collections WHERE project = ?",
                (project,),
            ).fetchone()[0]
            vectors = connection.execute(
                "SELECT count(*) FROM vector_records WHERE project = ?",
                (project,),
            ).fetchone()[0]
            reranks = connection.execute(
                "SELECT count(*) FROM semantic_rerank_runs WHERE project = ?",
                (project,),
            ).fetchone()[0]
        return {
            "project": project,
            "semantic_memories": memories,
            "vector_collections": collections,
            "vector_records": vectors,
            "rerank_runs": reranks,
            "embedding_provider": "local-hash",
            "privacy_boundary": "All embeddings, vectors, reranking, and analytics are computed locally in SQLite.",
        }

    def _save_version(self, connection: Any, record: dict[str, Any]) -> None:
        snapshot = without_embedding(record)
        connection.execute(
            """
            INSERT INTO semantic_memory_versions (
                id, memory_id, project, version, content_hash, snapshot_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                stable_id(
                    "semantic-memory-version", record["id"], str(record["version"])
                ),
                record["id"],
                record["project"],
                record["version"],
                sha256(record["content"]),
                json.dumps(snapshot, sort_keys=True),
                record["created_at"],
            ),
        )


def useful_terms(text: str) -> list[str]:
    return [
        token.lower()
        for token in TOKEN_RE.findall(text)
        if len(token) > 2 and token.lower() not in STOPWORDS
    ]


def lexical_score(query_terms: list[str], text: str) -> float:
    if not query_terms:
        return 0.0
    counts = Counter(useful_terms(text))
    hits = sum(counts.get(term, 0) for term in query_terms)
    return min(1.0, hits / max(1, len(query_terms)))


def without_embedding(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key != "embedding"}


def memory_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "memory_type": row["memory_type"],
        "title": row["title"],
        "content": row["content"],
        "profile_id": row["profile_id"],
        "tags": json.loads(row["tags_json"]),
        "source": row["source"],
        "confidence": row["confidence"],
        "metadata": json.loads(row["metadata_json"]),
        "embedding": json.loads(row["embedding_json"]),
        "version": row["version"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def collection_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "name": row["name"],
        "dimensions": row["dimensions"],
        "distance": row["distance"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "archived": bool(row["archived"]) if "archived" in row.keys() else False,
        "archived_at": str(row["archived_at"] or "")
        if "archived_at" in row.keys()
        else "",
    }


def vector_record_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "collection_id": row["collection_id"],
        "project": row["project"],
        "external_id": row["external_id"],
        "content": row["content"],
        "content_hash": row["content_hash"],
        "metadata": json.loads(row["metadata_json"]),
        "vector": json.loads(row["vector_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
