"""Production-shaped local vector store with an offline SQLite adapter."""

from __future__ import annotations

import json
import threading
import time
from typing import Any
from uuid import uuid4

from openagent.domain.knowledge.embeddings import (
    EmbeddingRouter,
    cosine_similarity as cosine,
)
from openagent.infrastructure.persistence.models import (
    AuditEvent,
    sha256,
    stable_id,
    utc_now,
    without_vector,
)
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.domain.knowledge.vector_acceleration import LocalVectorAccelerator


class VectorStore:
    """Durable vector index with chunk lineage and deterministic fallback embeddings."""

    def __init__(
        self, store: OpenAgentStore, embeddings: EmbeddingRouter | None = None
    ) -> None:
        self.store = store
        self.embeddings = embeddings or EmbeddingRouter()
        self.accelerator = LocalVectorAccelerator(store.data_dir)
        self._cache_lock = threading.RLock()
        self._item_cache: dict[str, tuple[int, list[dict[str, Any]]]] = {}
        self.initialize()

    def initialize(self) -> None:
        self.store.initialize()

    def close(self) -> None:
        with self._cache_lock:
            self._item_cache.clear()
        self.accelerator.close()

    def status(self, *, project: str = "default", owner: str = "") -> dict[str, Any]:
        with self.store.session() as connection:
            collection_count = connection.execute(
                "SELECT count(*) FROM vector_store_collections WHERE project = ? AND (? = '' OR owner = ?)",
                (project, owner, owner),
            ).fetchone()[0]
            chunk_count = connection.execute(
                "SELECT count(*) FROM vector_store_chunks c JOIN vector_store_collections v ON v.id = c.collection_id WHERE c.project = ? AND (? = '' OR v.owner = ?)",
                (project, owner, owner),
            ).fetchone()[0]
        acceleration = self.accelerator.status()
        return {
            "status": "ok",
            "project": project,
            "adapter": "sqlite",
            "source_of_truth": "sqlite",
            "collection_count": collection_count,
            "chunk_count": chunk_count,
            "embedding_providers": self.embeddings.providers(),
            "active_accelerators": acceleration["active"],
            "accelerators": acceleration["backends"],
            "optional_adapters": [
                {
                    "id": "qdrant",
                    "available": False,
                    "privacy_boundary": "Optional local/HTTP adapter hook.",
                },
                {
                    "id": "lancedb",
                    "available": False,
                    "privacy_boundary": "Optional local file adapter hook.",
                },
            ],
            "privacy_boundary": (
                "SQLite is the authoritative local vector store. Enabled FAISS and Chroma accelerators "
                "operate only inside the configured OpenAgent data directory."
            ),
        }

    def ensure_collection(
        self,
        name: str,
        *,
        project: str = "default",
        dimensions: int = 128,
        metadata: dict[str, Any] | None = None,
        owner: str = "",
    ) -> dict[str, Any]:
        project = project.strip() or "default"
        name = name.strip() or "default"
        owner = str(owner).strip()
        dimensions = max(8, min(int(dimensions), 1024))
        now = utc_now()
        storage_name = f"__owner_{stable_id('owner', owner)}__{name}" if owner else name
        collection_id = stable_id("vector-collection", project, storage_name)
        with self.store.session() as connection:
            # Serialize lookup and insert so a concurrent collection creation
            # cannot change the owner or dimensions after admission.
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM vector_store_collections WHERE project = ? AND name = ?",
                (project, storage_name),
            ).fetchone()
            if existing is None and owner:
                existing = connection.execute(
                    "SELECT * FROM vector_store_collections WHERE project = ? AND name = ? AND owner = ?",
                    (project, name, owner),
                ).fetchone()
                if existing is not None:
                    storage_name = name
                    collection_id = existing["id"]
            if existing is not None and str(existing["owner"] or "") != owner:
                raise ValueError("Collection is unavailable for this owner.")
            if existing is not None:
                dimensions = int(existing["dimensions"])
                metadata_payload = (
                    metadata
                    if metadata is not None
                    else json.loads(existing["metadata_json"] or "{}")
                )
            else:
                metadata_payload = metadata or {}
                # A renamed collection keeps the id derived from its old name.
                if (
                    connection.execute(
                        "SELECT 1 FROM vector_store_collections WHERE id = ?",
                        (collection_id,),
                    ).fetchone()
                    is not None
                ):
                    collection_id = stable_id(
                        "vector-collection", project, storage_name, uuid4().hex
                    )
            connection.execute(
                """
                INSERT INTO vector_store_collections (
                    id, project, name, adapter, dimensions, distance, metadata_json, created_at, updated_at, owner
                ) VALUES (?, ?, ?, 'sqlite', ?, 'cosine', ?, ?, ?, ?)
                ON CONFLICT(project, name) DO UPDATE SET
                    dimensions = excluded.dimensions,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    collection_id,
                    project,
                    storage_name,
                    dimensions,
                    json.dumps(metadata_payload, sort_keys=True),
                    now,
                    now,
                    owner,
                ),
            )
            row = connection.execute(
                "SELECT * FROM vector_store_collections WHERE project = ? AND name = ?",
                (project, storage_name),
            ).fetchone()
        result = collection_row(row)
        result["name"] = name
        return result

    def collections(
        self, *, project: str = "default", owner: str = ""
    ) -> list[dict[str, Any]]:
        owner = str(owner).strip()
        with self.store.session() as connection:
            if owner:
                rows = connection.execute(
                    "SELECT * FROM vector_store_collections WHERE project = ? AND owner = ? ORDER BY updated_at DESC",
                    (project, owner),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM vector_store_collections WHERE project = ? ORDER BY updated_at DESC",
                    (project,),
                ).fetchall()
        collections = [collection_row(row) for row in rows]
        if owner:
            prefix = f"__owner_{stable_id('owner', owner)}__"
            for collection in collections:
                if collection["name"].startswith(prefix):
                    collection["name"] = collection["name"][len(prefix) :]
        return collections

    def upsert_text(
        self,
        *,
        collection: str,
        content: str,
        project: str = "default",
        source_id: str = "",
        chunk_id: str = "",
        metadata: dict[str, Any] | None = None,
        dimensions: int = 128,
        embedding_provider: str = "local-hash",
        embedding: Any | None = None,
        owner: str = "",
    ) -> dict[str, Any]:
        content = content.strip()
        if not content:
            raise ValueError("content is required.")
        collection_record = self.ensure_collection(
            collection, project=project, dimensions=dimensions, owner=owner
        )
        source_id = source_id.strip() or stable_id(
            "vector-source", project, collection, content
        )
        chunk_id = chunk_id.strip() or "0"
        embedding = embedding or self.embeddings.embed(
            content,
            provider=embedding_provider,
            dimensions=collection_record["dimensions"],
        )
        if int(embedding.dimensions) != int(collection_record["dimensions"]):
            # A vector of another width than its collection can never be compared
            # with the query vector, so re-embed it at the collection's width.
            embedding = self.embeddings.embed(
                content,
                provider=embedding.provider,
                dimensions=collection_record["dimensions"],
            )
        now = utc_now()
        record_id = stable_id(
            "vector-chunk", collection_record["id"], source_id, chunk_id
        )
        digest = sha256(content)
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO vector_store_chunks (
                    id, project, collection_id, source_id, chunk_id, content_hash,
                    content, metadata_json, embedding_provider, embedding_model,
                    dimensions, vector_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(collection_id, source_id, chunk_id) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    content = excluded.content,
                    metadata_json = excluded.metadata_json,
                    embedding_provider = excluded.embedding_provider,
                    embedding_model = excluded.embedding_model,
                    dimensions = excluded.dimensions,
                    vector_json = excluded.vector_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record_id,
                    project,
                    collection_record["id"],
                    source_id,
                    chunk_id,
                    digest,
                    content,
                    json.dumps(metadata or {}, sort_keys=True),
                    embedding.provider,
                    embedding.model,
                    embedding.dimensions,
                    json.dumps(embedding.vector),
                    now,
                    now,
                ),
            )
            connection.execute(
                "UPDATE vector_store_collections SET revision = revision + 1, updated_at = ? WHERE id = ?",
                (now, collection_record["id"]),
            )
            collection_row_value = connection.execute(
                "SELECT * FROM vector_store_collections WHERE id = ?",
                (collection_record["id"],),
            ).fetchone()
            row = connection.execute(
                "SELECT * FROM vector_store_chunks WHERE id = ?", (record_id,)
            ).fetchone()
        collection_record = collection_row(collection_row_value)
        with self._cache_lock:
            self._item_cache.pop(collection_record["id"], None)
        item = chunk_row(row)
        mirror = self.accelerator.mirror_upsert(collection_record, item)
        self.store.add_audit_event(
            AuditEvent(
                actor="vector-store",
                action="vector.upsert",
                resource=f"vector:{record_id}",
                project=project,
                metadata={
                    "collection": collection,
                    "source_id": source_id,
                    "chunk_id": chunk_id,
                    "accelerators": mirror["mirrored"],
                    "accelerator_errors": mirror["errors"],
                },
            )
        )
        return {**without_vector(item), "acceleration": mirror}

    def search(
        self,
        query: str,
        *,
        collection: str = "default",
        project: str = "default",
        limit: int = 10,
        embedding_provider: str = "local-hash",
        owner: str = "",
    ) -> dict[str, Any]:
        query = query.strip()
        if not query:
            raise ValueError("query is required.")
        collection_record = self.ensure_collection(
            collection, project=project, owner=owner
        )
        embedding = self.embeddings.embed(
            query,
            provider=embedding_provider,
            dimensions=collection_record["dimensions"],
        )
        started = time.perf_counter()
        items = self._collection_items(collection_record)

        def compatible(item: dict[str, Any]) -> bool:
            return (
                item["embedding_provider"] == embedding.provider
                and item["embedding_model"] == embedding.model
                and item["dimensions"] == embedding.dimensions
                and len(item["vector"]) == embedding.dimensions
            )

        # A secondary index represents the whole collection. Searching it with
        # mixed embedding spaces would produce meaningless similarities.
        mixed_spaces = any(not compatible(item) for item in items)
        accelerated = (
            {"rankings": {}, "errors": {}, "latency_ms": 0.0}
            if mixed_spaces
            else self.accelerator.search(
                collection_record,
                embedding.vector,
                items,
                limit=max(max(1, min(limit, 100)) * 4, 24),
            )
        )
        backend_scores: dict[str, list[float]] = {}
        backend_ranks: dict[str, list[tuple[str, int]]] = {}
        for backend, ranking in accelerated["rankings"].items():
            for rank, result in enumerate(ranking, start=1):
                record_id = str(result["id"])
                backend_scores.setdefault(record_id, []).append(float(result["score"]))
                backend_ranks.setdefault(record_id, []).append((backend, rank))

        query_terms = useful_terms(query)
        scored: list[tuple[float, dict[str, Any]]] = []
        active_backend_count = max(1, len(accelerated["rankings"]))
        for item in items:
            scores = backend_scores.get(str(item["id"]), [])
            semantic = (
                sum(scores) / len(scores)
                if scores
                else (
                    0.0
                    if accelerated["rankings"] or not compatible(item)
                    else cosine(embedding.vector, item["vector"])
                )
            )
            lexical = lexical_score(query_terms, item["content"])
            rank_entries = backend_ranks.get(str(item["id"]), [])
            agreement = len(rank_entries) / active_backend_count
            reciprocal_rank = sum(1.0 / (60.0 + rank) for _, rank in rank_entries)
            score = (
                (0.70 * semantic)
                + (0.20 * lexical)
                + (0.08 * agreement)
                + (0.02 * reciprocal_rank * 60)
            )
            scored.append(
                (
                    score,
                    {
                        **item,
                        "semantic_score": round(semantic, 6),
                        "lexical_score": round(lexical, 6),
                        "backend_agreement": round(agreement, 6),
                        "backend_ranks": {
                            backend: rank for backend, rank in rank_entries
                        },
                    },
                )
            )
        scored.sort(key=lambda pair: pair[0], reverse=True)
        results = [
            {
                **without_vector(item),
                "score": round(score, 6),
                "retrieval": [
                    "sqlite-source-of-truth",
                    *item.get("backend_ranks", {}).keys(),
                    "local-embedding",
                    "lexical-boost",
                    "reciprocal-rank-fusion",
                ],
            }
            for score, item in scored[: max(1, min(limit, 100))]
        ]
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        return {
            "project": project,
            "collection": collection,
            "query": query,
            "results": results,
            "latency_ms": latency_ms,
            "acceleration": {
                "active": list(accelerated["rankings"]),
                "search_latency_ms": accelerated["latency_ms"],
                "errors": accelerated["errors"],
            },
            "embedding": {
                "provider": embedding.provider,
                "model": embedding.model,
                "dimensions": embedding.dimensions,
            },
            "privacy_boundary": embedding.privacy_boundary,
        }

    def delete_source(
        self,
        *,
        collection: str,
        source_id: str,
        project: str = "default",
        owner: str = "",
    ) -> dict[str, Any]:
        """Delete every vector chunk for one source and invalidate local mirrors."""

        project = project.strip() or "default"
        requested = collection.strip() or "default"
        collection = (
            f"__owner_{stable_id('owner', owner)}__{requested}" if owner else requested
        )
        source_id = source_id.strip()
        if not source_id:
            raise ValueError("source_id is required.")
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            collection_row_value = connection.execute(
                "SELECT * FROM vector_store_collections WHERE project = ? AND name = ?",
                (project, collection),
            ).fetchone()
            if collection_row_value is None and owner:
                # Same fallback as ensure_collection: an owner's unprefixed collection.
                collection_row_value = connection.execute(
                    "SELECT * FROM vector_store_collections WHERE project = ? AND name = ? AND owner = ?",
                    (project, requested, owner),
                ).fetchone()
            if collection_row_value is None:
                return {
                    "deleted": 0,
                    "source_id": source_id,
                    "mirrors": {"removed": [], "errors": {}},
                }
            if owner and collection_row_value["owner"] != owner:
                raise ValueError("Collection is unavailable for this owner.")
            collection_record = collection_row(collection_row_value)
            rows = connection.execute(
                "SELECT id FROM vector_store_chunks WHERE collection_id = ? AND source_id = ?",
                (collection_record["id"], source_id),
            ).fetchall()
            record_ids = [str(row["id"]) for row in rows]
            connection.execute(
                "DELETE FROM vector_store_chunks WHERE collection_id = ? AND source_id = ?",
                (collection_record["id"], source_id),
            )
            if record_ids:
                connection.execute(
                    "UPDATE vector_store_collections SET revision = revision + 1, updated_at = ? WHERE id = ?",
                    (utc_now(), collection_record["id"]),
                )
                refreshed = connection.execute(
                    "SELECT * FROM vector_store_collections WHERE id = ?",
                    (collection_record["id"],),
                ).fetchone()
                collection_record = collection_row(refreshed)
        with self._cache_lock:
            self._item_cache.pop(collection_record["id"], None)
        mirrors = self.accelerator.mirror_delete(collection_record, record_ids)
        self.store.add_audit_event(
            AuditEvent(
                actor="vector-store",
                action="vector.source.delete",
                resource=f"vector-source:{source_id}",
                project=project,
                metadata={
                    "collection": collection,
                    "deleted": len(record_ids),
                    "mirror_errors": mirrors["errors"],
                },
            )
        )
        return {"deleted": len(record_ids), "source_id": source_id, "mirrors": mirrors}

    def discard_mirrors(
        self, collection: dict[str, Any], record_ids: list[str]
    ) -> dict[str, Any]:
        """Drop cached and accelerated copies of rows already removed from SQLite."""

        with self._cache_lock:
            self._item_cache.pop(str(collection["id"]), None)
        return self.accelerator.mirror_delete(collection, record_ids)

    def _collection_items(self, collection: dict[str, Any]) -> list[dict[str, Any]]:
        collection_id = str(collection["id"])
        revision = int(collection.get("revision", 0))
        with self._cache_lock:
            cached = self._item_cache.get(collection_id)
            if cached is not None and cached[0] == revision:
                return cached[1]
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM vector_store_chunks WHERE project = ? AND collection_id = ?",
                (collection["project"], collection_id),
            ).fetchall()
        items = [chunk_row(row) for row in rows]
        with self._cache_lock:
            self._item_cache[collection_id] = (revision, items)
        return items

    def benchmark(
        self,
        *,
        project: str = "default",
        collection: str = "benchmark",
        owner: str = "",
    ) -> dict[str, Any]:
        samples = [
            (
                "local-first",
                "OpenAgent keeps user data inside local infrastructure by default.",
            ),
            (
                "worker",
                "Durable background jobs use leases, retries, and dead letters.",
            ),
            ("voice", "Voice transcription runs with local speech-to-text providers."),
        ]
        started = time.perf_counter()
        for chunk_id, content in samples:
            self.upsert_text(
                collection=collection,
                content=content,
                project=project,
                owner=owner,
                source_id="vector-benchmark",
                chunk_id=chunk_id,
                metadata={"benchmark": True},
            )
        index_ms = round((time.perf_counter() - started) * 1000, 3)
        search_result = self.search(
            "local durable jobs",
            collection=collection,
            project=project,
            limit=2,
            owner=owner,
        )
        return {
            "status": "ok",
            "project": project,
            "collection": collection,
            "indexed": len(samples),
            "index_ms": index_ms,
            "query_latency_ms": search_result["latency_ms"],
            "accelerators": search_result["acceleration"],
            "top_result": search_result["results"][0]
            if search_result["results"]
            else None,
        }


def collection_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "name": row["name"],
        "adapter": row["adapter"],
        "dimensions": row["dimensions"],
        "distance": row["distance"],
        "revision": int(row["revision"]) if "revision" in row.keys() else 0,
        "metadata": json.loads(row["metadata_json"] or "{}"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def chunk_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "collection_id": row["collection_id"],
        "source_id": row["source_id"],
        "chunk_id": row["chunk_id"],
        "content_hash": row["content_hash"],
        "content": row["content"],
        "metadata": json.loads(row["metadata_json"] or "{}"),
        "embedding_provider": row["embedding_provider"],
        "embedding_model": row["embedding_model"],
        "dimensions": row["dimensions"],
        "vector": json.loads(row["vector_json"] or "[]"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def useful_terms(text: str) -> set[str]:
    return {
        term.lower()
        for term in text.split()
        if len(term.strip(".,:;!?()[]{}").strip()) >= 3
    }


def lexical_score(query_terms: set[str], content: str) -> float:
    if not query_terms:
        return 0.0
    terms = useful_terms(content)
    if not terms:
        return 0.0
    return len(query_terms & terms) / len(query_terms)
