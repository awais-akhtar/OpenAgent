"""G25: RAG (Retrieval-Augmented Generation) - semantic search + context retrieval."""

from __future__ import annotations

import logging
from typing import Any

from openagent.infrastructure.persistence.models import utc_now
from openagent.infrastructure.persistence.storage import OpenAgentStore

logger = logging.getLogger(__name__)


MAX_INDEX_CHUNKS_PER_PROJECT = 5000


class RAGService:
    """Retrieval-Augmented Generation: semantic search with context."""

    def __init__(
        self,
        embeddings_service,
        document_processor,
        knowledge_graph,
        store: OpenAgentStore | None = None,
    ):
        self.embeddings = embeddings_service
        self.documents = document_processor
        self.knowledge_graph = knowledge_graph
        self.store = store
        # Keyed by the (project, owner, doc_id) triple rather than a joined
        # string: a project or owner name containing a colon would otherwise
        # produce the same key as a different pairing, and one scope's chunks
        # would be searchable from the other.
        self.retrieval_index: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        # Documents dropped from memory by the size cap; search does not rebuild them.
        self._evicted: set[tuple[str, str, str]] = set()

    def _embed(self, text: str) -> tuple[list[float], str]:
        """Embed text and return the vector with the embedding space it belongs to."""
        tagged = getattr(self.embeddings, "embed_text_with_space", None)
        if callable(tagged):
            result = tagged(text)
            return result["embedding"], str(result.get("embedding_space") or "unknown")
        return self.embeddings.embed_text(text), "unknown"

    def _embed_chunks(self, chunks: list[str]) -> list[tuple[list[float], str]]:
        """Embed every chunk into ONE space.

        If the model fails part-way (the embedder drops to its fallback space), the
        already stored vectors would be in a different space from the rest, so the
        whole document is re-embedded in the current space. Refuse if it still mixes.
        """
        for _attempt in range(2):
            embedded = [self._embed(chunk) for chunk in chunks]
            if len({space for _, space in embedded}) <= 1:
                return embedded
        raise ValueError(
            "Embedding space changed while indexing; refusing to store mixed-space vectors."
        )

    def index_document(
        self, doc_id: str, project: str = "default", owner: str = "default"
    ) -> dict[str, Any]:
        """Index document for semantic search."""
        doc = self.documents.get_document(doc_id, project, owner)
        if not doc:
            return {"error": "Document not found"}

        text = doc["text"]

        # Split into chunks
        chunks = self._chunk_text(text, chunk_size=500)

        # Embed each chunk
        chunk_embeddings = []
        for i, (chunk, (embedding, space)) in enumerate(
            zip(chunks, self._embed_chunks(chunks))
        ):
            chunk_embeddings.append(
                {
                    "embedding_space": space,
                    "doc_id": doc_id,
                    "chunk_id": i,
                    "text": chunk,
                    "embedding": embedding,
                    "project": project,
                    "owner": owner,
                }
            )

        if self.store is not None:
            with self.store.session() as connection:
                connection.execute(
                    """INSERT INTO g25_rag_indexed_documents (doc_id, project, owner, indexed_at)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(doc_id) DO UPDATE SET indexed_at = excluded.indexed_at""",
                    (doc_id, project, owner, utc_now()),
                )
        self.retrieval_index.pop(
            (project, owner, doc_id), None
        )  # re-indexed docs become newest
        self.retrieval_index[(project, owner, doc_id)] = chunk_embeddings
        self._evicted.discard((project, owner, doc_id))
        self._enforce_index_cap(project)
        logger.info(
            f"Indexed document {doc_id} with {len(chunks)} chunks (project={project}, owner={owner})"
        )

        return {
            "document_id": doc_id,
            "chunks": len(chunks),
            "indexed": True,
        }

    def _enforce_index_cap(self, project: str) -> None:
        """Evict the oldest in-memory documents of a project beyond the chunk cap (newest is always kept)."""
        keys = [key for key in self.retrieval_index if key[0] == project]
        total = sum(len(self.retrieval_index[key]) for key in keys)
        for key in keys[:-1]:
            if total <= MAX_INDEX_CHUNKS_PER_PROJECT:
                break
            total -= len(self.retrieval_index.pop(key))
            self._evicted.add(key)

    def search(
        self,
        query: str,
        top_k: int = 5,
        project: str = "default",
        owner: str = "default",
        doc_id: str = "",
    ) -> dict[str, Any]:
        """Search documents semantically, optionally within one document."""
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer from 1 to 100")
        if self.store is not None:
            with self.store.session() as connection:
                stored = connection.execute(
                    """SELECT doc_id FROM g25_rag_indexed_documents
                       WHERE project = ? AND owner = ? AND (? = '' OR doc_id = ?)""",
                    (project, owner, doc_id, doc_id),
                ).fetchall()
            # A deleted document loses its durable marker (cascade); its in-memory
            # chunks must not stay searchable.
            stored_ids = {str(row["doc_id"]) for row in stored}
            for key in list(self.retrieval_index):
                if (
                    key[0] == project
                    and key[1] == owner
                    and (not doc_id or key[2] == doc_id)
                    and key[2] not in stored_ids
                ):
                    self.retrieval_index.pop(key, None)
            for row in stored:
                indexed_id = row["doc_id"]
                if (project, owner, indexed_id) not in self.retrieval_index and (
                    project,
                    owner,
                    indexed_id,
                ) not in self._evicted:
                    # The indexed-document marker is durable. Rebuild derived
                    # embeddings lazily from the owner-bound saved text.
                    self.index_document(indexed_id, project=project, owner=owner)
        query_embedding, query_space = self._embed(query)
        # A document indexed in another space (e.g. before a model failure) is
        # re-embedded in the query's space; vectors of different spaces are never compared.
        for key, chunks in list(self.retrieval_index.items()):
            if (
                key[0] == project
                and key[1] == owner
                and (not doc_id or key[2] == doc_id)
                and any(c.get("embedding_space") != query_space for c in chunks)
            ):
                self.retrieval_index.pop(key, None)
                self.index_document(key[2], project=project, owner=owner)

        results = []
        for (indexed_project, indexed_owner, indexed_doc), chunks in list(
            self.retrieval_index.items()
        ):
            # Only search documents in this project/owner
            if indexed_project != project or indexed_owner != owner:
                continue
            if doc_id and indexed_doc != doc_id:
                continue
            for chunk_data in chunks:
                if chunk_data.get("embedding_space") != query_space:
                    continue
                similarity = self.embeddings.similarity(
                    query_embedding, chunk_data["embedding"]
                )
                results.append(
                    {
                        "doc_id": chunk_data["doc_id"],
                        "chunk_id": chunk_data["chunk_id"],
                        "text": chunk_data["text"],
                        "similarity": float(similarity),
                        "project": project,
                        "owner": owner,
                    }
                )

        # Sort by similarity
        results.sort(key=lambda x: x["similarity"], reverse=True)

        return {
            "query": query,
            "results": results[:top_k],
            "total_matches": len(results),
        }

    def get_context(
        self,
        query: str,
        context_size: int = 3,
        project: str = "default",
        owner: str = "default",
        doc_id: str = "",
    ) -> dict[str, Any]:
        """Retrieve context for query from documents and knowledge graph.

        ``doc_id`` narrows the document side to a single document; the
        knowledge-graph side is not document scoped.
        """
        if type(context_size) is not int or not 1 <= context_size <= 100:
            raise ValueError("context_size must be an integer from 1 to 100")
        # Semantic search
        search_results = self.search(
            query, top_k=context_size, project=project, owner=owner, doc_id=doc_id
        )

        # Knowledge graph search
        kg_results = self.knowledge_graph.query_graph(
            query, project=project, owner=owner
        )

        return {
            "query": query,
            "document_context": search_results["results"],
            "knowledge_context": kg_results["results"],
            "total_context": len(search_results["results"])
            + len(kg_results["results"]),
        }

    def _chunk_text(
        self, text: str, chunk_size: int = 500, overlap: int = 50
    ) -> list[str]:
        """Split text into bounded overlapping chunks without altering its text."""
        if (
            type(chunk_size) is not int
            or chunk_size <= 0
            or type(overlap) is not int
            or not 0 <= overlap < chunk_size
        ):
            raise ValueError(
                "chunk_size must be positive and overlap must be smaller than it"
            )
        if not text or not text.strip():
            return []
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = text.rfind(
                    " ", start + max(overlap + 1, chunk_size // 2), end
                )
                if boundary >= 0:
                    end = boundary + 1
            part = text[start:end]
            if part.strip():
                chunks.append(part)
            if end == len(text):
                break
            start = max(start + 1, end - overlap)
        return chunks
