# Knowledge Engine

`KnowledgeEngine` (`openagent/domain/knowledge/knowledge.py`) stores uploaded and pasted sources in the selected project and serves them to chat, search, synthesis, the timeline and the relationship graph. Everything is scoped by project and, where an owner is set, by owner. For the multi-lane RAG query path see [Advanced RAG and CPU Engine](advanced-rag-and-cpu-engine.md).

```mermaid
flowchart LR
    A[PDF, DOCX, text, Markdown, CSV, JSON] --> B[Extraction and chunking]
    B --> C[(SQLite documents and FTS5)]
    B --> D[Embedding provider]
    D --> E[SQLite vectors]
    D --> F[FAISS]
    D --> G[ChromaDB]
    B --> H[Entities, links, tags]
    C --> I[Hybrid retrieval]
    E --> I
    F --> I
    G --> I
    I --> J[Search, synthesis]
```

## Ingestion

Text is split by `semantic_chunks`: paragraphs (split on blank lines) are packed into chunks of at most 900 characters. A paragraph longer than that is split at sentence boundaries (`.`, `!`, `?` followed by whitespace). A single sentence longer than 900 characters is kept whole. Each chunk is written to `document_chunks` and to an FTS5 table, with title and source metadata.

For each chunk the engine also extracts:

- Entities, using one regular expression: runs of up to four capitalised words, email addresses, URLs and ISO dates (`YYYY-MM-DD`). Names shorter than three characters are skipped. Each entity gets a type: `email`, `url`, `date` or `proper_noun`. Windows of 2,000 characters keep the pattern's cost linear on long text. This is pattern matching, not named-entity recognition; sentence-initial words and headings are picked up as entities.
- Relationships: consecutive distinct entities in a chunk are linked with predicate `related_to`, weight 1.0.
- Tags: the most frequent tokens longer than three characters that are not stop words (up to 12 per document), scored `min(1, 0.4 + count / total)`.

## Retrieval

| Operation | Behaviour |
|---|---|
| `search` | FTS5 `bm25` ranking. Query terms (two or more characters) are quoted and joined with OR, so query text cannot act as FTS syntax. A `LIKE` search is the fallback. |
| `semantic_search` | Embeds the query, searches FAISS and ChromaDB if enabled and installed, otherwise compares against vectors stored in SQLite by cosine similarity. Limit 1 to 50. |
| `hybrid_search` | Lexical results score `1 / rank`; semantic results add their own score; the merged list is sorted by the sum. A chunk found by both lanes is therefore ranked above one found by a single lane. Limit 1 to 50. |
| `synthesize` | Runs `hybrid_search`, then returns the sources with scores, related entities and relationships, and tags. The `summary` is a count of sources and the most frequent terms. It is not a generated answer; no model is called. |
| `compress_memory` | Counts the most frequent documents and terms among the latest chunks and stores the counts as a `memory_compression` context event. This is a frequency summary, not a language-model summary. |
| `create_replay` | Stores a snapshot of search results for a label and query. |

The embedding provider comes from the request or `OPENAGENT_EMBEDDING_PROVIDER` (default `local-hash`). Vectors are 128-dimensional. The provider name is stored with each vector; `sync_vector_index` re-indexes when the provider, the chunk count or the source set differs.

## Embedding providers

- `local-hash`: each whitespace token is hashed with SHA-256, the 32 digest bytes are accumulated into 128 buckets, and the vector is L2-normalised. It captures shared tokens, not meaning, so it works as a lexical-overlap signal and nothing more. It needs no model and no network.
- `fastembed`: present as a name but disabled in the current code. Selecting it raises an error, and the provider list reports it unavailable, because the ONNX loader's weight residency is not verified to be file-backed. There is no working neural embedding provider in the shipped code; the `ollama` and `openai-compatible` entries in the provider list are placeholders reported as unavailable.

Consequently semantic search with the default configuration is hash-vector similarity, and hybrid search is mostly lexical in practice.

## Vector accelerators

SQLite holds the authoritative vectors. FAISS (normalised inner product, rebuilt lazily from SQLite) and ChromaDB (persistent under `<data-dir>/vectors/chroma`) are optional mirrors. `OPENAGENT_VECTOR_ACCELERATORS` selects them (default `faiss,chroma`). The engine passes its own embeddings to both, so neither downloads a model.

## Graph and timeline

`GET /api/knowledge/graph` returns `entities` and `relationships` for older clients, and `nodes`, `edges` and `stats` for the UI. Every edge refers to a node id, duplicate links are removed, and endpoints missing from the entity page are added. `GET /api/knowledge/timeline` merges documents (by creation time), dates mentioned in text (type `mentioned_date`) and context events. A mentioned date is a string found in the text and is not validated as an event.

## Routes

```text
POST /api/knowledge/ingest          {"title", "content", "project"}
POST /api/knowledge/upload
GET  /api/knowledge/search?project=default&q=...
POST /api/knowledge/semantic-search {"project", "query"}
POST /api/knowledge/hybrid-search   {"project", "query"}
POST /api/knowledge/synthesize      {"project", "query"}
POST /api/knowledge/compress        {"project"}
POST /api/knowledge/replay          {"project", "label", "query"}
GET  /api/knowledge/tags | /timeline | /graph | /documents | /collections | /status
```
