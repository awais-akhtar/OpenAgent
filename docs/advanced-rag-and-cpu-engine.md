# Advanced Local RAG and CPU Inference

Two connected components reduce retrieval and prompt cost on CPU-only machines. `AdvancedRAGEngine` (`openagent/domain/knowledge/advanced_rag.py`, algorithm id `openagent-lattice-rag-v1`) answers questions from the local knowledge base with ranked, cited evidence. The inference accelerator (`openagent/infrastructure/runtime/inference_accelerator.py`) bounds prompt size, output length and repeated work before a request reaches a local model. The ingestion side is in [Knowledge Engine](knowledge-engine.md).

## Storage

SQLite is the source of truth for chunks, hashes, embeddings and audit records. FAISS builds a normalised inner-product index lazily from committed SQLite vectors and can always be rebuilt. ChromaDB keeps a persistent mirror under `<data-dir>/vectors/chroma` and is given precomputed embeddings, so it does not download a model. An upsert commits to SQLite first; a Chroma mirror failure is returned and audited and does not lose the record. By default the Chroma handle is closed after each operation on Windows and kept open elsewhere (`OPENAGENT_CHROMA_KEEP_OPEN`), and handles are closed on shutdown so data files are not left locked.

## Query pipeline

`POST /api/rag/query` runs these steps.

1. Compute a knowledge-generation fingerprint: a SHA-256 over the chunk count, newest chunk timestamp, and each document's title, content hash and archived flag. Any ingest, edit, rename or archive changes it.
2. Build up to three lexical query variants: the normalised query, a keyword form with question words and words of two characters or fewer removed, and any text in double quotes.
3. Retrieve FTS5/BM25 candidates for each variant, plus semantic candidates (`max(24, 5 * limit)` per lane). The semantic lane uses FAISS and Chroma when enabled, otherwise SQLite vectors.
4. Fuse lanes. Each candidate accumulates `w / (60 + rank)` per lane, with `w = 1.15` for the semantic lane and 1.0 for lexical lanes (reciprocal-rank fusion, k = 60). The final score is `0.44 * base + 0.25 * min(1, 30 * rrf) + 0.20 * coverage + 0.08 * consensus + 0.03 * phrase`, where `base` is the best lane score (capped at 1), `coverage` is the fraction of query terms present in the title and text, `consensus` is the number of distinct backends that returned the chunk divided by 3, and `phrase` is 1 if the whole query occurs verbatim.
5. Select `limit` chunks (1 to 20, default 8) by maximal marginal relevance: repeatedly take the candidate maximising `0.82 * score - 0.18 * max Jaccard overlap` with those already chosen.
6. Pack the selected chunks into a token budget (128 to 8192, default 1200). Tokens are estimated as `ceil(characters / 4)`. Each chunk is limited to 42% of the budget, and packing stops when the budget is spent. Each packed chunk is labelled `[S1]`, `[S2]` and so on with its chunk and document ids.
7. Flag conflicts: two packed chunks sharing at least four non-negation content terms where exactly one contains a negation word (`no`, `not`, `never`, `without`, `cannot`, `can't`, `doesn't`, `isn't`) are reported. This is a lexical heuristic and will produce both false positives and misses. At most 10 are returned.
8. Compute confidence: `0.5 * top score + 0.32 * query coverage + 0.18 * mean consensus of the top three - min(0.3, 0.08 * conflicts)`, bucketed as `high` (0.72 or more), `medium` (0.42 or more) or `low`.
9. Answer. By default the answer is extractive: the first sentence of each of the top four chunks with its citation, prefixed by a caution when confidence is low, or a statement that no evidence was found. With `generate: true` the packed context goes to the selected model with an instruction to answer only from it and cite `[S#]`. The generated answer is not checked for citation validity.

Results are cached in SQLite for 900 s by default (`OPENAGENT_RAG_CACHE_TTL_SECONDS`, 1 to 86400). The cache key includes the knowledge fingerprint, query, limits, provider, model, embedding provider and `allow_external`, so changed sources never return an old answer. Runs are recorded (the newest 5,000 per project are kept) and audited.

## CPU inference planning

For each request `InferenceAccelerator.plan`:

1. Infers the task (chat, code, research, agent, voice) from the messages and takes the RAM-based profile from [Local AI Infrastructure](local-ai-infrastructure.md).
2. Chooses an output budget. If the caller gives none, the budget depends on the task and the user message: 48 tokens for an explicit request to be brief, 64 for a message of four tokens or fewer, 128 for 24 tokens or fewer, 384 for code, 256 for research, 192 otherwise, capped by the profile and floored at 32. `OPENAGENT_<TASK>_MAX_OUTPUT_TOKENS` overrides it.
3. Compacts history to fit `context - output - 96` tokens. System messages are kept (merged and middle-truncated if they exceed a third of the budget). Dialogue is kept as a contiguous recent suffix; older turns become a one-line lossy digest of at most 240 characters per turn, added as a system message.
4. Builds Ollama or llama.cpp options (`num_ctx`, `num_predict`, temperature, threads) and a cache key over messages, provider, model and options.

Repeated identical requests are served from an in-process LRU cache (`OPENAGENT_INFERENCE_CACHE_ENTRIES`, default 128, 0 to 2048; `OPENAGENT_INFERENCE_CACHE_TTL_SECONDS`, default 900). Nothing is written to a separate cache service. For Ollama the gateway sends a keep-alive (`OPENAGENT_OLLAMA_KEEP_ALIVE`, default `2m`); for llama.cpp it sends `cache_prompt: true`. `OPENAGENT_CPU_THREADS` overrides the thread count and `OPENAGENT_FIRST_TOKEN_TARGET_MS` (default 1000, 100 to 10000) is a reporting target, not a guarantee.

## Routes

```text
GET  /api/vector-store/status     POST /api/vector-store/upsert | /search | /benchmark
GET  /api/rag/status              POST /api/rag/query | /sync | /benchmark
GET  /api/inference/status        POST /api/inference/warmup | /benchmark | /cache/clear
```

## Measurements

Taken on one Windows development machine on 2026-07-11 with FAISS CPU 1.14.3, ChromaDB 1.5.9 and Ollama `phi4-mini:latest` (Q4_K_M). They have not been repeated against the current code and are given as observations, not targets.

| Measurement | Result |
|---|---|
| Cold dual-backend retrieval | 64.8 ms |
| Warm retrieval, 10 runs | 1.57 ms minimum, 5.51 ms mean |
| Request planning, 500 runs | 0.096 ms mean |
| Exact response-cache lookup, 500 runs | 0.000221 ms mean |
| Warm model, first streamed token | 557 ms (one probe) |
| Short answer completed | 1.84 s (same probe) |
| Cold model warm-up | 3.75 s |

These are tiny corpora (the built-in benchmark ingests three short documents), so retrieval times say nothing about large collections. Cold model load and generation speed depend on model size, quantisation, memory bandwidth and context length; sub-second first-token time is not achievable on every CPU. Report engine overhead and model generation separately. `POST /api/rag/benchmark` and `POST /api/inference/benchmark` reproduce the retrieval and planning figures on the local machine.

## Limits

- With the default `local-hash` embedding the semantic lane matches shared tokens only; see [Knowledge Engine](knowledge-engine.md).
- Token counts are a four-characters-per-token estimate, not a tokeniser count.
- Conflict detection and confidence are heuristics, not entailment checks.
- Embeddings, caches and traces stay local. An external model is used only when the caller selects it and sets `allow_external`.
