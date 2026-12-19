# Local Intelligence Services

Research, knowledge retrieval, document processing, image editing and communication run inside the one local process. They share the SQLite store, the project boundary, the audit log and the approval rules. FAISS and ChromaDB indexes, generated files, images and attachments are secondary stores; the SQLite records keep what is needed to rebuild or inspect them.

```mermaid
flowchart TD
    UI[Workbench] --> API[Local HTTP API]
    API --> R[Research sessions]
    API --> K[Knowledge and RAG]
    API --> D[Document processing]
    API --> I[Image studio]
    API --> C[Communication and calendar]
    R --> DB[(SQLite)]
    K --> DB
    D --> DB
    I --> DB
    C --> DB
    K --> V[FAISS and Chroma]
    C --> M[IMAP / SMTP / OAuth]
    C --> CAL[CalDAV]
```

## Research sessions

`ResearchLifecycle` (`openagent/domain/research/research_lifecycle.py`) stores sessions that survive a browser refresh or process restart. A session has a query, provider choice, model, `allow_external`, `max_iterations`, `max_attempts` (default 3, clamped to 1 to 10), status, checkpoints, sources, report and result.

1. `POST /api/research/sessions` creates a session.
2. `GET /api/research/sessions/{id}/stream` follows progress.
3. `GET /api/research/sessions/{id}/report` returns the stored report. `.../checkpoints`, `.../source-graph` and `.../source-notes` return the intermediate records.
4. Cancel, retry, branch, archive and delete have their own action routes.

The worker writes checkpoints from planning through source collection, synthesis and completion. Cancellation is a flag in SQLite that the worker reads before committing a result. Without an approved external route and a configured provider the session can use only local knowledge, and the report says so; a local-only run cannot find current public papers.

## Knowledge and retrieval

Text, Markdown, CSV, JSON, PDF and office files can be added. PDF text uses `pypdf` if installed; DOCX uses `python-docx` if available and a basic XML fallback otherwise. Imported documents are stored in the editor library and indexed as knowledge sources. The retrieval design is described in [Knowledge Engine](knowledge-engine.md) and [Advanced RAG and CPU Engine](advanced-rag-and-cpu-engine.md).

Retrieval lanes: SQLite FTS5 with BM25; a deterministic hash embedding (`local-hash`, the default, no dependencies); a `fastembed` name that is currently disabled in code (selecting it raises an error); FAISS (`faiss-cpu`) for in-process vector search; ChromaDB as a persistent mirror. The RAG service supplies its own embeddings, so FAISS and ChromaDB do not download models or send text anywhere. Select the lane with `OPENAGENT_EMBEDDING_PROVIDER` ; only `local-hash` works at present. The provider name is stored with each vector, so changing it rebuilds the index for that lane.

The Windows installer installs the optional extras (`.\installers\windows\install.ps1`; `-SkipVoiceExtras` installs only `media` and `rag`).

Routes: `GET /api/knowledge/status`, `POST /api/knowledge/upload`, `/ingest`, `/hybrid-search`, `/semantic-search`, `GET /api/knowledge/search`, `POST /api/rag/query`, `/api/rag/sync`, `GET /api/rag/status`.

## Documents

`DocumentProcessing` (`openagent/domain/documents/document_processing.py`) works beside the editor document store: import of PDF and office or text files, text extraction, PDF page rendering with `pypdfium2`, annotations and OCR overlay records, versioned redaction, text comparison, ZIP export, PDF export with an optional HMAC-SHA256 signature when a signing key is supplied, and DOCX and PPTX export (office extras installed; XLSX handling is in the same module). An import returns both the editor document and the knowledge record, so an uploaded document can be retrieved. Exports are written under the local artifact directory and registered against the document. The page layout is deterministic and simple; this is not a typesetting system.

Routes include `POST /api/documents/import`, `/import-pdf`, `/compare`, `/export-zip`.

## Image studio

`openagent/domain/media/image_studio.py` stores originals, metadata, albums, operation records and versions under the local `image_studio` directory. Operations: `rotate`, `upscale` (Lanczos, scale 1 to 8, bounded by a pixel cap), `inpaint` (requires a mask; masked pixels are replaced by a Gaussian-blurred copy), `remove-background` (pixels within a colour distance of the top-left pixel become transparent), `restore` (autocontrast, median filter, unsharp mask), `style` (`mono`, `warm`, `vivid`), `sharpen` and `denoise` (median filter, bounded window). Also metadata edits, favourites, batch tagging and deduplication.

All of these are fixed Pillow filters. They are not generative or learned; inpainting is a blur fill and background removal is a flat-colour key. Each operation writes a new version before the current-asset pointer moves, so undo restores a stored version. Routes are under `/api/gallery/`.

## Email, calendar and contacts

The communication hub keeps connector configuration, messages, attachments, drafts, approvals, scheduled sends, sync runs, dead letters and OAuth account records in SQLite.

- IMAP fetch and SMTP send are implemented behind the email connector, gated by connector configuration and the external-approval policy.
- Sending a draft requires an approval record unless an allowed policy is selected.
- Scheduled messages are persisted and processed by the worker.
- OAuth routes (authorisation URL, callback, refresh) exist. Real provider use needs a client registration, redirect URI, scopes and credentials supplied by the operator.
- Attachments stay in the local data directory and can be indexed.

The calendar provides local calendars, events, reminders, free-slot search and iCalendar import and export. The CalDAV adapter stores sync tokens, ETags, remote hrefs, deletions and conflict records and uses standard CalDAV over HTTP against a configured server. Provider-specific authentication and recurring-event edge cases are not tested here. Contacts are a separate local manager with search, import, export, update and delete.

Routes include `GET /api/communication/inbox`, `POST /api/communication/drafts`, `GET` and `POST /api/calendar/events`, `GET` and `POST /api/contacts`.

## Limits

The services work without a cloud account. They cannot supply IMAP passwords, OAuth registrations, CalDAV permissions, missing optional packages or current internet results; status responses report these as unavailable rather than ready.
