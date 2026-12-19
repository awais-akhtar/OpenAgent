# Document archive design

This document describes the archive and restore behavior for knowledge documents, including which data is retained, which indexes are removed, and how document archives differ from semantic collection archives. The corresponding HTTP contract is recorded in [knowledge-archive-decision.md](../../docs/knowledge-archive-decision.md).

## Behaviour

`KnowledgeService.set_document_archived` (`openagent/domain/knowledge/knowledge.py`) handles both directions and is idempotent.

| | Archive | Restore |
|---|---|---|
| Stored text | Chunks are copied to `archived_document_chunks` | Chunks are read back from `archived_document_chunks`, then that copy is deleted |
| Title, source, metadata | Kept on the `documents` row; `archived = 1`, `archived_at` set | `archived = 0`, `archived_at` cleared |
| Search, tags, graph entities, vectors | Removed | Rebuilt from the kept text, including embeddings from the configured provider (`OPENAGENT_EMBEDDING_PROVIDER`, default `local-hash`) |

Lists omit archived documents unless `include_archived=true`. Both directions are scoped by project and, when an owner is supplied, by owner. An unknown or foreign document raises `KeyError` (404 at the route). Archive and restore write an audit event.

## Documents and collections

Indexed documents and semantic vector collections have independent archive state. Archiving one does not change the other, and archiving is not deletion: permanent deletion is a separate operation.

## Limits

- Restore re-embeds the kept text, so restored vectors reflect the embedding provider configured at restore time.
- There is no retention period or automatic purge of archived documents.
- Attachments and embedded images are not handled separately from document chunks.
- There are no role-specific archive permissions beyond the project and owner scope.

## Tests

Archive behaviour is covered in `tests/knowledge/test_knowledge_archive.py` and `tests/knowledge/test_knowledge_routes.py`.

## Related

- [Knowledge service](../domain/knowledge/knowledge.py)
- [Knowledge routes](../routes/knowledge_routes.py)
- [Legacy attribution](LEGACY_ATTRIBUTION_POLICY.md)
- [Fact provenance](FACT_PROVENANCE_POLICY.md)
