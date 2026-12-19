# Knowledge archive contracts

Knowledge documents and semantic vector collections have separate archive controls. Archiving keeps their stored records and changes whether normal lists and searches include them. It is not a backup or a way to recover permanently deleted records.

## Knowledge documents

`POST /api/knowledge/documents/{document_id}/archive` accepts an `archived` boolean and optional `project`. Set it to `true` to archive the document and `false` to restore it. The route applies the authenticated owner scope and returns the updated `document`; unknown documents return 404.

`GET /api/knowledge/documents?project=default` omits archived documents by default. Add `include_archived=true` to include them. The document remains addressable by its ID while archived. Deletion is a separate `DELETE /api/knowledge/documents/{document_id}` operation.

## Semantic vector collections

`POST /api/semantic/collections/{collection_name}/archive` also accepts an `archived` boolean and optional `project`. It calls `SemanticMemory.set_collection_archived` and retains the collection's vectors and identity. The normal collection list omits archived collections unless `include_archived=true` is requested.

These are distinct storage domains. Archiving a semantic collection does not archive a knowledge document, and archiving a knowledge document does not change a semantic collection.

Source contracts: [knowledge routes](../openagent/routes/knowledge_routes.py), [semantic routes](../openagent/routes/semantic_routes.py), and [knowledge route tests](../tests/knowledge/test_knowledge_routes.py). This document describes source behavior; runtime verification is not claimed.
