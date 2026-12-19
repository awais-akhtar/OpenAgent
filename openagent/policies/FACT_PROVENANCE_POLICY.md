# Fact provenance

`FactProvenanceService` (`openagent/domain/assistant/fact_provenance.py`) stores statements with their sources and records subsequent retractions. Callers must explicitly submit facts and their sources. The service does not observe other subsystems; therefore, profile, preference, learning, and context writes do not independently create provenance records.

## Data model

Three SQLite tables hold the records.

| Table | Content |
|---|---|
| `fact_provenance` | `id`, `project`, `fact`, `fact_type` (default `statement`), `confidence` (0.0 to 1.0, default 1.0), creation time, and retraction state |
| `fact_sources` | One row per source: `source_type`, `source_reference`, a per-source `confidence`, and creation time. The id is derived from fact, type and reference, so resubmitting a source updates its confidence instead of adding a row |
| `fact_retractions` | One row per retraction: who retracted it, the required reason, and optional evidence |

A fact with confidence or source confidence outside 0.0 to 1.0 is rejected, and a source missing a type or reference is dropped. Source references are stored as supplied, so callers should not put credentials or sensitive URLs in them.

## Operations

| Method | Route |
|---|---|
| `list_facts` | `GET /api/fact-provenance/facts` |
| `get_fact` | `GET /api/fact-provenance/facts/{id}` |
| `search_facts` | `GET /api/fact-provenance/search` |
| `get_fact_statistics` | `GET /api/fact-provenance/statistics` |
| `record_fact` | `POST /api/fact-provenance/facts` |
| `retract_fact` | `POST /api/fact-provenance/facts/{id}/retract` |
| `restore_fact` | `POST /api/fact-provenance/facts/{id}/restore` |

Retraction requires a non-empty reason and keeps the fact; restoring clears the retraction state. Lists return only active facts by default. Records are keyed by project. For authenticated multi-account requests, the route wrappers partition access by account; the service and its tables are project-keyed only.

## Limits

- Automatic provenance capture for every Digital Twin, profile, preference, learning and context write is not implemented.
- Facts are not versioned. There is no edit lineage across fact-producing subsystems; a change is a new record or a retraction.
- Source types are free-form strings. The service does not distinguish user input, inference and integration sources.
- Exposing sources and confidence for inferred facts can reveal how much the system has inferred about a user, so the interface shows only explicitly recorded facts.

## Related

- [Fact provenance routes](../routes/fact_provenance_routes.py) and [Twin routes](../routes/twin_routes.py)
- [Provenance workspace](../../frontend/src/screens/advanced/features/knowledge/FactProvenanceWorkspace.tsx)
- [Records without an owner](LEGACY_ATTRIBUTION_POLICY.md)
- Test: `tests/product/test_cross_workspace_behaviors.py`
