# Records without an owner

This policy describes records created before owner attribution was stored, including their current access behavior and the rationale for leaving them unassigned. Research-session records are covered separately in [research-legacy-attribution-policy.md](../../docs/research-legacy-attribution-policy.md).

## Rules

- New records on owner-scoped surfaces are created with an explicit owner. Ownership is never inferred.
- With `OPENAGENT_AUTH_ENFORCED=1`, scoped routes pass the authenticated account as the owner. Ownerless records match no account, so they are absent from lists and return 404 by id.
- In the default `single_user` mode (enforcement off unless set), scoped routes pass no owner, so ownerless records stay visible.
- Ownerless records are kept in storage. They are not deleted, migrated, or assigned to a default or system owner.

## Migration

There is no migration endpoint or UI. A future one would need to be an explicit user action, write an audit event for each record moved, and have tests showing that one account cannot claim another's records. Automatic reassignment and assignment to a default owner are excluded because either could expose one account's data to another.

## Limits

- Owner and project checks apply to the surfaces that have been migrated to owner scoping. This page does not claim every table is covered.
- Enforcement is application-level (route and storage queries). It is not a cryptographic isolation guarantee, and anyone with access to the SQLite files can read every record.

## Tests

`tests/product/test_personal_os_vault_regressions.py` and `tests/knowledge/test_research_owner_access.py` exercise owner isolation, including cross-owner access raising `KeyError`.

## Related

- [Research session ownership](../../docs/research-legacy-attribution-policy.md)
- [Document archive design](DOCUMENT_ARCHIVE_POLICY.md)
- [Research lifecycle service](../domain/research/research_lifecycle.py)
