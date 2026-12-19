# Research session ownership

Research sessions carry an `owner` column. This page describes how that column is used for access control and what happens to sessions that have no owner (records created before ownership was recorded).

## Ownership

- A new session is stored with the owner passed to `ResearchLifecycleService.create`. A branch copies the owner of its parent, and a parent must belong to the same owner and project as the branch.
- `list`, `get` and every mutating call (start, complete, cancel, retry, archive, delete, source and checkpoint reads) accept an `owner` argument. When it is given, the query matches `owner = ?` exactly, so owner filtering is a conjunction with the project filter, not an alternative to it.
- An unknown id and an id owned by someone else both raise `KeyError` in the service; the routes report this as 404, so a caller cannot tell whether another account's session exists.

## Sessions with no owner

Sessions created before ownership was recorded have an empty owner. They are not migrated or reassigned.

| Mode | Behaviour |
|---|---|
| `OPENAGENT_AUTH_ENFORCED=1` | Routes pass the authenticated account as `owner`. No account matches an empty owner, so ownerless sessions are absent from lists and return 404 by id. |
| Auth not enforced (default in `single_user` mode) | Routes pass no owner. All sessions, including ownerless ones, are visible. |

Enforcement defaults to off in `single_user`, on in `team` and `enterprise`, and is always on in `personal_remote`; an explicit `OPENAGENT_AUTH_ENFORCED` overrides the default except in `personal_remote`.

The rows stay in `research_sessions` and are not deleted. Auth mode is set in `openagent/config.py` (`OPENAGENT_AUTH_ENFORCED`, `OPENAGENT_DEPLOYMENT_MODE`).

## Assigning an owner to old sessions

No endpoint does this. To keep old sessions after turning authentication on, list them with authentication off, create new sessions under the intended owner, and copy over what is needed. Direct database edits are the only other route and are outside the supported interface.

## Tests

`tests/knowledge/test_research_owner_access.py` covers owner-bound reads and writes, the additive owner filter, branch owner inheritance, and the same-owner parent requirement.

```powershell
.venv\Scripts\python.exe -m unittest tests.knowledge.test_research_owner_access -v
```

## Related

- [Research lifecycle service](../openagent/domain/research/research_lifecycle.py)
- [Research routes](../openagent/routes/research_routes.py)
- [Authentication](../openagent/domain/security/auth.py)
