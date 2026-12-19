# Where new files go

Rules for adding, naming, moving and deleting files. The current tree is described in [repository structure](repository-structure.md).

## Placement

| Adding | Goes in |
|---|---|
| Feature logic | `openagent/domain/<area>/` (security code in `domain/security/`) |
| Orchestration across domains | `openagent/application/` |
| Storage, process, admission, observability code | `openagent/infrastructure/<group>/` |
| HTTP endpoints | `openagent/routes/` (one `*_routes.py` per area) |
| CodeQ, indexing, preview sandbox | `openagent/codebase/` and `codebase/sandbox/` |
| Engine code | `openagent/adaptive_engine/<group>/`, or `families/<family>/` for one model family. C goes beside its Python module; C shared by several groups goes in `native/` |
| Tests | `tests/<area>/` matching the area under test (`engine`, `codeq`, `routes`, `security`, ...). Shared helpers go in `tests/support/` or `tests/fixtures/`. The `tests/` tree is not published |
| Scripts | `scripts/<group>/`, grouped by function. Each script documents its inputs, outputs, destructive behaviour and external dependencies in its help text. The `scripts/` tree is not published |
| Docs | `docs/` by subject; engine references in `docs/engine/` |

Nothing new goes in the repository root.

## Naming

- Do not put milestone, ticket or date identifiers in file names. Name a file for what it does and group it by function.
- Engine file names must stay unique across all groups: catalogs and receipts
  find a file by its short name through `adaptive_engine/engine_paths.py`
  (`locate_engine_module`, `locate_engine_file`, `import_engine_module`), and an
  ambiguous name does not resolve.
- Test files are `test_<subject>.py`; scripts are verbs or nouns, not milestones.

## Moving a file safely

1. Move it with `git mv` into its group (add an `__init__.py` if the folder is new).
2. Update every import and every `importlib` or dotted string that names it.
   Search for the module name and the old path, including `patch("...")` targets in tests.
3. Update lazy export tables (`_EXPORTS` in `adaptive_engine/__init__.py`), and any pinned file lists, hashes or source catalogs that name the file. Engine catalogs use the short name, so a move inside the engine usually needs no catalog edit; a new engine folder must be added to the group list in `tests/engine/test_engine_layout.py` (a maintainer-side test).
4. Update docs and links that mention the old path.
5. Run `python -m unittest tests.engine.test_engine_layout`, then the tests for the area you touched.

Moving engine source changes its identity hash; any hardware receipt bound to
it must be re-captured.

## Deleting

Remove confirmed dead code and generated output after checking imports, string-based references, entry points and documentation. Git history is the archive; do not keep redundant copies of generated output in the tree.

## No repeated code

One implementation per purpose, reused everywhere. This covers more than copy and paste: do not write the same thing twice with a different approach either (for example two different ways to check that a host is loopback, two different atomic-write helpers, two different filename sanitisers).

- Before writing a helper (number parsing, finite checks, atomic file writes, filename sanitising, LIKE escaping, loopback checks, environment integers, path containment, redaction, request parsing), search `openagent/` for one that already does the job and import it.
- If a second caller needs slightly different behaviour, add a parameter to the existing helper. Do not add a second function.
- If none exists, add it once, in a module other code can import (shared Python helpers live under `openagent/infrastructure/util/`, request parsing in `openagent/routes/request_parsing.py`, engine checks in `openagent/adaptive_engine/engine_checks.py`), and call it from every place that needs it.
- Review for duplicates before finishing a change, by comparing function bodies and by searching for helpers with the same purpose under different names.
