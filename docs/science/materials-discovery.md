# Materials Discovery

This page describes the materials-discovery workflow, which fits a regression model to a numeric property table, ranks candidates and proposes experiments using predictive uncertainty. Inputs may be local CSV, JSON or JSONL files, or datasets downloaded from the public catalog with approval.

```mermaid
flowchart TD
  Upload[CSV, JSON or JSONL] --> Validate[Numeric validation]
  Validate --> Store[Project-scoped SQLite event]
  Validate --> Split[Seeded split]
  Split --> Model[Ridge bootstrap ensemble]
  Model --> Rank[Candidate ranking]
  Rank --> Active[Uncertainty selection]
  Active --> Verify[Verification]
```

## Model

`MaterialPropertyPredictor` (`openagent/science/materials/predictor.py`):

- Features are all numeric columns other than the target, standardised with the training mean and sample scale.
- The point estimate is a ridge least-squares fit (regularisation 1e-6 by default) with an intercept.
- The ensemble is 16 bootstrap refits by default (1 to 256 allowed, seed 23). Uncertainty combines disagreement between ensemble members with the distance from the new point to the nearest standardised training point.
- The resulting uncertainty is used only to rank candidates; it is not a calibrated probability or confidence interval.

`ActiveLearner` sorts candidates by `uncertainty` or by predicted `maximum`, and returns the top `count`; the workflow requests at most five.

The report contains held-out MAE, RMSE and R-squared, train and test counts, ranked candidates, proposed experiments, chart data, and hashed JSON and Markdown artefacts. Records such as crystal structures or formulae stay in the imported data for provenance but are not converted to descriptors; a composition or structure model needs a featurisation step that does not exist here. A linear model evaluated on a few hundred rows provides a smoke test, not a benchmark.

## Public dataset catalog

The catalog holds metadata only: source, citation, row count, target, licence, download address and upstream SHA-256. The current entries have 1,056 to 1,276 records from published Scientific Data collections.

| Route | Behaviour |
|---|---|
| `GET /api/science/materials/catalog` | Lists metadata. No network access. |
| `POST /api/science/materials/catalog/import` | Downloads, verifies and stores a dataset. |
| `POST /api/science/materials/catalog/analyse` | Import followed by the seeded 80/20 held-out analysis. |

Both POST routes require `allow_external: true` and `license_accepted: true`; without them no network client is called. A download is accepted only from the catalog's stored HTTPS URL. The compressed download is limited to 128 MiB, the decompressed gzip to 256 MiB, the SHA-256 is checked before parsing, and a differing row count is rejected. A failed check produces no analysis. Import and analysis each write an audit event with the catalog id, checksum, row count, licence id and approval state; dataset contents are not written to the audit log.
