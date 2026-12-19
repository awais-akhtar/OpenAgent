# Scientific Verification

This page describes the structural and numerical checks implemented in `openagent/science/verification/`. The verifier evaluates supplied evidence and values independently of a model's wording. Passing these checks does not establish the truth of a claim; it indicates only that the implemented checks passed for the supplied inputs.

```mermaid
flowchart LR
  Result[Result] --> Numeric[Finite values]
  Numeric --> Equation[Residual and formula checks]
  Equation --> Units[Unit checks]
  Units --> Constraints[Constraints]
  Constraints --> Claims[Claim-evidence links]
  Claims --> Citations[Citation records]
  Citations --> Decision[Pass or needs review]
```

## Checks

| Check | Behaviour |
|---|---|
| Finite values | Every numeric value must be finite. |
| Residuals | Caller-supplied residuals pass if the largest absolute value is at most the tolerance (default 1e-6). An empty residual list fails with a warning and a `vacuous` flag; nothing was verified. |
| Equations | `lhs = rhs` strings are evaluated with SymPy when installed. Otherwise a restricted standard-library algebra evaluator is used. The result records which engine ran. |
| Units | Pint checks that a value's unit matches an expected dimension. Without Pint a table of about 30 known units (m, mm, cm, s, kg, N, Pa, MPa, GPa, W, K, J, V, Hz and others) maps each to a dimension; an unknown unit is a finding. |
| Constraints | Explicit limits (such as maximum stress) are compared with the values. |
| Claims | A claim passes only if it lists `evidence_ids` that exist in the supplied evidence. Word overlap between claim and evidence is not used. |
| Citations | Local structure only: matching ids and DOI or URL format. |

Each finding carries a status, severity and evidence record, and appears in the report and the audit log.

## Citation resolution

`POST /api/science/verify` can look up citation identity if the request sets `external_citation_lookup_approved` to the boolean `true`. A missing, `false` or non-boolean value grants no network access. Approval covers that request only and is recorded in the result and audit event.

DOIs are resolved through the Crossref REST API. Public HTTP and HTTPS URLs are fetched only far enough to read response metadata and, for HTML, the page title. The resolver (`openagent/science/citations.py`):

- uses a timeout of 4 s by default (clamped to 0.25 to 10 s) and reads at most 131,072 bytes by default (clamped to 1,024 to 1,048,576), requesting a byte range;
- refuses URLs with credentials, non-HTTP schemes, `localhost`, `.local` and `.localhost` names, and any host that resolves to a non-global address (private, loopback, link-local, reserved, multicast);
- follows at most four redirects through the shared egress client, which applies the same address checks to each hop;
- records for each citation the supplied fields, check time, provider, request URL, HTTP status and bytes read.

Resolution tests whether the DOI or URL returns matching source metadata. The result sets `claim_entailment_checked: false`; determining whether the source supports a claim requires separate review.

```json
{
  "project": "default",
  "result": {"stress": 125000000},
  "citations": [{"id": "paper:stress", "doi": "10.1000/example"}],
  "external_citation_lookup_approved": true
}
```

## Limits

- The residual and constraint checks verify the numbers the caller supplies, not whether the model of the physics is right.
- The restricted algebra fallback handles a small expression grammar; use SymPy for anything beyond basic arithmetic and powers.
- Citation lookup depends on third-party services (Crossref, the cited site) and fails closed when they are unreachable.
