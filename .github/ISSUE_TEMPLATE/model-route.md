---
name: Model route failure
about: Record a reproducible failure in an OpenAgent model, format, backend, or recovery path
title: "[Model route] "
labels: bug, model-route
---

## Route

- OpenAgent version or commit:
- Model family and exact `model_type`:
- Checkpoint name and revision (do not attach weights):
- Persisted source format and manifest name:
- Backend and device (`native`, `device` or `public-range`; CPU or GPU model):
- Entry point (desktop, CLI command, API route or Python factory):

## Reproduction

1.
2.
3.

Expected result:

Actual result, including the full error and whether any output was published:

## State and resources

- Fresh request or warm session:
- Media types and ordering, if applicable:
- Streaming, cancellation, restore or distributed world size, if applicable:
- Peak RAM and model file size, if measured:

## Logs and receipts

Attach a minimal log and any route-specific receipt the capture tool produced. Remove API keys, tokens, private prompts, local user names and unrelated file paths. A CPU smoke receipt does not cover a different checkpoint or backend.
